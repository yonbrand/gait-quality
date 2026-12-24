"""Turn a raw Recording into the calibrated, uniformly-sampled signal the models expect.

    calibrate -> flag non-wear -> resample -> validate wear time -> impute -> trim edges

Ported from the RUSH production pipeline. Two decisions in here are easy to skip past and
matter a great deal:

**Calibration can fail silently.** actipy signals failure by setting ``CalibOK=0`` and
returning the data *unchanged* -- no exception, no warning. Measured on 53 NHANES
subjects, 4 (7.5%) fail, and they fail badly rather than marginally: one sits 14 mg below
1 g for the whole recording. An uncalibrated recording used to flow downstream looking
identical to a calibrated one. Here the flag is surfaced as a warning and attached to
``df.attrs`` so callers can persist it per subject.

**Wear time is validated before imputation, not after.** Once gaps are filled, missing
data is indistinguishable from real data. The check has to happen while the NaNs are
still visible.

The non-wear thresholds also differ from actipy's defaults on purpose: ``patience='120m'``
rather than 90m, ``stdtol=0.013`` rather than 0.015. Older adults have long quiet rest and
sleep periods that the stock settings flag as non-wear.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

AXES = ["x", "y", "z"]


# ----------------------------------------------------------------------------------
# 1.3a -- helpers
# ----------------------------------------------------------------------------------

def acc_to_dataframe(acc: np.ndarray, fs: float, start_time_str: str) -> pd.DataFrame:
    """Datetime-indexed frame from a raw array."""
    start_time = pd.to_datetime(start_time_str, errors="raise")
    period_ms = int(round(1000 / fs))
    index = pd.date_range(start=start_time, periods=len(acc),
                          freq=f"{period_ms}ms", name="time")
    return pd.DataFrame(np.asarray(acc, dtype=float), index=index, columns=AXES)


def _full_day_grid(first, last, target_fs: int) -> pd.DatetimeIndex:
    """A sample grid at ``target_fs`` covering the whole days ``first``..``last``.

    Built from a period count rather than a ``freq``, because 1/target_fs is not
    a whole number of nanoseconds -- 33333333.33... ns at 30 Hz -- and
    ``pd.Timedelta(seconds=1) / target_fs`` truncates it. ``date_range`` then
    accumulates the lost fraction: at 30 Hz the very first second lands on
    00:00:00.999999990, three days end at 23:59:59.997408 instead of
    23:59:59.966666, and the grid carries one sample too many. On a
    microsecond-resolution index the same truncation costs 0.33 us per sample
    and the grid slips 0.86 s per day.

    Rounding each offset from the exact rate instead keeps every whole second on
    the second, however long the recording and whatever the index resolution.
    """
    start = pd.Timestamp(first).floor("D").as_unit("ns")
    end = pd.Timestamp(last).ceil("D").as_unit("ns")
    if end == start:
        end = start + pd.Timedelta(days=1)
    n_samples = int(round((end - start).total_seconds() * target_fs))
    offsets = np.round(np.arange(n_samples, dtype=np.float64) * (1e9 / target_fs))
    return pd.DatetimeIndex(
        start.asm8 + offsets.astype("int64").astype("timedelta64[ns]"), name="time")


def impute_missing(data: pd.DataFrame, target_fs: int = 30,
                   max_gap_minutes: float = 180.0) -> pd.DataFrame:
    """Fill short non-wear gaps by time-of-day matching; truncate at long ones.

    Gaps up to ``max_gap_minutes`` are filled with the average of the same time of day on
    other days, cascading from same-weekday to weekday/weekend to any day. Longer gaps are
    left as NaN, and only the longest contiguous valid segment survives -- a week split by
    a two-day gap is better analysed as its longer half than as a splice of both.
    """
    full_range = _full_day_grid(data.index[0], data.index[-1], target_fs)
    data = data.set_axis(data.index.as_unit("ns"))
    data = data.reindex(full_range, method="nearest",
                        tolerance=pd.Timedelta("1m"), limit=1)

    max_gap_samples = int(max_gap_minutes * 60 * target_fs)
    is_nan = data["x"].isna().to_numpy()

    large_gap = np.zeros(len(data), dtype=bool)
    for start, stop in _runs(is_nan):
        if stop - start > max_gap_samples:
            large_gap[start:stop] = True
            logger.info("Large non-wear gap: %.1f h at samples %d-%d (not imputed)",
                        (stop - start) / (target_fs * 3600), start, stop)

    def fill_with_group_mean(subframe):
        # transform() passes each column as a Series, then the whole frame; only the
        # Series pass needs handling, and returning None for the frame pass is fine.
        if isinstance(subframe, pd.Series):
            # to_numpy() can hand back a read-only view of the block (it does under
            # copy-on-write, the default from pandas 3), and the fill below writes
            # into it, so ask for a writeable copy explicitly.
            values = np.array(subframe.to_numpy(), dtype=float, copy=True)
            nan = np.isnan(values)
            if 0 < nan.sum() < len(values):
                values[nan] = np.nanmean(values)
                return values
            return subframe

    index = data.index
    imputed = (
        data
        .groupby([index.weekday, index.hour, index.minute]).transform(fill_with_group_mean)
        .groupby([index.weekday >= 5, index.hour, index.minute]).transform(fill_with_group_mean)
        .groupby([index.hour, index.minute]).transform(fill_with_group_mean)
    )

    # The cascade can partially fill a long gap from other days; force it back to NaN so
    # the segment selection below sees the real extent of the missing data.
    imputed.loc[large_gap] = np.nan

    return keep_longest_valid_segment(imputed)


def keep_longest_valid_segment(data: pd.DataFrame) -> pd.DataFrame:
    """Return the longest contiguous run of non-NaN rows."""
    is_valid = ~data["x"].isna().to_numpy()

    if is_valid.all():
        return data
    if not is_valid.any():
        return data.iloc[0:0]

    start, stop = max(_runs(is_valid), key=lambda run: run[1] - run[0])
    logger.info("Keeping longest valid segment: %d samples (%d-%d of %d)",
                stop - start, start, stop, len(is_valid))
    return data.iloc[start:stop]


def _runs(mask: np.ndarray):
    """[(start, stop)] of the True runs in a boolean array, stop exclusive."""
    if not len(mask):
        return []
    padded = np.concatenate([[False], mask.astype(bool), [False]])
    change = np.diff(padded.astype(np.int8))
    return list(zip(np.where(change == 1)[0], np.where(change == -1)[0]))


def drop_edge_days(df: pd.DataFrame, which: str = "both") -> pd.DataFrame:
    """Drop the first and/or last calendar day, which are partial by construction."""
    if len(df) == 0:
        return df
    if which in ("first", "both"):
        dates = df.index.date
        df = df[dates != dates[0]]
    if which in ("last", "both") and len(df) > 0:
        dates = df.index.date
        df = df[dates != dates[-1]]
    return df


def compute_enmo(acc: np.ndarray) -> np.ndarray:
    """ENMO (Euclidean Norm Minus One) in milli-g. Assumes calibrated data in g."""
    magnitude = np.linalg.norm(acc, axis=1)
    return np.clip(magnitude - 1.0, a_min=0, a_max=None) * 1000


def compute_daily_pa(enmo_mg: np.ndarray, target_fs: int = 30) -> dict:
    """Per-day physical activity from an ENMO signal.

    Returns daily mean and std of ENMO, plus TDPA -- the Buchman-style total daily
    physical activity, computed as the sum of 15-second epoch sums over each full day.
    TDPA uses g rather than mg purely to keep the magnitudes readable.
    """
    samples_per_day = int(24 * 60 * 60 * target_fs)
    num_days = len(enmo_mg) // samples_per_day

    result = {"daily_pa_mean": np.array([]), "daily_pa_std": np.array([]),
              "tdpa": np.array([]), "num_days": num_days}
    if num_days == 0:
        return result

    daily = enmo_mg[:num_days * samples_per_day].reshape(num_days, samples_per_day)
    result["daily_pa_mean"] = daily.mean(axis=1)
    result["daily_pa_std"] = daily.std(axis=1)

    enmo_g = enmo_mg / 1000.0
    epoch_len = int(target_fs * 15)
    n_epochs = len(enmo_g) // epoch_len
    if n_epochs > 0:
        epoch_sums = enmo_g[:n_epochs * epoch_len].reshape(n_epochs, epoch_len).sum(axis=1)
        epochs_per_day = int(24 * 60 * 60 / 15)
        n_full_days = len(epoch_sums) // epochs_per_day
        if n_full_days > 0:
            result["tdpa"] = (epoch_sums[:n_full_days * epochs_per_day]
                              .reshape(n_full_days, epochs_per_day).sum(axis=1))

    return result


# ----------------------------------------------------------------------------------
# 1.3b -- wear time
# ----------------------------------------------------------------------------------

def validate_wear_time(df: pd.DataFrame, target_fs: int,
                       min_wear_hours: float = 72.0,
                       require_all_hours: bool = True) -> tuple[bool, dict]:
    """Is there enough usable data to analyse?

    Two criteria: at least ``min_wear_hours`` of non-NaN data, and -- when
    ``require_all_hours`` -- at least one valid sample in every hour of the 24-hour clock.
    The second matters because a recording worn only during the day gives a biased picture
    of daily activity even when its total hours look sufficient.

    Must be called BEFORE imputation, while the non-wear NaNs are still visible.
    """
    valid_mask = ~df["x"].isna()
    valid_samples = int(valid_mask.sum())
    total_wear_hours = valid_samples / (target_fs * 3600)

    info = {"total_wear_hours": round(total_wear_hours, 2),
            "min_required_hours": min_wear_hours}

    if total_wear_hours < min_wear_hours:
        info["reason"] = (f"Insufficient wear time: {total_wear_hours:.1f}h "
                          f"< {min_wear_hours}h")
        return False, info

    if require_all_hours:
        hours_with_data = set(df[valid_mask].index.hour.unique())
        missing = sorted(set(range(24)) - hours_with_data)
        info["hours_covered"] = len(hours_with_data)
        info["missing_hours"] = missing
        if missing:
            info["reason"] = f"Missing data in hours: {missing}"
            return False, info

    info["reason"] = "passed"
    return True, info


# ----------------------------------------------------------------------------------
# 1.3c -- orchestration
# ----------------------------------------------------------------------------------

def preprocess(recording, cfg=None, **overrides):
    """Full preprocessing for one recording.

    Args:
        recording: A gait_quality.io.Recording.
        cfg: The ``pipeline`` config block. Any of its keys may be overridden by keyword.
        **overrides: target_fs, detect_nonwear, drop_first_last_days, min_wear_hours,
            require_all_hours, max_gap_minutes, nonwear_patience, nonwear_stdtol.

    Returns:
        DataFrame with columns x/y/z on a uniform DatetimeIndex, carrying CalibOK and the
        calibration error in ``.attrs``. None if the recording fails wear-time validation
        or has nothing left after trimming -- both are ordinary outcomes, not errors.
    """
    settings = _settings(cfg, overrides)
    target_fs = settings["target_fs"]

    import actipy.processing as actipy_processing

    df = acc_to_dataframe(recording.acc, recording.fs, recording.start_time)

    df, calibration = actipy_processing.calibrate_gravity(df)
    calib_ok = int(calibration.get("CalibOK", 0))
    error_before = calibration.get("CalibErrorBefore(mg)", float("nan"))
    error_after = calibration.get("CalibErrorAfter(mg)", float("nan"))
    if calib_ok != 1:
        logger.warning(
            "Gravity calibration FAILED (CalibOK=0): error %.2f -> %.2f mg. The data is "
            "UNCALIBRATED and ENMO-derived features for this recording are unreliable.",
            error_before, error_after)
    else:
        logger.info("Gravity calibration OK: %.2f -> %.2f mg", error_before, error_after)

    if settings["detect_nonwear"]:
        df, nonwear = actipy_processing.flag_nonwear(
            df, patience=settings["nonwear_patience"], stdtol=settings["nonwear_stdtol"])
        logger.info("Non-wear: %s episodes, %.2f days flagged",
                    nonwear.get("NumNonwearEpisodes", 0), nonwear.get("NonwearTime(days)", 0))

    df, _ = actipy_processing.resample(df, target_fs)

    if settings["detect_nonwear"]:
        is_valid, wear_info = validate_wear_time(
            df, target_fs, settings["min_wear_hours"], settings["require_all_hours"])
        if not is_valid:
            logger.warning("Wear time validation failed: %s", wear_info)
            return None
        df = impute_missing(df, target_fs=target_fs,
                            max_gap_minutes=settings["max_gap_minutes"])

    if settings["drop_first_last_days"]:
        # Trimming the first and last calendar day removes partial days, but on a
        # recording spanning fewer than three days it removes everything. That is a
        # sensible default for week-long free-living data and a silent annihilation of a
        # short clip, so only trim when there is a middle to keep.
        n_days = len(set(df.index.date))
        if n_days >= 3:
            df = drop_edge_days(df, "both")
        else:
            logger.info("Recording spans %d calendar day(s); not trimming edge days, "
                        "which would leave nothing.", n_days)

    if len(df) == 0:
        logger.warning("No data remaining after preprocessing")
        return None

    df.attrs["CalibOK"] = calib_ok
    df.attrs["CalibErrorBefore(mg)"] = error_before
    df.attrs["CalibErrorAfter(mg)"] = error_after
    return df


DEFAULTS = {
    "target_fs": 30,
    "detect_nonwear": True,
    "drop_first_last_days": True,
    "min_wear_hours": 72.0,
    "require_all_hours": True,
    "max_gap_minutes": 180.0,
    "nonwear_patience": "120m",
    "nonwear_stdtol": 0.013,
}

# Config uses resampled_hz; the function argument is target_fs.
_CONFIG_ALIASES = {"target_fs": "resampled_hz"}


def _settings(cfg, overrides: dict) -> dict:
    unknown = set(overrides) - set(DEFAULTS)
    if unknown:
        raise TypeError(f"Unknown preprocessing options: {sorted(unknown)}. "
                        f"Valid: {sorted(DEFAULTS)}")

    settings = dict(DEFAULTS)
    if cfg is not None:
        for key in DEFAULTS:
            config_key = _CONFIG_ALIASES.get(key, key)
            if config_key in cfg:
                settings[key] = cfg[config_key]
    settings.update(overrides)
    return settings
