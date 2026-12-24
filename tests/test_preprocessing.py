"""gait_quality/preprocessing.py must behave exactly like the pipeline it was ported from.

Two layers:

1. Signature tests against tests/fixtures/golden/preprocessing.json -- the recorded output
   of the reference implementation on fixed synthetic inputs. These run everywhere,
   including a fresh clone with no access to the reference, which is the point: a
   comparison that silently skips leaves the hardest ports unverified.
2. A live differential test against D:/RUSH/rush_pipeline/extraction, which skips when
   that drive is absent. It catches drift between the two codebases, not just regressions
   in this one.

Behavioural tests for validate_wear_time and preprocess() follow at the end; those are
new surface, not ports, so they are specified directly rather than by comparison.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gait_quality import preprocessing as pre
from tests.fixtures import make_golden as inputs

GOLDEN_PATH = Path(__file__).parent / "fixtures" / "golden" / "preprocessing.json"
EXTRACTION_PATH = Path("D:/RUSH/rush_pipeline/extraction/preprocessing.py")

TARGET_FS = inputs.TARGET_FS
SLOW_FS = inputs.SLOW_FS


@pytest.fixture(scope="module")
def golden():
    if not GOLDEN_PATH.exists():
        pytest.fail(
            f"{GOLDEN_PATH} is missing. It is committed; regenerate with "
            f"python tests/fixtures/make_golden.py on a machine with the reference "
            f"implementation."
        )
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def assert_matches(actual, expected: dict, label: str):
    """Compare an array against a recorded signature, failing informatively."""
    actual = np.asarray(actual)
    assert list(actual.shape) == expected["shape"], (
        f"{label}: shape {list(actual.shape)} != recorded {expected['shape']}"
    )

    got = inputs.signature(actual)
    if got["sha256"] == expected["sha256"]:
        return

    detail = "\n".join(
        f"    {field:9s} port={got[field]!r:>24}  reference={expected[field]!r}"
        for field in ("n_finite", "mean", "std", "min", "max")
    )
    raise AssertionError(
        f"{label}: output differs from the reference implementation.\n{detail}\n"
        f"    head      port={got['head']}\n"
        f"              reference={expected['head']}\n"
        f"    tail      port={got['tail']}\n"
        f"              reference={expected['tail']}"
    )


# ------------------------------------------------------------------ ported behaviour

def test_acc_to_dataframe(golden):
    df = pre.acc_to_dataframe(inputs.acc_input(), TARGET_FS, "2026-03-01 08:00:00")
    assert list(df.columns) == ["x", "y", "z"]
    assert_matches(df.to_numpy(), golden["acc_to_df_values"], "acc_to_dataframe values")
    assert_matches(df.index.view("int64"), golden["acc_to_df_index"], "acc_to_dataframe index")


def test_impute_missing(golden):
    """The hardest port: cascading time-of-day fill, long-gap masking, segment selection."""
    out = pre.impute_missing(inputs.gappy_frame(), target_fs=SLOW_FS, max_gap_minutes=180.0)
    assert_matches(out.to_numpy(), golden["impute_values"], "impute_missing values")
    assert_matches(out.index.view("int64"), golden["impute_index"], "impute_missing index")


def test_impute_missing_keeps_the_30hz_grid_on_the_second():
    """The resampling grid must not drift.

    The other imputation tests run at SLOW_FS = 1, where one second divides
    exactly by the rate and nothing can slip.  At the 30 Hz the pipeline really
    resamples to, ``pd.Timedelta(seconds=1) / 30`` truncates to 33333333 ns, a
    third of a nanosecond short, and a freq-based date_range accumulates it: a
    full day comes back one sample long, the second mark sits at
    00:00:00.999999990, and by the end of the day the grid is 32 ms past where
    it should be.  Multi-day recordings drift further, and since the imputation
    groups by ``index.hour`` and ``index.minute`` the drifted samples fall into
    the wrong minute.
    """
    fs = 30
    n = 86400 * fs
    index = pd.DatetimeIndex(
        np.datetime64("2000-01-02T00:00:00", "ns")
        + np.round(np.arange(n) * (1e9 / fs)).astype("int64").astype("timedelta64[ns]"))
    frame = pd.DataFrame({"x": np.ones(n), "y": np.zeros(n), "z": np.zeros(n)},
                         index=index)

    out = pre.impute_missing(frame, target_fs=fs, max_gap_minutes=180.0)

    assert len(out) == n
    assert out.index[0] == pd.Timestamp("2000-01-02")
    assert out.index[-1] == pd.Timestamp("2000-01-02 23:59:59.966666667")

    seconds = out.index[::fs]
    expected = pd.date_range(out.index[0], periods=len(seconds), freq="1s")
    assert (seconds == expected).all()


def test_full_day_grid_covers_whole_days_at_the_exact_rate():
    grid = pre._full_day_grid(pd.Timestamp("2000-01-02 23:59:00"),
                              pd.Timestamp("2000-01-04 00:00:30"), 30)

    assert grid[0] == pd.Timestamp("2000-01-02")
    assert len(grid) == 3 * 86400 * 30

    # spacing is the exact rate to the nanosecond, so nothing accumulates
    spacing = np.diff(grid.view("int64"))
    assert spacing.min() == 33333333 and spacing.max() == 33333334
    assert grid[-1] == pd.Timestamp("2000-01-04 23:59:59.966666667")


def test_impute_missing_survives_copy_on_write():
    """to_numpy() may hand back a read-only view; filling it in place raises.

    copy-on-write is the default from pandas 3 and opt-in before it, so this
    fails on the pinned pandas too once the option is set.
    """
    with pd.option_context("mode.copy_on_write", True):
        out = pre.impute_missing(inputs.gappy_frame(), target_fs=SLOW_FS,
                                 max_gap_minutes=180.0)
    assert out["x"].notna().any()


def test_keep_longest_valid_segment(golden):
    out = pre.keep_longest_valid_segment(inputs.segmented_frame())
    assert_matches(out.to_numpy(), golden["longest_values"], "keep_longest values")
    assert_matches(out.index.view("int64"), golden["longest_index"], "keep_longest index")


def test_drop_edge_days(golden):
    out = pre.drop_edge_days(inputs.multiday_frame(), "both")
    assert_matches(out.index.view("int64"), golden["edge_days_index"], "drop_edge_days index")


def test_compute_enmo(golden):
    assert_matches(pre.compute_enmo(inputs.acc_input()), golden["enmo"], "compute_enmo")


def test_compute_daily_pa(golden):
    pa = pre.compute_daily_pa(inputs.enmo_input(), target_fs=SLOW_FS)
    assert_matches(pa["daily_pa_mean"], golden["pa_mean"], "daily_pa_mean")
    assert_matches(pa["daily_pa_std"], golden["pa_std"], "daily_pa_std")
    assert_matches(pa["tdpa"], golden["pa_tdpa"], "tdpa")
    assert_matches(np.array([pa["num_days"]]), golden["pa_num_days"], "num_days")


@pytest.mark.skipif(not EXTRACTION_PATH.exists(),
                    reason="reference implementation not available on this machine")
def test_live_differential_against_the_reference():
    """Catches drift in the reference, which the recorded signatures cannot see."""
    spec = importlib.util.spec_from_file_location("_ref_preprocessing", EXTRACTION_PATH)
    ref = importlib.util.module_from_spec(spec)
    sys.modules["_ref_preprocessing"] = ref
    spec.loader.exec_module(ref)

    frame = inputs.gappy_frame()
    ours = pre.impute_missing(frame.copy(), target_fs=SLOW_FS, max_gap_minutes=180.0)
    theirs = ref._impute_missing(frame.copy(), target_fs=SLOW_FS, max_gap_minutes=180.0)
    # The grid is built from exact offsets, so unlike the reference it has no index.freq.
    pd.testing.assert_frame_equal(ours, theirs, check_freq=False)

    np.testing.assert_array_equal(
        pre.compute_enmo(inputs.acc_input()), ref.compute_enmo(inputs.acc_input()))


# ------------------------------------------------------------------ wear time

def _worn_frame(hours, fs=1, start="2026-03-02 00:00:00", worn=None):
    """A frame of `hours` hours; `worn` is an optional boolean mask of valid samples."""
    index = pd.date_range(start, periods=int(hours * 3600 * fs), freq=f"{int(1000/fs)}ms",
                          name="time")
    df = pd.DataFrame(np.ones((len(index), 3)), index=index, columns=["x", "y", "z"])
    if worn is not None:
        df[~worn] = np.nan
    return df


def test_wear_time_accepts_a_full_recording():
    ok, info = validate(_worn_frame(96))
    assert ok and info["reason"] == "passed"


def validate(df, **kwargs):
    kwargs.setdefault("min_wear_hours", 72.0)
    kwargs.setdefault("require_all_hours", True)
    return pre.validate_wear_time(df, target_fs=1, **kwargs)


def test_wear_time_rejects_a_short_recording():
    ok, info = validate(_worn_frame(48))
    assert not ok
    assert "Insufficient wear time" in info["reason"]
    assert info["total_wear_hours"] == pytest.approx(48.0)


def test_wear_time_rejects_a_missing_hour_of_the_clock():
    """Enough total hours, but nothing is ever recorded at 03:00."""
    df = _worn_frame(96)
    worn = df.index.hour != 3
    df[~worn] = np.nan

    ok, info = validate(df)
    assert not ok
    assert info["missing_hours"] == [3]
    assert "Missing data in hours" in info["reason"]


def test_wear_time_missing_hour_is_allowed_when_not_required():
    df = _worn_frame(96)
    df[df.index.hour == 3] = np.nan
    ok, _ = validate(df, require_all_hours=False)
    assert ok


def test_wear_time_counts_only_valid_samples():
    """NaN is non-wear; it must not count toward the total."""
    df = _worn_frame(96)
    df.iloc[: 40 * 3600] = np.nan          # 40 h of non-wear leaves 56 h
    ok, info = validate(df, require_all_hours=False)
    assert not ok
    assert info["total_wear_hours"] == pytest.approx(56.0)


# ------------------------------------------------------------------ settings plumbing

def test_settings_come_from_config_and_are_overridable():
    from gait_quality.config import load_config
    cfg = load_config().pipeline

    settings = pre._settings(cfg, {})
    assert settings["target_fs"] == cfg.resampled_hz      # aliased key name
    assert settings["nonwear_patience"] == cfg.nonwear_patience

    assert pre._settings(cfg, {"target_fs": 50})["target_fs"] == 50


def test_unknown_setting_is_rejected():
    with pytest.raises(TypeError, match="Unknown preprocessing options"):
        pre._settings(None, {"targt_fs": 30})


def test_defaults_apply_without_a_config():
    settings = pre._settings(None, {})
    assert settings["target_fs"] == 30
    assert settings["nonwear_patience"] == "120m"        # not actipy's 90m default
    assert settings["nonwear_stdtol"] == 0.013           # not actipy's 0.015
