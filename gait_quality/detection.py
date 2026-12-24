"""Find the walking bouts in a preprocessed recording.

    windows -> per-window gait/not-gait -> per-second labels -> merged bouts

Three details carry most of the weight:

**Centre-second voting.** Windows overlap by 9 seconds, so a window's label is assigned to
its centre second rather than its whole span. Without this every bout is smeared 10
seconds wide.

**Static pre-filtering.** Most windows in a week-long recording are the participant
sitting still or the device on a table. An Otsu threshold on log window-variance separates
those from active windows, and only the active ones go through the network. This is a
speed optimisation and must not change the answer: a window below the threshold is
labelled non-gait, which is what the classifier returns for it anyway. Otsu alone does not
guarantee that -- it splits whatever it is given, including a recording that is entirely
walking -- so the threshold is capped at an absolute static level. See
STATIC_VARIANCE_CEILING.

**Bout assembly.** Gaps under ``merge_gap_sec`` are bridged, then bouts under
``min_bout_sec`` are dropped. Both are analysis choices, not model properties -- a
10-second minimum suits daily-living analysis of older adults, and studying short in-lab
walks means lowering it.
"""

from __future__ import annotations

import logging

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import torch

logger = logging.getLogger(__name__)

# Upper bound on the static pre-filter threshold, in g^2.
#
# Otsu is a *relative* threshold: it always splits the data into two classes, whether or
# not two classes exist. On a recording that is mostly walking there is no static mode, so
# it splits the walking distribution itself. Measured on the 27-minute reference bout it
# discarded 779 of 1619 windows (48%) that the classifier calls gait, with a median
# variance of 1.5e-2 g^2 -- three orders of magnitude above a device sitting on a table.
#
# The ceiling is the variance implied by actipy's stationary standard-deviation tolerance,
# 0.013 g, which is the same constant this pipeline uses for non-wear detection. Above it,
# a window is moving, whatever Otsu concluded about the rest of the recording.
STATIC_VARIANCE_CEILING = 0.013 ** 2


def _as_config(cfg):
    """Accept a Config or any plain mapping, so callers are not forced into our type."""
    from gait_quality.config import Config
    return cfg if isinstance(cfg, Config) else Config(dict(cfg))


def make_windows(acc: np.ndarray, window_len: int, step_len: int) -> np.ndarray:
    """Sliding windows, shape (n_windows, window_len, 3)."""
    if step_len <= 0:
        raise ValueError(
            f"step_len must be positive, got {step_len}. It is "
            f"window_sec - window_overlap_sec in samples, so this means the configured "
            f"overlap is >= the window length."
        )
    if window_len <= 0:
        raise ValueError(f"window_len must be positive, got {window_len}")
    n_windows = max(0, (len(acc) - window_len) // step_len + 1)
    if n_windows == 0:
        return np.empty((0, window_len, 3))
    # A strided view, not a copy: overlapping windows over a multi-day recording
    # otherwise duplicate most of the signal (window_sec / step_sec times over).
    windows = sliding_window_view(acc, window_len, axis=0)[::step_len]
    return windows.transpose(0, 2, 1)


def run_gait_detection(acc: np.ndarray, model, device, window_len: int, step_len: int,
                       batch_size: int = 512, filter_static: bool = True,
                       static_variance_ceiling: float = STATIC_VARIANCE_CEILING) -> np.ndarray:
    """Per-window gait (1) / not-gait (0) over the whole signal.

    ``batch_size`` is a fixed inference batch size, never derived from the recording
    length: computing it as ``n_windows // 500`` yields 0 for recordings under about
    8.5 minutes, and ``range(0, n, 0)`` raises.

    The static pre-filter skips windows too still to be gait. Its Otsu threshold is capped
    at ``static_variance_ceiling`` so that a recording with no static mode -- a short walk
    test, an active day -- cannot have real gait filtered out. See the constant's comment.
    """
    if not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
        raise ValueError(
            f"batch_size must be a positive integer, got {batch_size!r}. It is a fixed "
            f"config value -- never derive it from the recording length."
        )

    windows = make_windows(acc, window_len, step_len)
    if len(windows) == 0:
        return np.array([], dtype=int)

    predictions = np.zeros(len(windows), dtype=int)

    if filter_static:
        variance = np.var(windows, axis=1).mean(axis=1)
        if not np.isfinite(variance).all():
            # Non-finite samples reach here when detection runs on an unpreprocessed
            # array. Thresholding cannot describe those windows, so classify everything.
            logger.warning("%d/%d windows contain non-finite samples; skipping the "
                           "static pre-filter for this recording.",
                           int((~np.isfinite(variance)).sum()), len(variance))
            active = np.arange(len(windows))
        else:
            threshold = otsu_threshold_log(variance)

            if threshold > static_variance_ceiling:
                logger.info(
                    "Otsu threshold %.3g exceeds the %.3g g^2 static ceiling: this "
                    "recording has no clear stationary mode, so the threshold is capped. "
                    "Without the cap it would discard %d/%d windows that are moving.",
                    threshold, static_variance_ceiling,
                    int((variance <= threshold).sum()), len(variance))
                threshold = static_variance_ceiling

            active = np.where(variance > threshold)[0]
            if len(active) < len(windows):
                logger.debug("Filtered %d/%d low-variance windows (threshold %.6g)",
                             len(windows) - len(active), len(windows), threshold)
    else:
        active = np.arange(len(windows))

    if len(active) == 0:
        return predictions

    active_windows = windows[active]
    batched = [run_batch(active_windows[i:i + batch_size], model, device,
                         is_classification=True)
               for i in range(0, len(active_windows), batch_size)]
    predictions[active] = np.concatenate(batched).astype(int)

    return predictions


def run_batch(batch: np.ndarray, model, device, is_classification: bool = False) -> np.ndarray:
    """One batch through a model. Accepts (B, L, 3) or (B, 3, L)."""
    x = torch.as_tensor(np.asarray(batch), dtype=torch.float32).to(device)
    if x.shape[1] != 3:
        x = x.transpose(1, 2)

    with torch.no_grad():
        out = model(x)
        if is_classification:
            if out.ndim == 2 and out.shape[1] == 2:
                out = torch.argmax(out, dim=1)
            elif out.ndim == 2 and out.shape[1] == 1 or out.ndim == 1:
                out = (out.reshape(-1) > 0).long()   # single-logit binary head
            else:
                raise ValueError(
                    f"Classifier returned shape {tuple(out.shape)}; expected (B, 2) "
                    f"logits or a single-logit (B,) / (B, 1) output.")

    return out.cpu().numpy().flatten()


def otsu_threshold_log(values: np.ndarray, n_bins: int = 256, eps: float = 1e-6) -> float:
    """Otsu's threshold computed on log values, returned on the original scale.

    Window variance is heavy-tailed; the log transform is what makes the static and active
    modes separable enough for a two-class threshold to mean anything.
    """
    values = np.asarray(values)
    if len(values) == 0:
        return 0.0
    if np.all(values == values[0]):
        return float(values[0])

    hist, bin_edges = np.histogram(np.log(values + eps), bins=n_bins)
    centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    total = hist.sum()
    sum_total = float(np.sum(hist * centers))

    sum_bg, weight_bg, max_variance = 0.0, 0, 0.0
    threshold_log = centers[0]
    for count, center in zip(hist, centers):
        weight_bg += count
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += count * center
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        variance = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if variance > max_variance:
            max_variance = variance
            threshold_log = center

    return float(np.exp(threshold_log) - eps)


def window_predictions_to_seconds(pred_walk: np.ndarray, window_sec: int) -> np.ndarray:
    """Assign each window's label to its centre second.

    With a 1-second stride, window i spans seconds [i, i + window_sec) and votes for
    second i + window_sec // 2.
    """
    pred_walk = np.asarray(pred_walk)
    n_seconds = len(pred_walk) + window_sec - 1
    second_preds = np.zeros(n_seconds, dtype=int)

    for idx, pred in enumerate(pred_walk):
        center = idx + window_sec // 2
        if center < n_seconds:
            second_preds[center] = int(pred)

    return second_preds


def merge_bouts(pred_walk: np.ndarray, min_bout_sec: int = 10,
                merge_gap_sec: int = 3) -> np.ndarray:
    """Bridge short gaps, then drop short bouts.

    Unlike RUSH/rush_pipeline.py::merge_gait_bouts, an all-zero input -- a participant
    with no detected walking, which is an ordinary result -- returns all zeros instead of
    raising IndexError. In the old pipeline that exception was swallowed by a broad
    except and the subject silently disappeared from the output.
    """
    pred_walk = np.asarray(pred_walk)
    if len(pred_walk) == 0:
        return pred_walk

    diff = np.diff(np.concatenate([[0], pred_walk, [0]]))
    starts = list(np.where(diff == 1)[0])
    ends = list(np.where(diff == -1)[0])

    if not starts:
        return np.zeros_like(pred_walk)

    i = 0
    while i < len(starts) - 1:
        if starts[i + 1] - ends[i] <= merge_gap_sec:
            ends[i] = ends[i + 1]
            starts.pop(i + 1)
            ends.pop(i + 1)
            # Do not advance: the merged bout may reach the one after it.
        else:
            i += 1

    merged = np.zeros_like(pred_walk)
    for start, end in zip(starts, ends):
        if end - start >= min_bout_sec:
            merged[start:end] = 1

    return merged


def detect_bouts(second_preds: np.ndarray, target_fs: int) -> list[dict]:
    """Bout metadata from merged second-level labels."""
    diff = np.diff(np.concatenate([[0], np.asarray(second_preds), [0]]))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]

    return [
        {
            "bout_id": bout_id,
            "start_sec": int(start),
            "end_sec": int(end),
            "duration_sec": int(end - start),
            "start_sample": int(start * target_fs),
            "end_sample": int(end * target_fs),
        }
        for bout_id, (start, end) in enumerate(zip(starts, ends), 1)
    ]


def find_bouts(acc: np.ndarray, model, device, cfg) -> tuple[np.ndarray, list[dict]]:
    """Whole detection stage: signal in, (second-level labels, bout metadata) out.

    ``cfg`` is the pipeline config block: any mapping, not necessarily a Config.
    """
    cfg = _as_config(cfg)
    target_fs = cfg["resampled_hz"]
    window_len = int(target_fs * cfg["window_sec"])
    step_len = int(target_fs * (cfg["window_sec"] - cfg["window_overlap_sec"]))

    window_preds = run_gait_detection(
        acc, model, device, window_len, step_len,
        batch_size=cfg.get("inference_batch_size", 512),
        filter_static=cfg.get("filter_static_windows", True),
        static_variance_ceiling=cfg.get("static_variance_ceiling",
                                        STATIC_VARIANCE_CEILING),
    )
    if len(window_preds) == 0:
        logger.warning("Recording is shorter than one %d s window; no gait predictions",
                       cfg["window_sec"])
        return np.zeros(0, dtype=int), []

    second_preds = window_predictions_to_seconds(window_preds, cfg["window_sec"])
    merged = merge_bouts(second_preds,
                         min_bout_sec=cfg["min_bout_duration_sec"],
                         merge_gap_sec=cfg["merge_gap_sec"])
    bouts = detect_bouts(merged, target_fs)

    logger.info("%d/%d windows gait -> %d bouts totalling %d s",
                int(window_preds.sum()), len(window_preds), len(bouts),
                int(merged.sum()))
    return merged, bouts
