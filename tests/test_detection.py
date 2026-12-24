"""Bout detection: windowing, static pre-filtering, second mapping, bout assembly.

tests/test_bouts.py covers the OLD implementation in RUSH/rush_pipeline.py, including the
xfail for its empty-input crash. This covers the port, where that case works.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from gait_quality import detection
from gait_quality.config import load_config
from gait_quality.weights import build_model

EXTRACTION_PATH = Path("D:/RUSH/rush_pipeline/extraction/gait_detection.py")

TARGET_FS = 30
WINDOW_LEN = 300
STEP_LEN = 30


def spans(pred):
    d = np.diff(np.concatenate([[0], np.asarray(pred, dtype=int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


# ------------------------------------------------------------------ windowing

def test_windows_have_the_expected_shape_and_stride():
    acc = np.arange(3000 * 3, dtype=float).reshape(3000, 3)
    windows = detection.make_windows(acc, WINDOW_LEN, STEP_LEN)

    assert windows.shape == ((3000 - 300) // 30 + 1, 300, 3)
    np.testing.assert_array_equal(windows[0], acc[:300])
    np.testing.assert_array_equal(windows[1], acc[30:330])


def test_windows_are_a_view_not_a_copy():
    """Overlapping windows must not duplicate the signal.

    At the shipped 10 s window / 1 s step every sample appears in 10 windows, so
    materialising them costs ten times the recording -- about 9 GB of float64 for
    a week at 30 Hz, before the batches are moved to the device.
    """
    rng = np.random.default_rng(0)
    acc = rng.normal(size=(5000, 3))
    windows = detection.make_windows(acc, WINDOW_LEN, STEP_LEN)

    n = (len(acc) - WINDOW_LEN) // STEP_LEN + 1
    expected = np.stack([acc[i * STEP_LEN: i * STEP_LEN + WINDOW_LEN] for i in range(n)])
    np.testing.assert_array_equal(windows, expected)
    assert windows.base is not None, "make_windows copied the signal"


def test_recording_shorter_than_one_window_yields_none():
    assert len(detection.make_windows(np.zeros((100, 3)), WINDOW_LEN, STEP_LEN)) == 0


def test_exactly_one_window():
    assert len(detection.make_windows(np.zeros((300, 3)), WINDOW_LEN, STEP_LEN)) == 1


# ------------------------------------------------------------------ merge_bouts

def test_empty_input_returns_zeros_instead_of_raising():
    """The bug in the old implementation: this is an ordinary result, not an error."""
    out = detection.merge_bouts(np.zeros(600, dtype=int), min_bout_sec=10, merge_gap_sec=3)
    assert out.sum() == 0
    assert len(out) == 600


def test_zero_length_input():
    assert len(detection.merge_bouts(np.array([], dtype=int))) == 0


def test_short_bouts_dropped_long_bouts_kept():
    pred = np.zeros(100, dtype=int)
    pred[10:15] = 1                 # 5 s -> dropped
    pred[40:60] = 1                 # 20 s -> kept
    assert spans(detection.merge_bouts(pred, 10, 3)) == [(40, 60)]


def test_gap_bridging_and_chain_merging():
    pred = np.zeros(100, dtype=int)
    pred[0:5] = 1
    pred[7:12] = 1
    pred[14:19] = 1                 # three 5 s bouts, 2 s gaps -> one 19 s bout
    assert spans(detection.merge_bouts(pred, 10, 3)) == [(0, 19)]


def test_gap_exactly_at_the_threshold_is_merged():
    pred = np.zeros(100, dtype=int)
    pred[0:8] = 1
    pred[11:19] = 1                 # 3 s gap, merge_gap_sec=3
    assert spans(detection.merge_bouts(pred, 10, 3)) == [(0, 19)]


def test_gap_one_over_the_threshold_is_not_merged():
    pred = np.zeros(100, dtype=int)
    pred[0:12] = 1
    pred[16:30] = 1                 # 4 s gap
    assert spans(detection.merge_bouts(pred, 10, 3)) == [(0, 12), (16, 30)]


def test_matches_the_old_implementation_on_ordinary_input():
    """The port must not change results for inputs the old code handled."""
    from rush_pipeline import merge_gait_bouts

    rng = np.random.default_rng(0)
    for _ in range(200):
        pred = np.zeros(300, dtype=int)
        for _ in range(rng.integers(1, 8)):
            start = rng.integers(0, 280)
            pred[start:start + rng.integers(1, 40)] = 1
        if pred.sum() == 0:
            continue
        np.testing.assert_array_equal(
            detection.merge_bouts(pred.copy(), 10, 3),
            merge_gait_bouts(pred.copy(), 1, 10, 3),
        )


# ------------------------------------------------------------------ second mapping

def test_window_labels_go_to_their_centre_second():
    preds = np.zeros(20, dtype=int)
    preds[0] = 1                    # window 0 spans [0, 10) -> centre second 5
    seconds = detection.window_predictions_to_seconds(preds, window_sec=10)
    assert seconds[5] == 1
    assert seconds.sum() == 1


def test_second_series_is_longer_than_the_window_series():
    seconds = detection.window_predictions_to_seconds(np.zeros(100, dtype=int), 10)
    assert len(seconds) == 100 + 10 - 1


# ------------------------------------------------------------------ bout metadata

def test_bout_metadata():
    pred = np.zeros(100, dtype=int)
    pred[10:30] = 1
    pred[50:65] = 1

    bouts = detection.detect_bouts(pred, TARGET_FS)
    assert [b["bout_id"] for b in bouts] == [1, 2]
    assert bouts[0] == {"bout_id": 1, "start_sec": 10, "end_sec": 30, "duration_sec": 20,
                        "start_sample": 300, "end_sample": 900}
    assert bouts[1]["duration_sec"] == 15


def test_no_bouts_from_an_empty_prediction():
    assert detection.detect_bouts(np.zeros(100, dtype=int), TARGET_FS) == []


# ------------------------------------------------------------------ Otsu pre-filter

def test_otsu_threshold_separates_two_modes():
    quiet = np.full(500, 1e-6)
    active = np.full(500, 1e-1)
    threshold = detection.otsu_threshold_log(np.concatenate([quiet, active]))
    assert 1e-6 < threshold < 1e-1


def test_otsu_on_constant_and_empty_input():
    assert detection.otsu_threshold_log(np.array([])) == 0.0
    assert detection.otsu_threshold_log(np.full(100, 0.5)) == 0.5


@pytest.mark.skipif(not EXTRACTION_PATH.exists(), reason="reference not available")
def test_otsu_matches_the_reference():
    spec = importlib.util.spec_from_file_location("_ref_detection", EXTRACTION_PATH)
    ref = importlib.util.module_from_spec(spec)
    sys.modules["_ref_detection"] = ref
    spec.loader.exec_module(ref)

    rng = np.random.default_rng(3)
    values = np.abs(rng.lognormal(-8, 3, size=5000))
    assert detection.otsu_threshold_log(values) == pytest.approx(
        ref._otsu_threshold_log(values), rel=1e-12)


# ------------------------------------------------------------------ end to end

@pytest.fixture(scope="module")
def detector():
    cfg = load_config()
    return build_model(cfg.models.gait_detection, epoch_len=cfg.pipeline.epoch_len), cfg


def test_static_prefilter_does_not_change_the_result(detector, real_bout):
    """The pre-filter is a speed optimisation; it must not alter any window's label.

    Windows it skips are labelled non-gait, which is what the classifier returns for them
    anyway -- so filtered and unfiltered runs must agree exactly.
    """
    model, cfg = detector
    kwargs = dict(model=model, device="cpu", window_len=WINDOW_LEN, step_len=STEP_LEN,
                  batch_size=cfg.pipeline.inference_batch_size)

    filtered = detection.run_gait_detection(real_bout, filter_static=True, **kwargs)
    unfiltered = detection.run_gait_detection(real_bout, filter_static=False, **kwargs)

    disagreements = int((filtered != unfiltered).sum())
    assert disagreements == 0, (
        f"{disagreements}/{len(filtered)} windows differ. The Otsu threshold is "
        f"discarding windows the classifier would have called gait."
    )


def test_detection_finds_the_real_walking_bout(detector, real_bout):
    """End to end on 27 minutes of known continuous walking: one long bout."""
    model, cfg = detector
    merged, bouts = detection.find_bouts(real_bout, model, "cpu", cfg.pipeline)

    walking_minutes = merged.sum() / 60
    assert walking_minutes > 25, f"only {walking_minutes:.1f} min detected of ~27"
    assert len(bouts) <= 3, f"expected a single continuous bout, got {len(bouts)}"
    assert max(b["duration_sec"] for b in bouts) > 1400


def test_short_recording_does_not_crash(detector):
    """Five minutes: the old pipeline raised ValueError here via batch_size = n // 500."""
    model, cfg = detector
    rng = np.random.default_rng(0)
    acc = rng.normal(0, 0.05, size=(5 * 60 * TARGET_FS, 3))
    acc[:, 1] += 1.0

    merged, bouts = detection.find_bouts(acc, model, "cpu", cfg.pipeline)
    assert len(merged) > 0
    assert isinstance(bouts, list)


def test_recording_shorter_than_one_window_returns_empty(detector):
    model, cfg = detector
    merged, bouts = detection.find_bouts(np.zeros((100, 3)), model, "cpu", cfg.pipeline)
    assert len(merged) == 0 and bouts == []


def test_otsu_threshold_is_capped_at_the_static_ceiling():
    """Otsu always splits, even with one mode. The cap is what stops it eating real gait.

    A recording that is entirely active has no stationary mode, so Otsu lands in the
    middle of the active distribution -- three orders of magnitude above a still device.
    """
    rng = np.random.default_rng(0)
    active_only = np.abs(rng.lognormal(np.log(3e-2), 0.6, size=2000))

    raw = detection.otsu_threshold_log(active_only)
    assert raw > detection.STATIC_VARIANCE_CEILING, (
        "precondition: on single-mode active data Otsu should exceed the ceiling"
    )
    assert (active_only <= raw).mean() > 0.2, "precondition: it discards a real fraction"


def test_ceiling_preserves_every_window_of_an_all_walking_recording(detector, real_bout):
    """The concrete regression: 779/1619 real gait windows were being discarded."""
    model, cfg = detector
    kwargs = dict(model=model, device="cpu", window_len=WINDOW_LEN, step_len=STEP_LEN,
                  batch_size=cfg.pipeline.inference_batch_size, filter_static=True)

    with_ceiling = detection.run_gait_detection(real_bout, **kwargs)
    without_ceiling = detection.run_gait_detection(
        real_bout, static_variance_ceiling=float("inf"), **kwargs)

    assert with_ceiling.sum() > without_ceiling.sum() + 700, (
        f"the ceiling should recover ~779 suppressed windows; "
        f"got {with_ceiling.sum()} vs {without_ceiling.sum()}"
    )


def test_static_windows_are_still_filtered(detector):
    """The cap must not disable the optimisation on data that does have a static mode."""
    model, cfg = detector
    rng = np.random.default_rng(1)

    still = rng.normal(0, 0.001, size=(20 * 60 * TARGET_FS, 3))   # device on a table
    still[:, 1] += 1.0
    active = rng.normal(0, 0.2, size=(5 * 60 * TARGET_FS, 3))
    active[:, 1] += 1.0
    acc = np.concatenate([still, active])

    windows = detection.make_windows(acc, WINDOW_LEN, STEP_LEN)
    variance = np.var(windows, axis=1).mean(axis=1)
    threshold = min(detection.otsu_threshold_log(variance),
                    detection.STATIC_VARIANCE_CEILING)

    filtered_fraction = (variance <= threshold).mean()
    assert filtered_fraction > 0.5, (
        f"only {filtered_fraction:.0%} of windows filtered; the static optimisation is "
        f"no longer doing its job"
    )
