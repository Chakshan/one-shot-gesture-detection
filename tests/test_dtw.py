import numpy as np
import pytest
from dtw import dtw as reference_dtw

from gesture.data.recording import Recording
from gesture.dtw import DTWDetector, dtw_distance


def reference(x, y, window_size=None):
    kwargs = {"window_type": "sakoechiba", "window_args": {"window_size": window_size}} if window_size else {}
    return reference_dtw(x, y, step_pattern="symmetric2", distance_only=True, **kwargs).normalizedDistance


@pytest.mark.parametrize("band", [0.25, 1.0])
def test_matches_dtw_python(band):
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(6, 32, 5)), rng.normal(size=(32, 5))
    ours = dtw_distance(x, y, band=band)
    window = int(band * 32) if band < 1 else None
    np.testing.assert_allclose(ours, [reference(xi, y, window) for xi in x], rtol=1e-10)


def test_matches_dtw_python_unequal_lengths():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(3, 20, 4)), rng.normal(size=(32, 4))
    np.testing.assert_allclose(dtw_distance(x, y, band=1.0), [reference(xi, y) for xi in x], rtol=1e-10)


def test_time_warp_is_cheap():
    t = np.linspace(0, 1, 32)
    y = np.stack([np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)], axis=1)
    warped = np.stack([np.sin(2 * np.pi * t**1.3), np.cos(2 * np.pi * t**1.3)], axis=1)
    shuffled = y[np.random.default_rng(0).permutation(32)]
    d = dtw_distance(np.stack([y, warped, shuffled]), y)
    assert d[0] == pytest.approx(0.0)
    assert d[1] < 0.2 * d[2]


def moving_hand_recording(num_frames=120, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.3, 0.7, (21, 3)).astype(np.float32)
    drift = np.cumsum(rng.normal(0, 0.005, (num_frames, 1, 3)), axis=0).astype(np.float32)
    jitter = rng.normal(0, 0.01, (num_frames, 21, 3)).astype(np.float32)
    landmarks = base + drift + jitter
    return Recording("v", "s", landmarks, np.ones(num_frames, bool), np.zeros((0, 2), np.int32), np.zeros(0, str),
                     (640, 480))


def test_detector_shape_and_causality():
    rec = moving_hand_recording()
    det = DTWDetector()
    det.register({"A": (rec, 10, 40), "B": (rec, 50, 95)})
    ends = np.arange(2, 101, 2)
    scores = det.score(rec, ends)
    assert scores.shape == (len(ends), 2) and np.isfinite(scores).all()

    # Changing frames at or after an end must not change that end's row.
    altered = np.array(rec.landmarks)
    altered[60:] += 0.1
    rec2 = Recording("v", "s", altered, np.array(rec.present), np.array(rec.bounds), np.array(rec.labels),
                     rec.image_size)
    scores2 = det.score(rec2, ends)
    early = ends <= 60
    np.testing.assert_array_equal(scores[early], scores2[early])
    assert not np.allclose(scores[~early], scores2[~early])


def test_demo_matches_itself_best():
    rec = moving_hand_recording()
    det = DTWDetector()
    det.register({"A": (rec, 10, 40)})
    scores = det.score(rec, np.arange(2, 121, 2))[:, 0]
    assert scores[np.flatnonzero(np.arange(2, 121, 2) == 40)[0]] == pytest.approx(scores.min())
