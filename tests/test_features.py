import numpy as np
import pytest

from gesture.data.features import (
    MAX_LOG_SIZE_CHANGE,
    NUM_FEATURES,
    WINDOW_FRAMES,
    hand_size,
    largest_hand,
    window_frame_indices,
    windows,
)
from gesture.data.recording import Recording

SHAPE, MOVE, SIZE, PRESENT = slice(0, 40), slice(40, 42), 42, 43


def hand_px(scale=1.0, offset=(320.0, 240.0)):
    """A fixed hand in pixels: realistic palm points, arbitrary fingers. Wrist at ``offset``."""
    rng = np.random.default_rng(0)
    xy = rng.uniform(-100, 100, (21, 2))
    xy[0] = (0, 0)  # wrist
    xy[5], xy[9], xy[17] = (-25, -90), (0, -95), (40, -75)  # index, middle, pinky knuckles
    return xy * scale + np.array(offset)


def recording(frames_px, image_size=(640, 480), present=None):
    """Recording from per-frame pixel hands (z = 0), normalized by ``image_size``."""
    xy = np.asarray(frames_px, np.float64) / np.array(image_size)
    landmarks = np.concatenate([xy, np.zeros((*xy.shape[:2], 1))], axis=-1).astype(np.float32)
    present = np.ones(len(xy), bool) if present is None else np.asarray(present, bool)
    landmarks[~present] = np.nan
    return Recording("v", "s", landmarks, present, np.zeros((0, 2), np.int32), np.zeros(0, str), image_size)


def test_window_frame_indices():
    idx = window_frame_indices(np.array([90, 200]), seconds=3)
    assert idx.shape == (2, WINDOW_FRAMES)
    assert idx[0, 0] == 0 and idx[0, -1] == 89  # first and newest frame of [0, 90)
    assert idx[1, 0] == 110 and idx[1, -1] == 199
    assert np.isclose(np.diff(idx[0]).mean(), 89 / 31)
    assert window_frame_indices(np.array([10]), seconds=1)[0, 0] == -20  # starts before the video


def test_output_shapes_and_absent_frames():
    rec = recording([hand_px()] * 40, present=[False] * 20 + [True] * 20)
    feats, mask = windows(rec, np.array([40]), seconds=1)  # frames [10, 40): half absent
    assert feats.shape == (1, WINDOW_FRAMES, NUM_FEATURES) and feats.dtype == np.float32
    np.testing.assert_array_equal(feats[0, :, PRESENT], mask[0])
    assert (feats[~mask] == 0).all() and (~mask).any()


def test_window_before_video_start_is_all_zero():
    rec = recording([hand_px()] * 40, present=[False] * 35 + [True] * 5)
    feats, mask = windows(rec, np.array([30]), seconds=1)
    assert not mask.any() and (feats == 0).all()


def test_aspect_ratio_and_resolution_invariance():
    a = recording([hand_px()], image_size=(640, 480))
    b = recording([hand_px(scale=1.5, offset=(640, 360))], image_size=(1280, 720))
    fa, _ = windows(a, np.array([1]), seconds=1)  # each Recording's own image size is used
    fb, _ = windows(b, np.array([1]), seconds=1)
    np.testing.assert_allclose(fa, fb, atol=1e-5)


def test_wrong_image_size_distorts_shape():
    """The bug image sizes on Recordings prevent: 16:9 landmarks read as 4:3 change the features."""
    a = recording([hand_px()], image_size=(1920, 1080))
    squashed = Recording(a.video, a.subject, np.array(a.landmarks), np.array(a.present), np.array(a.bounds),
                         np.array(a.labels), (640, 480))
    fa, _ = windows(a, np.array([1]), seconds=1)
    fs, _ = windows(squashed, np.array([1]), seconds=1)
    assert np.abs(fa - fs).max() > 0.1


def test_largest_hand():
    small, big = hand_px(scale=1.0), hand_px(scale=1.3)
    assert largest_hand(np.stack([small, big])) == 1
    assert largest_hand(np.stack([big, small])) == 0
    assert largest_hand(big[None]) == 0


def test_movement_and_size_change_relative_to_first_present_frame():
    frames = [hand_px()] * 30 + [hand_px(scale=2.0, offset=(380, 240))] * 30
    present = [False] * 5 + [True] * 55
    rec = recording(frames, present=present)
    feats, mask = windows(rec, np.array([60]), seconds=2)
    last = feats[0, -1]
    # Reference = first sampled frame with a hand (frame 6; 0-4 are absent): wrist (320, 240), size 95 px.
    np.testing.assert_allclose(last[MOVE], [60 / 95, 0], atol=1e-5)
    np.testing.assert_allclose(last[SIZE], np.log(2.0), atol=1e-5)
    # Shape is unchanged by scaling and moving the hand.
    np.testing.assert_allclose(last[SHAPE], feats[0, mask[0].argmax(), SHAPE], atol=1e-5)


def test_size_change_is_clipped():
    rec = recording([hand_px()] * 15 + [hand_px(scale=5.0)] * 15)
    feats, _ = windows(rec, np.array([30]), seconds=1)
    assert feats[0, -1, SIZE] == pytest.approx(MAX_LOG_SIZE_CHANGE)


def test_hand_size_survives_palm_tilting_toward_camera():
    flat = hand_px(offset=(0, 0))
    tilted = flat * np.array([1.0, 0.1])  # fingers pointing at the camera: vertical extent collapses
    single_bone = lambda xy: np.linalg.norm(xy[9] - xy[0])
    assert single_bone(tilted) / single_bone(flat) == pytest.approx(0.1)
    assert hand_size(tilted) / hand_size(flat) > 0.6  # index-to-pinky keeps most of its length


def test_rejects_out_of_range_ends():
    rec = recording([hand_px()] * 10)
    with pytest.raises(ValueError):
        windows(rec, np.array([0]), seconds=1)
    with pytest.raises(ValueError):
        windows(rec, np.array([11]), seconds=1)


def test_position_columns_append_the_wrist_image_position():
    from gesture.data.features import POSITION, num_features
    frames = [hand_px(offset=(320 + 10 * t, 240 - 5 * t)) for t in range(30)]
    present = np.ones(30, bool)
    present[:3] = False
    rec = recording(frames, image_size=(640, 480), present=present)
    plain, mask = windows(rec, np.array([30]), seconds=1)
    feats, mask2 = windows(rec, np.array([30]), seconds=1, position=True)
    assert num_features(True) == NUM_FEATURES + 2 and feats.shape == (1, WINDOW_FRAMES, NUM_FEATURES + 2)
    np.testing.assert_array_equal(mask, mask2)
    np.testing.assert_array_equal(feats[..., :NUM_FEATURES], plain)  # the 44 features are unchanged
    idx = window_frame_indices(np.array([30]), seconds=1)[0]
    expected = (np.array([[10 * t, -5 * t] for t in idx], np.float32)) / 480  # centre (320, 240) -> (0, 0), image heights
    np.testing.assert_allclose(feats[0, mask[0], POSITION], expected[mask[0]], atol=1e-5)
    np.testing.assert_array_equal(feats[0, ~mask[0], POSITION], 0.0)  # no hand, no position
