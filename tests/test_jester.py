import csv

import numpy as np

from gesture.data.datasets import JESTER, dataset_of, jester_code
from gesture.data.jester import build_recording, convert
from gesture.data.recording import list_videos, load_recording
from gesture.encoder.presets import JESTER_HELD_OUT, PRESETS


def clip(frames=12, hand_from=3, hand_to=9, x=0.3):
    """``frames`` frames at 12 fps with one hand (wrist at ``x``) in frames ``[hand_from, hand_to)``."""
    hands = np.full((frames, 2, 21, 3), np.nan, np.float32)
    hand = np.random.default_rng(0).uniform(0.4, 0.6, (21, 3)).astype(np.float32)
    hand[:, 0] += x - hand[0, 0]
    hands[hand_from:hand_to, 0] = hand
    handedness = np.full((frames, 2), "", dtype="<U5")
    handedness[hand_from:hand_to, 0] = "Left"
    return {"hands": hands, "handedness": handedness, "timestamps_ms": np.round(np.arange(frames) * 1000 / 12),
            "image_width": np.array(176), "image_height": np.array(100)}


def test_build_recording_resamples_segments_and_never_mirrors():
    rec = build_recording(clip(), "123", "Thumb Up")
    assert rec.video == rec.subject == "J_123" and rec.image_size == (176, 100)
    assert rec.num_frames == 29  # last timestamp 917 ms = 27.5 steps of 1/30 s, rounded to 28, plus frame 0
    assert rec.labels.tolist() == ["J00", "J_THUMB_UP", "J00"]
    a, b = rec.bounds[1]
    assert rec.present[a:b].all() and not rec.present[:a].any() and not rec.present[b:].any()
    assert np.allclose(rec.landmarks[a, 0, 0], 0.3)  # "Left" hands stay where they are: not mirrored


def test_build_recording_without_hand_is_none():
    assert build_recording(clip(hand_from=0, hand_to=0), "1", "Thumb Up") is None


def test_convert(tmp_path):
    extracted = tmp_path / "extracted"
    (extracted / "train").mkdir(parents=True)
    (extracted / "val").mkdir()
    rows = [("1", "train", "Thumb Up", clip()), ("2", "val", "Stop Sign", clip()), ("3", "train", "Stop Sign", clip(hand_to=0))]
    for video, split, _, c in rows:
        np.savez(extracted / split / f"{video}.npz", **c)
    with (extracted / "index.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video", "split", "label", "num_frames", "frames_with_hand", "image_width", "image_height", "fps"])
        writer.writerows([(v, s, label, 12, 6, 176, 100, 12) for v, s, label, _ in rows])
    convert(tmp_path)
    videos = list_videos(tmp_path)
    assert [(v.video, v.subject, v.split) for v in videos] == [("J_1", "J_1", "train"), ("J_2", "J_2", "val")]
    assert load_recording("J_2", "raw", tmp_path).labels.tolist() == ["J00", "J_STOP_SIGN", "J00"]


def test_jester_codes_and_preset():
    assert dataset_of("J_THUMB_UP") is JESTER and jester_code("Stop Sign") == "J_STOP_SIGN"
    assert len(JESTER.classes) == 28
    kept = PRESETS["jester"]
    assert len(kept) == 17 and not set(kept) & set(JESTER_HELD_OUT)
    assert {"J_SWIPING_LEFT", "J_ZOOMING_IN_WITH_TWO_FINGERS", "J_NO_GESTURE"} <= set(JESTER_HELD_OUT)
