import csv

import numpy as np
import pytest

from gesture.data.datasets import ALL_CODES, BACKGROUND_CODES, IPN, ZENODO, dataset_of
from gesture.data.recording import list_videos, load_recording
from gesture.data.zenodo import build_recording, convert

T = 12


def hand(scale=1.0, x=0.5):
    """A hand in normalized coordinates of a 1920x1080 image; ``scale`` sets its size."""
    lm = np.full((21, 3), 0.0, np.float32)
    lm[:, 0], lm[:, 1] = x, 0.5
    lm[9, 1] -= 0.1 * scale  # middle knuckle above the wrist
    lm[5, 0] -= 0.03 * scale
    lm[17, 0] += 0.03 * scale
    return lm


def clip(start=3, end=6, class_id=4, subject=7, repetition=2):
    landmarks = np.full((T, 2, 21, 3), np.nan, np.float32)
    num_hands = np.zeros(T, np.int8)
    for t in range(1, T):  # frame 0 has no hand
        landmarks[t, 0], num_hands[t] = hand(), 1
    landmarks[5, 1], num_hands[5] = hand(scale=1.2, x=0.52), 2  # duplicate skeleton, slightly larger
    return {"landmarks": landmarks, "num_hands": num_hands, "width": np.array(1920), "height": np.array(1080),
            "class_id": np.array(class_id), "subject": np.array(subject), "repetition": np.array(repetition),
            "gesture_start": np.array(start), "gesture_end": np.array(end)}


def test_build_recording():
    rec = build_recording(clip())
    assert (rec.video, rec.subject, rec.image_size) == ("Z_c04_u07_r2", "Z_U07", (1920, 1080))
    np.testing.assert_array_equal(rec.present, [False] + [True] * (T - 1))
    np.testing.assert_array_equal(rec.bounds, [[0, 3], [3, 7], [7, T]])  # gesture_end is inclusive
    assert rec.labels.tolist() == ["Z00", "Z04", "Z00"]
    np.testing.assert_allclose(rec.landmarks[5], hand(scale=1.2, x=0.52))  # the larger skeleton


def test_build_recording_drops_empty_idle_and_rejects_bad_timing():
    rec = build_recording(clip(start=0, end=T - 1))
    assert rec.labels.tolist() == ["Z04"]
    with pytest.raises(ValueError, match="gesture frames"):
        build_recording(clip(start=5, end=T))


def test_convert(tmp_path):
    extracted = tmp_path / "extracted"
    rows = []
    for subject in (1, 2):
        path = f"clips/class_04/user{subject:02d}_r1.npz"
        (extracted / path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(extracted / path, **clip(subject=subject, repetition=1))
        rows.append({"path": path, "class_id": 4, "subject": subject, "repetition": 1, "n_frames": T})
    with (extracted / "index.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    convert(tmp_path)
    videos = list_videos(tmp_path)
    assert [(v.video, v.subject, v.split, v.num_frames) for v in videos] == [
        ("Z_c04_u01_r1", "Z_U01", "train", T), ("Z_c04_u02_r1", "Z_U02", "train", T)]
    assert load_recording("Z_c04_u02_r1", "raw", tmp_path).labels.tolist() == ["Z00", "Z04", "Z00"]


def test_dataset_table():
    assert dataset_of("TUP") is IPN and dataset_of("Z04") is ZENODO
    with pytest.raises(ValueError, match="unknown"):
        dataset_of("XYZ")
    assert len(ALL_CODES) == len(set(ALL_CODES)) == 15 + 28 + 919 + 28  # IPN, Zenodo, ASL, Jester
    assert BACKGROUND_CODES == {"NOG"}  # Zenodo idle is not background
