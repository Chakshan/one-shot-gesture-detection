"""Convert our MediaPipe extraction of the Zenodo 16040322 gesture videos into Recordings.

The dataset (Porcu, Floris, Atzori; CC BY 4.0): 21 subjects x 27 classes x 3 repetitions = 1,701
clips, each 120 frames at 30 fps, 1920x1080, holding exactly one gesture whose first and last
frame come from the dataset's timing CSV. Classes are in `gesture.data.datasets.ZENODO`.

Landmarks were extracted on a separate machine (``scratchpad/zenodo_explore/scripts/extract_all.py``
at the time; MediaPipe 0.10.14 legacy Hands, model complexity 1, detection and tracking
confidence 0.5, up to 2 hands) into ``extracted/clips/class_CC/userUU_rK.npz`` plus
``extracted/index.csv``, under ``ZENODO.data_dir``. Each clip becomes one Recording:

- one hand per frame by `gesture.data.features.largest_hand` (a second skeleton is always the
  same hand detected twice);
- segments: ``Z00`` idle before, the gesture, ``Z00`` idle after (empty idle segments dropped);
- every video in the ``"train"`` split (the dataset has no official split);
- names ``Z_cCC_uUU_rK`` and subjects ``Z_UUU``, prefixed so they never collide with IPN's.
"""

import csv
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from gesture.data.datasets import ZENODO
from gesture.data.features import largest_hand
from gesture.data.recording import Recording, VideoInfo, recording_path, save_recording, save_video_index

IDLE = "Z00"


def video_name(class_id: int, subject: int, repetition: int) -> str:
    return f"Z_c{class_id:02d}_u{subject:02d}_r{repetition}"


def subject_name(subject: int) -> str:
    return f"Z_U{subject:02d}"


def build_recording(clip: Mapping[str, np.ndarray]) -> Recording:
    """One extracted clip (the arrays of its ``.npz``) as a Recording."""
    c, u, k = int(clip["class_id"]), int(clip["subject"]), int(clip["repetition"])
    video = video_name(c, u, k)
    image_size = (int(clip["width"]), int(clip["height"]))
    hands, counts = clip["landmarks"], clip["num_hands"]  # [T, slots, 21, 3], [T]
    num_frames = len(counts)
    landmarks = np.full(hands.shape[:1] + hands.shape[2:], np.nan, np.float32)
    for t in np.flatnonzero(counts > 0):
        candidates = hands[t, : counts[t]]
        landmarks[t] = candidates[largest_hand(candidates[..., :2] * np.array(image_size, np.float32))]
    present = ~np.isnan(landmarks).any(axis=(1, 2))
    landmarks[~present] = np.nan

    start, last = int(clip["gesture_start"]), int(clip["gesture_end"])  # last frame included
    if not 0 <= start <= last < num_frames:
        raise ValueError(f"{video}: gesture frames {start}-{last} outside 0..{num_frames - 1}")
    segments = [(IDLE, 0, start), (f"Z{c:02d}", start, last + 1), (IDLE, last + 1, num_frames)]
    segments = [s for s in segments if s[2] > s[1]]
    bounds = np.array([(a, b) for _, a, b in segments], np.int32)
    labels = np.array([code for code, _, _ in segments], dtype=str)
    return Recording(video, subject_name(u), landmarks, present, bounds, labels, image_size)


def convert(data_dir: Path = ZENODO.data_dir) -> None:
    """Write the video index and every Recording not already on disk (delete ``processed/`` to rebuild)."""
    extracted = data_dir / "extracted"
    with (extracted / "index.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    videos, built = [], 0
    for row in rows:
        video = video_name(int(row["class_id"]), int(row["subject"]), int(row["repetition"]))
        videos.append(VideoInfo(video, subject_name(int(row["subject"])), "train", int(row["n_frames"])))
        if recording_path(video, "raw", data_dir).exists():
            continue
        with np.load(extracted / row["path"], allow_pickle=False) as clip:
            save_recording(build_recording(clip), "raw", data_dir)
        built += 1
    save_video_index(sorted(videos, key=lambda v: v.video), data_dir)
    print(f"  built {built}, already present {len(rows) - built}")
