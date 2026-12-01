"""Convert our MediaPipe extraction of Jester clips into Recordings.

The extraction (`gesture.data.jester_extract`, MediaPipe Tasks HandLandmarker 1.2.3 like ASL's) lives
under ``JESTER.data_dir / "extracted"``: ``index.csv`` (``video, split, label, num_frames,
frames_with_hand, image_width, image_height, fps``) and ``<split>/<video>.npz`` in the ASL layout
(``hands [T, 2, 21, 3]``, ``handedness``, ``timestamps_ms``, ``image_width``, ``image_height``). Each
clip becomes one Recording:

- resampled from 12 fps to `gesture.config.FPS` by nearest frame (`gesture.data.asl.resample_indices`);
- one hand per frame by `gesture.data.features.largest_hand`; frames whose hand has zero size are
  dropped as degenerate; clips without any hand are dropped (about 17% in a 150-clip pilot: the hand
  is never found in the 100 px frames);
- never mirrored, unlike ASL: Jester's classes name directions in the image ("Sliding Two Fingers
  Left"), so mirroring a left-handed clip would turn it into another class;
- segments: ``J00`` idle, the gesture from the first to the last frame with a hand, ``J00`` idle;
- splits: Jester's official ``train`` and ``validation`` (as ``"val"``). The labels carry no person
  ids, so each clip is its own subject (``J_<id>``): queries then come from another clip, nearly
  always another of the 1,376 people, but nothing can be split or paired by person;
- names ``J_<id>``, codes `gesture.data.datasets.jester_code`.
"""

import csv
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from gesture.data.asl import resample_indices
from gesture.data.datasets import JESTER, jester_code
from gesture.data.features import hand_size, largest_hand
from gesture.data.recording import Recording, VideoInfo, recording_path, save_recording, save_video_index

IDLE = "J00"


def video_name(clip: str) -> str:
    return f"J_{clip}"


def build_recording(clip: Mapping[str, np.ndarray], video: str, label: str) -> Recording | None:
    """One extracted clip as a Recording, or None if it has no usable hand."""
    image_size = (int(clip["image_width"]), int(clip["image_height"]))
    scale = np.array(image_size, np.float32)
    hands = clip["hands"][resample_indices(clip["timestamps_ms"])]  # [T, slots, 21, 3]
    landmarks = np.full(hands.shape[:1] + hands.shape[2:], np.nan, np.float32)
    slots = ~np.isnan(hands).any(axis=(2, 3))
    for t in np.flatnonzero(slots.any(1)):
        idx = np.flatnonzero(slots[t])
        landmarks[t] = hands[t, idx[largest_hand(hands[t, idx, :, :2] * scale)]]
    present = ~np.isnan(landmarks).any(axis=(1, 2))
    present &= hand_size(np.nan_to_num(landmarks[..., :2]) * scale) > 0
    landmarks[~present] = np.nan
    if not present.any():
        return None
    first, last = np.flatnonzero(present)[[0, -1]]
    segments = [(IDLE, 0, first), (jester_code(label), first, last + 1), (IDLE, last + 1, len(present))]
    segments = [s for s in segments if s[2] > s[1]]
    return Recording(video_name(video), video_name(video), landmarks, present,
                     np.array([(a, b) for _, a, b in segments], np.int32),
                     np.array([code for code, _, _ in segments], dtype=str), image_size)


def convert(data_dir: Path = JESTER.data_dir) -> None:
    """Write the video index and every Recording not already on disk (delete ``processed/`` to rebuild)."""
    extracted = data_dir / "extracted"
    with (extracted / "index.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    videos, dropped, built = [], 0, 0
    for row in rows:
        name = video_name(row["video"])
        path = recording_path(name, "raw", data_dir)
        if path.exists():
            with np.load(path) as f:
                num_frames = len(f["present"])
        else:
            with np.load(extracted / row["split"] / f"{row['video']}.npz", allow_pickle=False) as f:
                rec = build_recording({k: f[k] for k in f.files}, row["video"], row["label"])
            if rec is None:
                dropped += 1
                continue
            save_recording(rec, "raw", data_dir)
            num_frames, built = rec.num_frames, built + 1
        videos.append(VideoInfo(name, name, row["split"], num_frames))
    save_video_index(sorted(videos, key=lambda v: v.video), data_dir)
    print(f"  built {built}, already present {len(videos) - built}, dropped without any hand {dropped}")
    print(f"  clips per split: {dict(Counter(v.split for v in videos))}")
