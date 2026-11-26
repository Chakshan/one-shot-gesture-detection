"""Recording: one video as a sequence of hand landmarks plus its labeled gesture segments.

A Recording is the unit every later stage reads (feature extraction, training-window sampling,
detectors, evaluation). It deliberately stores landmarks, not model features: some planned
features (wrist displacement, log hand-size change) are measured relative to the first frame of
a window, so they cannot be precomputed per frame, and feature choices are expected to change.
Computing features at load time keeps those changes to a code edit instead of a dataset rebuild.

Only one hand is stored per frame. In the IPN HandS corrected landmarks, 99.85% of the 538,713
frames inside gesture segments show exactly one hand (0.14% show two), so a second hand slot
would almost always be empty. How the hand is chosen when MediaPipe reports two is documented
in `gesture.data.features.largest_hand`. Supporting two-handed gestures later would mean adding a
hand axis to `landmarks` and `present`.

Segment labels are class codes (`gesture.data.datasets`), not positions in a table, so a file
means the same thing whatever order any code table is in. Each Recording carries the size of the
image its landmarks were normalized by: features convert back to pixels with it, and a wrong
aspect ratio would silently squash every hand.

This module owns the files: other code gets Recordings only through `load_recording` and video
metadata only through `list_videos`. Dataset modules (`gesture.data.ipn_hands`,
`gesture.data.zenodo`) build Recordings and write them with `save_recording` and
`save_video_index`. The files are one ``.npz`` per video and source, plus a CSV index, under a
dataset's ``data_dir``.
"""

import csv
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

import numpy as np

from gesture.config import IPN_DIR, LANDMARK_DIMS, NUM_LANDMARKS

Source = Literal["raw", "corrected"]
"""Which landmarks a Recording holds.

``raw``: MediaPipe Hands predictions, the input a live system would see.
``corrected``: manually corrected landmarks from IPN HandS, used only as an oracle to separate
tracking errors from model errors.
"""
SOURCES: tuple[Source, ...] = get_args(Source)


@dataclass(frozen=True)
class Recording:
    """One video's landmarks and gesture labels, validated on construction.

    Attributes:
        video: Video name, e.g. ``"1CM1_1_R_#217"``.
        subject: Subject id, e.g. ``"1CM1_1"``.
        landmarks: float32 ``[T, 21, 3]``, one hand's (x, y, z) per frame at the recording's
            native frame rate. x and y are normalized by image width and height and may fall
            outside [0, 1]; z is MediaPipe's relative depth. NaN wherever ``present`` is False.
        present: bool ``[T]``, whether a hand was found in each frame.
        bounds: int32 ``[S, 2]`` segment ``(start, end)`` with 0-based frame indices and ``end``
            excluded, so ``landmarks[start:end]`` is exactly the segment. When non-empty, segments
            are contiguous and cover every frame. Empty means unlabeled (e.g. live webcam input).
        labels: str ``[S]``, each segment's class code (`gesture.data.datasets`).
        image_size: ``(width, height)`` in pixels of the video the landmarks were normalized by.

    Arrays are made read-only so a Recording can be shared without defensive copies.
    """

    video: str
    subject: str
    landmarks: np.ndarray
    present: np.ndarray
    bounds: np.ndarray
    labels: np.ndarray
    image_size: tuple[int, int]

    def __post_init__(self) -> None:
        for name in ("landmarks", "present", "bounds", "labels"):
            getattr(self, name).setflags(write=False)
        self._validate()

    @property
    def num_frames(self) -> int:
        return len(self.present)

    def _validate(self) -> None:
        def check(ok: bool, message: str) -> None:
            if not ok:
                raise ValueError(f"Invalid Recording {self.video!r}: {message}")

        lm, present, seg = self.landmarks, self.present, self.bounds
        num_frames = len(present)
        check(lm.dtype == np.float32, f"landmarks dtype {lm.dtype}, expected float32")
        check(
            lm.shape == (num_frames, NUM_LANDMARKS, LANDMARK_DIMS),
            f"landmarks shape {lm.shape}, expected ({num_frames}, {NUM_LANDMARKS}, {LANDMARK_DIMS})",
        )
        check(present.dtype == np.bool_ and present.ndim == 1, "present must be a 1-D bool array")
        nan = np.isnan(lm)
        check(
            np.array_equal(nan.any(axis=(1, 2)), ~present) and np.array_equal(nan.all(axis=(1, 2)), ~present),
            "landmarks must be NaN exactly in frames where present is False",
        )
        check(seg.dtype == np.int32 and seg.ndim == 2 and seg.shape[1] == 2, "bounds must be int32 [S, 2]")
        check(self.labels.dtype.kind == "U" and self.labels.shape == (len(seg),), "labels must be str [S]")
        check(len(self.image_size) == 2 and all(int(v) == v and v > 0 for v in self.image_size),
              f"image_size {self.image_size} must be two positive integers")
        if len(seg):
            starts, ends = seg[:, 0], seg[:, 1]
            check(starts[0] == 0, f"first segment starts at {starts[0]}, expected 0")
            check(ends[-1] == num_frames, f"last segment ends at {ends[-1]}, expected {num_frames}")
            check(bool((ends > starts).all()), "every segment must have end > start")
            check(np.array_equal(starts[1:], ends[:-1]), "segments must be contiguous")


@dataclass(frozen=True)
class VideoInfo:
    """One row of the video index.

    Attributes:
        video: Video name.
        subject: Subject id.
        split: ``"train"`` or ``"test"`` (subject-disjoint): IPN Hand's official split; datasets
            without one (Zenodo) mark every video ``"train"``; ASL Citizen's own signer split also
            has ``"val"``.
        num_frames: Number of frames in the video's Recordings.
    """

    video: str
    subject: str
    split: str
    num_frames: int


def load_recording(video: str, source: Source, data_dir: Path = IPN_DIR) -> Recording:
    """Load one video's Recording from the given landmark source."""
    path = recording_path(video, source, data_dir)
    if not path.exists():
        raise FileNotFoundError(f"No {source} recording for {video!r} at {path}; run `uv run prepare-data`.")
    with np.load(path) as f:
        if "labels" not in f:
            raise ValueError(f"{path} predates labelled segments and image sizes; delete its processed/ "
                             "directory and run `uv run prepare-data`.")
        return Recording(video, str(f["subject"]), f["landmarks"], f["present"], f["bounds"], f["labels"],
                         (int(f["image_size"][0]), int(f["image_size"][1])))


def list_videos(data_dir: Path = IPN_DIR) -> list[VideoInfo]:
    """Return the index of all prepared videos, sorted by video name."""
    path = video_index_path(data_dir)
    if not path.exists():
        raise FileNotFoundError(f"No video index at {path}; run `uv run prepare-data`.")
    with path.open(newline="") as f:
        return [
            VideoInfo(row["video"], row["subject"], row["split"], int(row["num_frames"]))
            for row in csv.DictReader(f)
        ]


def recording_path(video: str, source: Source, data_dir: Path = IPN_DIR) -> Path:
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
    return data_dir / "processed" / source / f"{video}.npz"


def video_index_path(data_dir: Path = IPN_DIR) -> Path:
    return data_dir / "processed" / "videos.csv"


def save_recording(rec: Recording, source: Source, data_dir: Path = IPN_DIR) -> None:
    """Write a Recording atomically, so an interrupted run never leaves a half-written file."""
    path = recording_path(rec.video, source, data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".npz.tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(f, subject=np.array(rec.subject), landmarks=rec.landmarks, present=rec.present,
                                bounds=rec.bounds, labels=rec.labels, image_size=np.array(rec.image_size))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def save_video_index(videos: list[VideoInfo], data_dir: Path = IPN_DIR) -> None:
    path = video_index_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video", "subject", "split", "num_frames"])
        writer.writerows((v.video, v.subject, v.split, v.num_frames) for v in videos)
