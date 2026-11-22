"""Recording: one video as a sequence of hand landmarks plus its labeled gesture segments.

A Recording is the unit every later stage reads (feature extraction, training-window sampling,
detectors, evaluation). It deliberately stores landmarks, not model features: some planned
features (wrist displacement, log hand-size change) are measured relative to the first frame of
a window, so they cannot be precomputed per frame, and feature choices are expected to change.
Computing features at load time keeps those changes to a code edit instead of a dataset rebuild.

Only one hand is stored per frame. In the IPN HandS corrected landmarks, 99.85% of the 538,713
frames inside gesture segments show exactly one hand (0.14% show two), so a second hand slot
would almost always be empty. How the hand is chosen when MediaPipe reports two is documented
in `gesture.data.ipn_hands.pick_hand`. Supporting two-handed gestures later would mean adding a
hand axis to `landmarks` and `present`.

This module is the read side: other code gets Recordings only through `load_recording` and video
metadata only through `list_videos`. The files (one ``.npz`` per video and source, plus a CSV
index) are written by `gesture.data.ipn_hands`; both sides locate them through `recording_path`
and `video_index_path`.
"""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

import numpy as np

from gesture.config import DATA_DIR, LANDMARK_DIMS, NUM_LANDMARKS

Source = Literal["raw", "corrected"]
"""Which landmarks a Recording holds.

``raw``: MediaPipe Hands predictions, the input a live system would see.
``corrected``: manually corrected landmarks from IPN HandS, used only as an oracle to separate
tracking errors from model errors.
"""
SOURCES: tuple[Source, ...] = get_args(Source)

CLASS_CODES = ("NOG", "P1F", "P2F", "C1F", "C2F", "TUP", "TDN", "TLT", "TRT", "OP2", "2C1", "2C2", "ZIN", "ZOT", "GRB")
"""IPN HandS gesture codes; a segment's class id indexes this tuple (order of ``classes.txt``).

NOG non-gesture; P1F/P2F pointing with one/two fingers; C1F/C2F click with one/two fingers;
TUP/TDN/TLT/TRT throw up/down/left/right; OP2 open twice; 2C1/2C2 double click with one/two
fingers; ZIN/ZOT zoom in/out; GRB grab.
"""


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
        segments: int32 ``[S, 3]`` rows of ``(class_id, start, end)`` with 0-based frame indices
            and ``end`` excluded, so ``landmarks[start:end]`` is exactly the segment. Class ids
            index `CLASS_CODES`; 0 is non-gesture. When non-empty, segments are contiguous and cover every frame. An empty
            array means the recording is unlabeled (e.g. live webcam input).

    Arrays are made read-only so a Recording can be shared without defensive copies.
    """

    video: str
    subject: str
    landmarks: np.ndarray
    present: np.ndarray
    segments: np.ndarray

    def __post_init__(self) -> None:
        for name in ("landmarks", "present", "segments"):
            getattr(self, name).setflags(write=False)
        self._validate()

    @property
    def num_frames(self) -> int:
        return len(self.present)

    def _validate(self) -> None:
        def check(ok: bool, message: str) -> None:
            if not ok:
                raise ValueError(f"Invalid Recording {self.video!r}: {message}")

        lm, present, seg = self.landmarks, self.present, self.segments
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
        check(seg.dtype == np.int32 and seg.ndim == 2 and seg.shape[1] == 3, "segments must be int32 [S, 3]")
        if len(seg):
            starts, ends = seg[:, 1], seg[:, 2]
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
        split: Official IPN Hand set, ``"train"`` or ``"test"`` (subject-disjoint).
        num_frames: Number of frames in the video's Recordings.
    """

    video: str
    subject: str
    split: str
    num_frames: int


def load_recording(video: str, source: Source, data_dir: Path = DATA_DIR) -> Recording:
    """Load one video's Recording from the given landmark source."""
    path = recording_path(video, source, data_dir)
    if not path.exists():
        raise FileNotFoundError(f"No {source} recording for {video!r} at {path}; run `uv run prepare-data`.")
    with np.load(path) as f:
        return Recording(video, str(f["subject"]), f["landmarks"], f["present"], f["segments"])


def list_videos(data_dir: Path = DATA_DIR) -> list[VideoInfo]:
    """Return the index of all prepared videos, sorted by video name."""
    path = video_index_path(data_dir)
    if not path.exists():
        raise FileNotFoundError(f"No video index at {path}; run `uv run prepare-data`.")
    with path.open(newline="") as f:
        return [
            VideoInfo(row["video"], row["subject"], row["split"], int(row["num_frames"]))
            for row in csv.DictReader(f)
        ]


def recording_path(video: str, source: Source, data_dir: Path = DATA_DIR) -> Path:
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
    return data_dir / "processed" / source / f"{video}.npz"


def video_index_path(data_dir: Path = DATA_DIR) -> Path:
    return data_dir / "processed" / "videos.csv"
