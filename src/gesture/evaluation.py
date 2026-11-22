"""Detection evaluation shared by every detector (DTW baseline, learned encoder).

Protocol (following the milestone so results are comparable):

- The registered gestures are the held-out classes `HELD_OUT_GESTURES`.
- For each subject, each of their four videos in turn supplies the demonstrations (each video
  contains exactly one instance of each gesture, except a few videos that lack one), and
  detection runs on the other three videos. Results are pooled over subjects and rotations.
- A gesture missing from the demo video is not registered in that rotation. Its instances in the
  streams are then neither hits nor misses; like any other unregistered gesture (pointing,
  clicks, ...), they only offer chances for false positives.

A detector only produces a distance matrix (`Detector.score`); turning distances into detections
(`trigger`) and scoring them (`match`, `evaluate`) is shared code. Scoring the streams is the
expensive step, so `run_detector` runs it once and `evaluate` can then be called for many
thresholds, e.g. to tune them on training subjects.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from gesture.config import DATA_DIR, FPS
from gesture.data.recording import CLASS_CODES, Recording, Source, list_videos, load_recording

HELD_OUT_GESTURES = ("TUP", "TDN", "TLT", "TRT", "OP2")
SCORE_STRIDE = 2  # score every 2nd frame (15 Hz), as in the milestone
PERSISTENCE_S = 0.2  # a gesture must stay matched this long before it fires
GRACE_S = 0.5  # a detection may come this long after the gesture's end and still count

Demo = tuple[Recording, int, int]
"""One demonstration: a Recording and the ``[start, end)`` frames of the demonstrated gesture."""


class Detector(Protocol):
    """What every detector implements. Window lengths and scales are internal to each detector."""

    def register(self, demos: Mapping[str, Demo]) -> None:
        """Prepare the gestures to detect, one demonstration each (gesture code -> Demo)."""
        ...

    def score(self, rec: Recording, ends: np.ndarray) -> np.ndarray:
        """Distances ``[len(ends), K]`` from the video before each frame in ``ends`` to each gesture.

        Row ``i`` may only use frames ``< ends[i]`` (as a live system would); columns follow the
        order of the last `register` call. Lower means more similar.
        """
        ...


@dataclass(frozen=True)
class Detection:
    """Gesture column ``gesture`` fired at ``frame`` (the newest frame seen when it fired)."""

    gesture: int
    frame: int


@dataclass(frozen=True)
class ScoredStream:
    """One stream video scored in one rotation, ready for `evaluate`.

    Attributes:
        video: The stream video.
        demo_video: The video the demonstrations came from.
        gestures: Registered gesture codes, in the column order of ``distances``.
        ends: ``[T']`` scored end frames.
        distances: ``[T', K]`` detector output.
        instances: int ``[M, 3]`` rows ``(column, start, end)``: the stream's instances of the
            registered gestures.
        num_frames: Length of the stream, for false positives per minute.
    """

    video: str
    demo_video: str
    gestures: tuple[str, ...]
    ends: np.ndarray
    distances: np.ndarray
    instances: np.ndarray
    num_frames: int


@dataclass(frozen=True)
class Result:
    """Pooled detection counts. ``timing_s`` holds, for each true positive, the detection time
    minus the gesture's last frame, in seconds (negative = fired before the annotated end)."""

    true_positives: int
    false_positives: int
    misses: int
    minutes: float
    timing_s: np.ndarray

    @property
    def precision(self) -> float:
        return self.true_positives / max(self.true_positives + self.false_positives, 1)

    @property
    def recall(self) -> float:
        return self.true_positives / max(self.true_positives + self.misses, 1)

    @property
    def f1(self) -> float:
        return 2 * self.true_positives / max(2 * self.true_positives + self.false_positives + self.misses, 1)

    @property
    def false_positives_per_minute(self) -> float:
        return self.false_positives / self.minutes


def trigger(ends: np.ndarray, distances: np.ndarray, tau: np.ndarray, persistence: int) -> list[Detection]:
    """Turn a distance matrix into detections.

    At each step, gesture ``k`` matches if it is the closest gesture and its distance is below
    ``tau[k]``. It fires once ``persistence`` consecutive steps have matched and re-arms only
    after a step where it does not match, so a long match fires once. This is equivalent to
    firing at the step where the current run of matches reaches exactly ``persistence``.

    Args:
        ends: ``[T']`` scored end frames.
        distances: ``[T', K]``.
        tau: ``[K]`` per-gesture thresholds.
        persistence: Required consecutive matching steps.

    Returns:
        Detections in time order; a detection at step ``i`` happens at frame ``ends[i] - 1``.
    """
    if distances.size == 0:
        return []
    num_steps, num_gestures = distances.shape
    closest = distances.argmin(axis=1)
    matching = (closest[:, None] == np.arange(num_gestures)) & (distances < tau[None, :])
    steps = np.arange(num_steps)[:, None]
    last_miss = np.maximum.accumulate(np.where(matching, -1, steps), axis=0)
    run = steps - last_miss  # consecutive matching steps ending here (0 if not matching)
    step_idx, gesture_idx = np.nonzero(run == persistence)
    return [Detection(int(k), int(ends[i]) - 1) for i, k in sorted(zip(step_idx, gesture_idx))]


def match(detections: Sequence[Detection], instances: np.ndarray, grace: int) -> tuple[int, int, int, list[int]]:
    """Score detections against labeled instances.

    In time order, each detection claims the earliest unclaimed instance of its gesture with
    ``start <= frame < end + grace``; a detection that claims nothing is a false positive and an
    instance never claimed is a miss.

    Args:
        detections: In time order.
        instances: int ``[M, 3]`` rows ``(gesture column, start, end)``, ``end`` excluded.
        grace: Grace period in frames.

    Returns:
        ``(true_positives, false_positives, misses, timing)`` where ``timing`` lists, for each
        true positive, the detection frame minus the instance's last frame (``end - 1``).
    """
    claimed = np.zeros(len(instances), bool)
    false_positives, timing = 0, []
    for det in detections:
        candidates = np.flatnonzero(
            ~claimed
            & (instances[:, 0] == det.gesture)
            & (instances[:, 1] <= det.frame)
            & (det.frame < instances[:, 2] + grace)
        )
        if len(candidates) == 0:
            false_positives += 1
            continue
        best = candidates[np.argmin(instances[candidates, 1])]
        claimed[best] = True
        timing.append(det.frame - (int(instances[best, 2]) - 1))
    return int(claimed.sum()), false_positives, int((~claimed).sum()), timing


def split_subjects(split: str, data_dir: Path = DATA_DIR) -> list[str]:
    """Subjects of the official ``"train"`` or ``"test"`` split, sorted."""
    return sorted({v.subject for v in list_videos(data_dir) if v.split == split})


def run_detector(
    detector: Detector,
    subjects: Sequence[str],
    gestures: Sequence[str] = HELD_OUT_GESTURES,
    source: Source = "raw",
    data_dir: Path = DATA_DIR,
) -> list[ScoredStream]:
    """Run every rotation for ``subjects`` and keep the distance matrices (see module docstring)."""
    videos_by_subject: dict[str, list[str]] = {}
    for v in list_videos(data_dir):
        videos_by_subject.setdefault(v.subject, []).append(v.video)
    class_ids = {code: CLASS_CODES.index(code) for code in gestures}
    streams = []
    for subject in subjects:
        recs = {video: load_recording(video, source, data_dir) for video in sorted(videos_by_subject[subject])}
        for demo_video, demo_rec in recs.items():
            demos = {}
            for code in gestures:
                rows = demo_rec.segments[demo_rec.segments[:, 0] == class_ids[code]]
                if len(rows):  # one video has two TUP instances; the first is used
                    demos[code] = (demo_rec, int(rows[0, 1]), int(rows[0, 2]))
            detector.register(demos)
            registered = tuple(demos)
            column_of = {class_ids[code]: k for k, code in enumerate(registered)}
            for video, rec in recs.items():
                if video == demo_video:
                    continue
                ends = np.arange(SCORE_STRIDE, rec.num_frames + 1, SCORE_STRIDE)
                distances = np.asarray(detector.score(rec, ends))
                if distances.shape != (len(ends), len(registered)) or np.isnan(distances).any():
                    raise ValueError(f"{video}: detector returned {distances.shape} (or NaN), "
                                     f"expected ({len(ends)}, {len(registered)})")
                instances = np.array(
                    [(column_of[c], s, e) for c, s, e in rec.segments if c in column_of], dtype=np.int64
                ).reshape(-1, 3)
                streams.append(ScoredStream(video, demo_video, registered, ends, distances, instances, rec.num_frames))
    return streams


def evaluate(streams: Sequence[ScoredStream], tau: float | Mapping[str, float]) -> Result:
    """Trigger and match every stream at threshold ``tau`` (one value, or one per gesture code)."""
    persistence = round(PERSISTENCE_S * FPS / SCORE_STRIDE)
    grace = round(GRACE_S * FPS)
    tp = fp = fn = 0
    timing: list[int] = []
    frames = 0
    for s in streams:
        taus = np.array([tau[g] if isinstance(tau, Mapping) else tau for g in s.gestures], dtype=np.float64)
        t, f, m, tm = match(trigger(s.ends, s.distances, taus, persistence), s.instances, grace)
        tp, fp, fn = tp + t, fp + f, fn + m
        timing += tm
        frames += s.num_frames
    return Result(tp, fp, fn, frames / FPS / 60, np.array(timing, dtype=np.float64) / FPS)
