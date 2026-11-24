"""Detection evaluation shared by every detector (DTW baseline, learned encoder).

Protocol (following the milestone so results are comparable):

- The registered gestures are the classes held out from encoder training (`EvalSettings.gestures`).
- For each subject, each of their four videos in turn supplies the demonstrations (each video
  contains exactly one instance of each gesture, except a few videos that lack one), and
  detection runs on the other three videos. Results are pooled over subjects and rotations.
  Optionally (``run_detector(demo_subjects=...)``) the demos come from another person's video
  instead, while the scored streams stay the same.
- A gesture missing from the demo video is not registered in that rotation. Its instances in the
  streams are then neither hits nor misses; like any other unregistered gesture (pointing,
  clicks, ...), they only offer chances for false positives.

Two rules about missing hands, shared by all detectors (raw MediaPipe misses the hand in some
frames, unevenly across people: per subject, the hand is found in 60-100% of gesture frames,
median 91%; the corrected landmarks show it was visible):

- Demo quality: a demo in which the hand was found in fewer than ``min_demo_presence`` of its
  frames is rejected, as a live system would ask the user to record it again. That gesture is
  still counted: its instances become misses, a conservative stand-in for the re-recording.
- No hand, no detection: a step can only match if the hand was found in at least
  ``min_recent_presence`` of the last ``recent_window_s`` seconds.

Evidence (DTW, single 1.0x window, threshold tuned on training subjects, test subjects): without
either rule F1 was 0.51, and 424 of 553 false positives were throw-right firing while the hand
was mostly untracked. Frames without a hand have all-zero features, so a half-empty demo matched
any half-empty stretch: four half-empty TRT demos from one poorly tracked subject caused 355 of
388 false positives during pointing. Rejecting demos below 70% gave F1 0.63, skipping windows
below 50% hand gave F1 0.60, both gave 0.64 (TRT false positives 424 -> 9). The thresholds were
set before the experiment, not tuned.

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

@dataclass(frozen=True)
class EvalSettings:
    """How an evaluation is run and scored (see the module docstring for the protocol and evidence).

    Attributes:
        gestures: The registered gestures: the classes held out from encoder training.
        score_stride: Score every this many frames (2 = 15 Hz, as in the milestone).
        persistence_s: A gesture must stay matched this long before it fires.
        grace_s: A detection may come this long after the gesture's end and still count.
        min_demo_presence: Demos with a hand in fewer of their frames are rejected.
        min_recent_presence: A step can only match if this share of the last ``recent_window_s``
            had a hand.
        recent_window_s: Window for ``min_recent_presence``.
    """

    gestures: tuple[str, ...] = ("TUP", "TDN", "TLT", "TRT", "OP2")
    score_stride: int = 2
    persistence_s: float = 0.2
    grace_s: float = 0.5
    min_demo_presence: float = 0.7
    min_recent_presence: float = 0.5
    recent_window_s: float = 1.0

    @property
    def persistence_steps(self) -> int:
        return round(self.persistence_s * FPS / self.score_stride)

    @property
    def grace_frames(self) -> int:
        return round(self.grace_s * FPS)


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
        gestures: Gesture codes with a demo in this rotation, in the column order of ``distances``
            (including demos rejected for poor tracking, whose columns are all inf).
        ends: ``[T']`` scored end frames.
        distances: ``[T', K]`` detector output.
        instances: int ``[M, 3]`` rows ``(column, start, end)``: the stream's instances of the
            gestures in ``gestures``.
        recent_presence: ``[T']`` share of frames with a hand in the ``recent_window_s`` before
            each end.
        num_frames: Length of the stream, for false positives per minute.
        settings: The settings the stream was scored with; `evaluate` applies the same ones.
    """

    video: str
    demo_video: str
    gestures: tuple[str, ...]
    ends: np.ndarray
    distances: np.ndarray
    instances: np.ndarray
    recent_presence: np.ndarray
    num_frames: int
    settings: EvalSettings = EvalSettings()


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

    Re-arming only once the gesture's own distance rises above ``tau`` (so a step lost to a
    closer gesture does not re-arm) was tested on DTW and left out: only 15 of 278 test false
    positives were duplicates, and it removed 6 of them (F1 0.637 -> 0.640, same true positives).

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
    settings: EvalSettings = EvalSettings(),
    source: Source = "raw",
    data_dir: Path = DATA_DIR,
    demo_subjects: Mapping[str, str] | None = None,
) -> list[ScoredStream]:
    """Run every rotation for ``subjects`` and keep the distance matrices (see module docstring).

    ``demo_subjects`` maps a stream subject to the subject whose videos supply the demos (default:
    the same subject). Rotation ``r`` takes demos from that subject's ``r``-th video (sorted) and
    scores the stream subject's videos other than their ``r``-th, so a cross-person run scores
    exactly the same streams as the same-person one.
    """
    videos_by_subject: dict[str, list[str]] = {}
    for v in list_videos(data_dir):
        videos_by_subject.setdefault(v.subject, []).append(v.video)
    class_ids = {code: CLASS_CODES.index(code) for code in settings.gestures}
    streams = []
    for subject in subjects:
        own = [load_recording(video, source, data_dir) for video in sorted(videos_by_subject[subject])]
        demo_subject = (demo_subjects or {}).get(subject, subject)
        demo_recs = own if demo_subject == subject else [
            load_recording(video, source, data_dir) for video in sorted(videos_by_subject[demo_subject])]
        if len(demo_recs) != len(own):
            raise ValueError(f"{demo_subject} has {len(demo_recs)} videos, {subject} has {len(own)}")
        for r, demo_rec in enumerate(demo_recs):
            demo_video = demo_rec.video
            demos = {}
            for code in settings.gestures:
                rows = demo_rec.segments[demo_rec.segments[:, 0] == class_ids[code]]
                if len(rows):  # one video has two TUP instances; the first is used
                    demos[code] = (demo_rec, int(rows[0, 1]), int(rows[0, 2]))
            accepted = {
                code: demo for code, demo in demos.items()
                if demo[0].present[demo[1] : demo[2]].mean() >= settings.min_demo_presence
            }
            detector.register(accepted)
            with_demo = tuple(demos)
            column_of = {class_ids[code]: k for k, code in enumerate(with_demo)}
            accepted_columns = [k for k, code in enumerate(with_demo) if code in accepted]
            for i, rec in enumerate(own):
                if i == r:
                    continue
                video = rec.video
                ends = np.arange(settings.score_stride, rec.num_frames + 1, settings.score_stride)
                scores = np.asarray(detector.score(rec, ends))
                if scores.shape != (len(ends), len(accepted)) or np.isnan(scores).any():
                    raise ValueError(f"{video}: detector returned {scores.shape} (or NaN), "
                                     f"expected ({len(ends)}, {len(accepted)})")
                distances = np.full((len(ends), len(with_demo)), np.inf)
                distances[:, accepted_columns] = scores
                instances = np.array(
                    [(column_of[c], s, e) for c, s, e in rec.segments if c in column_of], dtype=np.int64
                ).reshape(-1, 3)
                streams.append(ScoredStream(video, demo_video, with_demo, ends, distances, instances,
                                            recent_presence(rec, ends, settings.recent_window_s),
                                            rec.num_frames, settings))
    return streams


def recent_presence(rec: Recording, ends: np.ndarray, window_s: float) -> np.ndarray:
    """Share of frames with a hand in the ``window_s`` before each end (frames before the video count as no hand)."""
    span = round(window_s * FPS)
    cumulative = np.concatenate([[0], np.cumsum(rec.present)])
    return (cumulative[ends] - cumulative[np.maximum(ends - span, 0)]) / span


def evaluate(
    streams: Sequence[ScoredStream], tau: float | Mapping[str, float], gesture: str | None = None
) -> Result:
    """Trigger and match every stream at threshold ``tau`` (one value, or one per gesture code).

    With ``gesture``, count only that gesture's detections and instances. Detections still come
    from triggering all registered gestures together, and matching only pairs a detection with an
    instance of the same gesture, so per-gesture results add up exactly to the overall ones.

    Uses the settings the streams were scored with; mixing streams scored with different settings
    is an error.
    """
    if len({s.settings for s in streams}) > 1:
        raise ValueError("streams were scored with different EvalSettings")
    tp = fp = fn = 0
    timing: list[int] = []
    frames = 0
    for s in streams:
        taus = np.array([tau[g] if isinstance(tau, Mapping) else tau for g in s.gestures], dtype=np.float64)
        hand_seen = s.recent_presence >= s.settings.min_recent_presence
        distances = np.where(hand_seen[:, None], s.distances, np.inf)  # no hand, no detection
        detections = trigger(s.ends, distances, taus, s.settings.persistence_steps)
        instances = s.instances
        if gesture is not None:
            if gesture not in s.gestures:
                continue
            k = s.gestures.index(gesture)
            detections = [d for d in detections if d.gesture == k]
            instances = instances[instances[:, 0] == k]
        t, f, m, tm = match(detections, instances, s.settings.grace_frames)
        tp, fp, fn = tp + t, fp + f, fn + m
        timing += tm
        frames += s.num_frames
    return Result(tp, fp, fn, frames / FPS / 60, np.array(timing, dtype=np.float64) / FPS)
