"""Training episodes for the encoder: small rehearsals of the one-shot detection task.

An episode picks ``episode_gestures`` of the training gestures. For each it draws a support (the
stand-in for the user's demo) and a query (another instance of that gesture, the stand-in for a
stream window that should match), plus ``background_windows`` windows that should match nothing.
Every window is a `gesture.data.features.windows` output.

Design choices (evidence from the labels of all 50 subjects; "repeat / demo" compares each demo
of the evaluation protocol with the same person's repeats of that gesture in their other videos):

- Window length comes from the support: ``window_headroom`` x its duration, capped at
  ``max_window_s``, ending at the instance's end. The query and background use the support's
  length too, because at test time the demo sets the length of every stream window it is compared
  with; training thus also shows queries that are cut off (slower than the support) or have extra
  lead-in (faster). Repeats run at 0.65-1.5x the demo's duration (10-90%; median 1.00, similar for
  every gesture). Over the held-out gestures, headroom 1.0 / 1.25 / 1.5 cuts off 48% / 22% / 9%
  of repeats (median loss 19% / 15% / 12% of the gesture) while lead-in fills a median 0% / 20% /
  33% of the window. Fixed 1 / 2 / 3 s windows were dropped: `windows` resamples any length.
- The 3 s cap matches DTW's ``max_template_s`` and guards against very long user demos; it affects
  24 of 1315 training-subject instances of the training gestures (6 last longer than 3 s).
- Presence bars mirror evaluation: supports pass the demo rule, queries and background the no-hand
  rule at their end, so training sees the same tracking quality as the steps that may fire.
- Queries may come from any subject (``query_subject``): test time is always same-person, while
  other people's instances add pairs that force invariance to personal style.
- Background windows lie entirely inside non-gesture segments of the datasets that have them
  (`BACKGROUND_CODES`: IPN's; Zenodo's idle frames are not background), also in episodes of other
  datasets (conservative start: no pointing, no partial gestures). IPN's training subjects have
  110 min of non-gesture footage; windows passing the
  presence bar come from 948 / 475 / 336 distinct segments at 1 / 2 / 3 s. Pointing is never
  background here, so false positives during pointing should be checked at evaluation.
- Optional training augmentation (``augment_*``, off by default; `augment`; named ranges with their
  evidence in `gesture.encoder.settings.AUGMENTATIONS`): encoders fit their training task almost
  perfectly (``fit/asl`` 0.99 at 30k steps, from about 10 clips per training sign) while validation
  loss stops improving after a few thousand steps, which suggests memorized clips. Window span
  changes apply to gesture windows only, since a longer background window could leave its
  non-gesture segment. Evaluation sets never augment (`gesture.encoder.eval_sets.episode_settings`).
"""

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np

from gesture.config import FPS
from gesture.data.datasets import BACKGROUND_CODES, DATASETS, dataset_dir, dataset_of, datasets_of
from gesture.data.asl import trim_sign
from gesture.data.features import MOVEMENT, SHAPE
from gesture.data.recording import Recording, Source, list_videos, load_recording
from gesture.encoder.settings import EncoderSettings
from gesture.evaluation import recent_presence

MAX_TRIES = 1000


class WindowSource(NamedTuple):
    video: str
    end: int  # exclusive end frame
    seconds: float


@dataclass(frozen=True)
class Episode:
    """One episode. Query ``i`` and support ``i`` are both gesture ``gestures[i]``.

    Features are float32 ``[n, frames, settings.num_features]``, masks bool ``[n, frames]``, with
    ``frames`` set by the run's featurizer (`gesture.encoder.inputs`);
    the ``*_sources`` say where each window came from.
    """

    gestures: tuple[str, ...]
    support: np.ndarray
    support_mask: np.ndarray
    query: np.ndarray
    query_mask: np.ndarray
    background: np.ndarray
    background_mask: np.ndarray
    support_sources: tuple[WindowSource, ...]
    query_sources: tuple[WindowSource, ...]
    background_sources: tuple[WindowSource, ...]


def dataset_subjects(dataset: str, split: str | None = None,
                     data_dirs: Mapping[str, Path] | None = None) -> tuple[str, ...]:
    """Sorted subjects of ``dataset``'s videos whose index split is ``split`` (None: every split).
    The split column of each dataset's video index is the only record of who is trained on and who
    is held out (`gesture.data.recording.VideoInfo`)."""
    videos = list_videos(dataset_dir(dataset, data_dirs))
    return tuple(sorted({v.subject for v in videos if split is None or v.split == split}))


class RecordingPool:
    """Loads each (dataset, subjects) group of recordings once, for training and evaluation."""

    def __init__(self, settings: EncoderSettings, source: Source = "raw",
                 data_dirs: Mapping[str, Path] | None = None) -> None:
        self.settings, self.source, self.data_dirs = settings, source, data_dirs
        self._cache: dict[tuple[str, tuple[str, ...]], list[Recording]] = {}

    def get(self, dataset: str, subjects: Sequence[str]) -> list[Recording]:
        """Recordings of ``subjects`` in ``dataset``, in video-name order; ASL signs trimmed when the
        settings ask for it (``asl_trim``, `gesture.data.asl.trim_sign`)."""
        key = (dataset, tuple(sorted(subjects)))
        if key not in self._cache:
            folder, keep = dataset_dir(dataset, self.data_dirs), set(subjects)
            recs = [load_recording(v.video, self.source, folder) for v in list_videos(folder) if v.subject in keep]
            if dataset == "asl" and self.settings.asl_trim is not None:
                recs = [trim_sign(r, self.settings.asl_trim) for r in recs]
            self._cache[key] = recs
        return self._cache[key]

    def split(self, dataset: str, split: str) -> list[Recording]:
        return self.get(dataset, dataset_subjects(dataset, split, self.data_dirs))

    def training(self) -> dict[str, list[Recording]]:
        """Training-split recordings of every dataset with training gestures."""
        return {name: self.split(name, "train") for name in datasets_of(self.settings.train_gestures)}

    def background(self) -> list[Recording]:
        """Training-split recordings of the datasets that have background footage (IPN)."""
        return [r for d in DATASETS.values() if d.background for r in self.split(d.name, "train")]


class EpisodeSampler:
    """Draws `Episode`s from ``recordings`` (see module docstring for the rules); background windows
    from ``background_recordings`` (default: ``recordings``)."""

    def __init__(self, recordings: Sequence[Recording], settings: EncoderSettings, rng: np.random.Generator,
                 background_recordings: Sequence[Recording] | None = None) -> None:
        self.recs = list(recordings)
        self.bg_recs = self.recs if background_recordings is None else list(background_recordings)
        self.settings = settings
        self.rng = rng
        s = settings
        self.supports: dict[str, list[tuple[int, int, int]]] = {}
        self.queries: dict[str, list[tuple[int, int, int]]] = {}
        by_code: dict[str, list[tuple[int, int, int]]] = {code: [] for code in s.train_gestures}
        for i, r in enumerate(self.recs):  # one pass over the recordings, in order, for every gesture
            for label, (a, b) in zip(r.labels, r.bounds):
                if label in by_code:
                    by_code[label].append((i, int(a), int(b)))
        for code in s.train_gestures:
            instances = by_code[code]
            self.supports[code] = [(i, a, b) for i, a, b in instances
                                   if self.recs[i].present[a:b].mean() >= s.min_support_presence]
            self.queries[code] = [(i, a, b) for i, a, b in instances if self._hand_at(self.recs[i], b)]
            if not self.supports[code] or not self.queries[code]:
                raise ValueError(f"no usable support or query instances for {code}")
        self.background = np.array([(i, a, b) for i, r in enumerate(self.bg_recs)
                                    for label, (a, b) in zip(r.labels, r.bounds) if label in BACKGROUND_CODES],
                                   dtype=np.int64).reshape(-1, 3)

    def _hand_at(self, rec: Recording, end: int) -> bool:
        s = self.settings
        return bool(recent_presence(rec, np.array([end]), s.recent_window_s)[0] >= s.min_recent_presence)

    def _pick(self, items):
        return items[self.rng.integers(len(items))]

    def _support_and_query(self, code: str) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        mode = self.settings.query_subject
        for _ in range(MAX_TRIES):
            support = self._pick(self.supports[code])
            subject = self.recs[support[0]].subject
            candidates = [q for q in self.queries[code] if q != support and (
                mode == "any" or (self.recs[q[0]].subject == subject) == (mode == "same"))]
            if candidates:
                return support, self._pick(candidates)
        raise ValueError(f"no query for {code} with query_subject={mode!r}")

    def _background_end(self, seconds: float) -> tuple[int, int]:
        span = round(seconds * FPS)
        room = self.background[:, 2] - self.background[:, 1] - span + 1  # possible ends per segment
        if not len(room) or (room <= 0).all():
            raise ValueError(f"no non-gesture segment holds {seconds:.2f} s")
        weights = np.maximum(room, 0) / np.maximum(room, 0).sum()
        for _ in range(MAX_TRIES):
            i, a, b = self.background[self.rng.choice(len(self.background), p=weights)]
            end = int(self.rng.integers(a + span, b + 1))
            if self._hand_at(self.bg_recs[int(i)], end):
                return int(i), end
        raise ValueError(f"no {seconds:.2f} s non-gesture window with a hand")

    def sample(self) -> Episode:
        s = self.settings
        names = tuple(s.train_gestures[i] for i in self.rng.choice(len(s.train_gestures), s.episode_gestures,
                                                                      replace=False))
        support_src, query_src = [], []
        for code in names:
            (si, sa, sb), (qi, _, qb) = self._support_and_query(code)
            seconds = min(s.window_headroom * (sb - sa) / FPS, s.max_window_s)
            support_src.append((si, sb, seconds))
            query_src.append((qi, qb, seconds))
        background_src = []
        for _ in range(s.background_windows):
            seconds = self._pick(support_src)[2]
            background_src.append((*self._background_end(seconds), seconds))
        if s.augment_span != (1.0, 1.0):  # gesture windows only: a longer background window could leave its segment
            for sources in (support_src, query_src):
                factors = self.rng.uniform(*s.augment_span, len(sources))
                sources[:] = [(i, end, min(sec * f, s.max_window_s)) for (i, end, sec), f in zip(sources, factors)]

        featurizer = s.featurizer

        def featurize(recs, sources):
            if not sources:  # background_windows=0 (evaluation sets)
                return (np.zeros((0, featurizer.num_frames, featurizer.num_features), np.float32),
                        np.zeros((0, featurizer.num_frames), bool), ())
            feats, masks = zip(*(featurizer(recs[i], np.array([end]), sec) for i, end, sec in sources))
            named = tuple(WindowSource(recs[i].video, end, sec) for i, end, sec in sources)
            return np.concatenate(feats), np.concatenate(masks), named

        support, support_mask, support_sources = featurize(self.recs, support_src)
        query, query_mask, query_sources = featurize(self.recs, query_src)
        background, background_mask, background_sources = featurize(self.bg_recs, background_src)
        for feats, mask in ((support, support_mask), (query, query_mask), (background, background_mask)):
            augment(feats, mask, s, self.rng)
        return Episode(names, support, support_mask, query, query_mask, background, background_mask,
                       support_sources, query_sources, background_sources)


class MixedSampler:
    """Draws each episode from one dataset, so dataset cues (camera, resolution, landmark noise) are
    the same for every option within an episode and the loss never rewards them.

    Each dataset with training gestures gets an `EpisodeSampler` over its own gestures; an episode's
    dataset is picked with probability ``settings.dataset_weights`` (normalized), or by default
    proportional to its number of training gestures, so every gesture is drawn about equally often.
    The pick uses its own random stream: with one dataset the episodes are exactly those of a plain
    `EpisodeSampler` seeded with ``seed``.
    """

    def __init__(self, recordings: Mapping[str, Sequence[Recording]], settings: EncoderSettings, seed: int,
                 background_recordings: Sequence[Recording] | None = None) -> None:
        rng = np.random.default_rng(seed)
        self.samplers: dict[str, EpisodeSampler] = {}
        for name in datasets_of(settings.train_gestures):
            codes = tuple(c for c in settings.train_gestures if dataset_of(c).name == name)
            if len(codes) < settings.episode_gestures:
                raise ValueError(f"{name} has {len(codes)} training gestures, fewer than an episode's "
                                 f"{settings.episode_gestures}")
            self.samplers[name] = EpisodeSampler(recordings[name], dataclasses.replace(settings, train_gestures=codes),
                                                 rng, background_recordings)
        if settings.dataset_weights:
            given = dict(settings.dataset_weights)
            sizes = np.array([given[name] for name in self.samplers], float)
        else:
            sizes = np.array([len(s.settings.train_gestures) for s in self.samplers.values()], float)
        self.weights = sizes / sizes.sum()
        self.choice_rng = np.random.default_rng([seed, 1])

    def sample(self) -> Episode:
        names = list(self.samplers)
        name = names[0] if len(names) == 1 else names[self.choice_rng.choice(len(names), p=self.weights)]
        return self.samplers[name].sample()


def _rotate(xy: np.ndarray, radians: np.ndarray) -> np.ndarray:
    """Rotate ``(x, y)`` pairs ``[..., 2]`` by ``radians``, which broadcasts against ``xy[..., 0]``,
    in image coordinates."""
    c, s = np.cos(radians), np.sin(radians)
    x, y = xy[..., 0], xy[..., 1]
    return np.stack([c * x - s * y, s * x + c * y], -1).astype(xy.dtype)


def augment(features: np.ndarray, mask: np.ndarray, settings: EncoderSettings, rng: np.random.Generator) -> None:
    """Apply the enabled training augmentations of ``settings`` to windows in place, each window
    drawn independently, in this order: in-plane rotation (shape and movement turn together, as
    for a rolled camera), movement scale, landmark noise. Only frames with a hand change; disabled
    augmentations draw no random numbers, so with all of them off episodes are unchanged.

    Noise acts as on the landmarks before features: every landmark (wrist included) gets Gaussian
    noise of ``sigma`` hand sizes, ``sigma`` drawn per window from ``[0, augment_noise]``, so a shape
    value gets its landmark's noise minus the wrist's, and movement the wrist's minus its value at the
    reference frame. Noise in the hand size itself is ignored. With frame-to-frame motion (the
    featurizer's ``motion == "velocity"``) movement instead gets the wrist noise's frame-to-frame
    change, in hand sizes per second.

    All windows are handled in one batch of array operations (no per-window loop): every window
    draws its own values, including windows without a hand, which are then left unchanged.
    """
    s = settings
    if not (s.augment_rotation_degrees or s.augment_movement_scale != (1.0, 1.0) or s.augment_noise):
        return
    n, frames = features.shape[:2]
    if n == 0:
        return
    shape = features[:, :, SHAPE].reshape(n, frames, -1, 2)  # [n, T, 20, 2]
    move = features[:, :, MOVEMENT]  # [n, T, 2]
    if s.augment_rotation_degrees:
        angles = np.deg2rad(rng.uniform(-s.augment_rotation_degrees, s.augment_rotation_degrees, n))
        shape, move = _rotate(shape, angles[:, None, None]), _rotate(move, angles[:, None])
    if s.augment_movement_scale != (1.0, 1.0):
        move = move * rng.uniform(*s.augment_movement_scale, n)[:, None, None]
    if s.augment_noise:
        sigma = rng.uniform(0.0, s.augment_noise, n)
        wrist = rng.normal(0.0, 1.0, (n, frames, 2)) * sigma[:, None, None]
        shape = shape + rng.normal(0.0, 1.0, shape.shape) * sigma[:, None, None, None] - wrist[:, :, None, :]
        if s.featurizer.motion == "velocity":
            move = move + np.diff(wrist, axis=1, prepend=wrist[:, :1]) * FPS
        else:
            reference = wrist[np.arange(n), np.argmax(mask, axis=1)]  # [n, 2] at each window's first hand frame
            move = move + wrist - reference[:, None, :]
    hand = mask[..., None]
    features[:, :, SHAPE] = np.where(hand, shape.reshape(n, frames, -1), features[:, :, SHAPE])
    features[:, :, MOVEMENT] = np.where(hand, move, features[:, :, MOVEMENT])
