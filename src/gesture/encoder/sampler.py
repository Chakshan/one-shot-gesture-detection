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
- Optional synthetic drift classes (``drift_directions``, off by default; `add_drift`): each
  training gesture also appears with a steady wrist drift in one of several directions, each a
  separate class. Motivation: the training gestures barely move the wrist and never differ by
  direction (median wrist travel within the window 0.74-1.03 hand sizes), while three held-out
  throws travel 1.43-1.58 and differ mainly by direction; trained on them alone (10k steps, L_proto
  only), held-out 5-way validation accuracy stayed at the untrained level (0.805 vs 0.818) while
  accuracy on the training gestures for new people rose 0.64 -> 0.91, and zeroing the movement
  features changed it by under 2 points. With 4 drift directions: 0.823 at the end, 0.862 at best
  (step 3000; proto_only's best was 0.818), DTW on the same episodes 0.939. At most a modest gain,
  and within initialization noise: five untrained inits score 0.818-0.846 on the same episodes. The
  drift is linear over the whole window, unlike a real throw's brief flick.
- Optional synthetic roll classes (``roll_degrees``, off by default; `add_roll`): each training
  gesture also appears with its hand turning in the image plane over the window, each angle a
  separate class. Motivation: the IPN throws turn the hand (median in-plane roll over a segment:
  TDN 134 deg, TLT 72 deg; the palm flips side in 69% / 85% of their segments) while no trained
  gesture of either dataset does (7-41 deg; flips 0-8%, except three Zenodo classes at 43-57%).
- Optional training augmentation (``augment_*``, off by default; `augment`; named ranges with their
  evidence in `gesture.encoder.settings.AUGMENTATIONS`): every encoder variant fit its training
  task by step 500 (``fit`` 0.99-1.00, including 9- and 19-way episodes and cross-person queries),
  suggesting it memorizes about 50 instances per Zenodo class. Window span changes apply to
  gesture windows only, since a longer background window could leave its non-gesture segment.
  Evaluation sets never use either (`gesture.encoder.eval_sets.episode_settings`).
"""

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np

from gesture.config import FPS
from gesture.data.datasets import BACKGROUND_CODES, DATASETS, dataset_dir, dataset_of, datasets_of
from gesture.data.features import MOVEMENT, SHAPE, windows
from gesture.data.recording import Recording, Source, list_videos, load_recording
from gesture.encoder.settings import EncoderSettings
from gesture.evaluation import recent_presence, split_subjects

MAX_TRIES = 1000


class WindowSource(NamedTuple):
    video: str
    end: int  # exclusive end frame
    seconds: float


@dataclass(frozen=True)
class Episode:
    """One episode. Query ``i`` and support ``i`` are both gesture ``gestures[i]``.

    Features are float32 ``[n, WINDOW_FRAMES, NUM_FEATURES]``, masks bool ``[n, WINDOW_FRAMES]``;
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


People = Literal["train", "val", "test"]
"""``"train"``: a dataset's training-split subjects minus its validation subjects; ``"val"``: those
validation subjects; ``"test"``: its test split (IPN's official one; Zenodo has none)."""


def validation_subjects(settings: EncoderSettings, dataset: str,
                        data_dirs: Mapping[str, Path] | None = None) -> list[str]:
    """``dataset``'s training-split subjects held out for validation, chosen with ``validation_seed``."""
    counts = dict(settings.validation_subjects)
    if dataset not in counts:
        raise ValueError(f"no validation subject count for dataset {dataset!r} in {settings.validation_subjects}")
    rng = np.random.default_rng(settings.validation_seed)
    train = split_subjects("train", dataset_dir(dataset, data_dirs))
    return sorted(rng.choice(train, counts[dataset], replace=False).tolist())


def people_recordings(settings: EncoderSettings, dataset: str, people: People, source: Source = "raw",
                      data_dirs: Mapping[str, Path] | None = None) -> list[Recording]:
    """Recordings of one group of ``dataset``'s people (see `People`), in video-name order."""
    folder = dataset_dir(dataset, data_dirs)
    held_out = set(validation_subjects(settings, dataset, data_dirs)) if people != "test" else set()
    keep = {"train": lambda v: v.split == "train" and v.subject not in held_out,
            "val": lambda v: v.subject in held_out,
            "test": lambda v: v.split == "test"}[people]
    return [load_recording(v.video, source, folder) for v in list_videos(folder) if keep(v)]


class RecordingPool:
    """Loads each (dataset, people) group of recordings once, for training and evaluation."""

    def __init__(self, settings: EncoderSettings, source: Source = "raw",
                 data_dirs: Mapping[str, Path] | None = None) -> None:
        self.settings, self.source, self.data_dirs = settings, source, data_dirs
        self._cache: dict[tuple[str, People], list[Recording]] = {}

    def get(self, dataset: str, people: People) -> list[Recording]:
        if (dataset, people) not in self._cache:
            self._cache[dataset, people] = people_recordings(self.settings, dataset, people, self.source,
                                                             self.data_dirs)
        return self._cache[dataset, people]

    def training(self) -> dict[str, list[Recording]]:
        """Training people's recordings of every dataset with training gestures."""
        return {name: self.get(name, "train") for name in datasets_of(self.settings.train_gestures)}

    def background(self, people: People) -> list[Recording]:
        """Recordings of ``people`` from the datasets that have background footage (IPN)."""
        return [r for d in DATASETS.values() if d.background for r in self.get(d.name, people)]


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
        for code in s.train_gestures:
            instances = [(i, int(a), int(b)) for i, r in enumerate(self.recs)
                         for label, (a, b) in zip(r.labels, r.bounds) if label == code]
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
        # A class is (code, None), (code, ("drift", k)) or (code, ("roll", degrees)).
        classes = [(code, None) for code in s.train_gestures] + [
            (code, ("drift", k)) for code in s.train_gestures for k in range(s.drift_directions)] + [
            (code, ("roll", d)) for code in s.train_gestures for d in s.roll_degrees]
        picked = [classes[i] for i in self.rng.choice(len(classes), s.episode_gestures, replace=False)]
        names = tuple(code if v is None else f"{code}+drift{360 * v[1] // s.drift_directions}" if v[0] == "drift"
                      else f"{code}+roll{v[1]:+g}" for code, v in picked)
        support_src, query_src = [], []
        for code, _ in picked:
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

        def featurize(recs, sources):
            feats, masks = zip(*(windows(recs[i], np.array([end]), sec) for i, end, sec in sources))
            named = tuple(WindowSource(recs[i].video, end, sec) for i, end, sec in sources)
            return np.concatenate(feats), np.concatenate(masks), named

        support, support_mask, support_sources = featurize(self.recs, support_src)
        query, query_mask, query_sources = featurize(self.recs, query_src)
        background, background_mask, background_sources = featurize(self.bg_recs, background_src)
        if s.drift_directions:
            angles = np.array([2 * np.pi * v[1] / s.drift_directions if v and v[0] == "drift" else np.nan
                               for _, v in picked])
            for feats, mask in ((support, support_mask), (query, query_mask)):  # independent distances
                distances = self.rng.uniform(*s.drift_hand_sizes, len(picked))
                add_drift(feats, mask, angles, distances)
        if s.roll_degrees:
            degrees = np.array([v[1] if v and v[0] == "roll" else np.nan for _, v in picked])
            for feats, mask in ((support, support_mask), (query, query_mask)):
                add_roll(feats, mask, degrees)
        for feats, mask in ((support, support_mask), (query, query_mask), (background, background_mask)):
            augment(feats, mask, s, self.rng)
        return Episode(names, support, support_mask, query, query_mask, background, background_mask,
                       support_sources, query_sources, background_sources)


class MixedSampler:
    """Draws each episode from one dataset, so dataset cues (camera, resolution, landmark noise) are
    the same for every option within an episode and the loss never rewards them.

    Each dataset with training gestures gets an `EpisodeSampler` over its own gestures; an episode's
    dataset is picked with probability proportional to its number of training gestures, so every
    gesture is drawn about equally often. The pick uses its own random stream: with one dataset the
    episodes are exactly those of a plain `EpisodeSampler` seeded with ``seed``.
    """

    def __init__(self, recordings: Mapping[str, Sequence[Recording]], settings: EncoderSettings, seed: int,
                 background_recordings: Sequence[Recording] | None = None) -> None:
        rng = np.random.default_rng(seed)
        self.samplers: dict[str, EpisodeSampler] = {}
        for name in datasets_of(settings.train_gestures):
            codes = tuple(c for c in settings.train_gestures if dataset_of(c).name == name)
            if len(codes) * (1 + settings.drift_directions + len(settings.roll_degrees)) < settings.episode_gestures:
                raise ValueError(f"{name} has {len(codes)} training gestures, fewer than an episode's "
                                 f"{settings.episode_gestures}")
            self.samplers[name] = EpisodeSampler(recordings[name], dataclasses.replace(settings, train_gestures=codes),
                                                 rng, background_recordings)
        sizes = np.array([len(s.settings.train_gestures) for s in self.samplers.values()], float)
        self.weights = sizes / sizes.sum()
        self.choice_rng = np.random.default_rng([seed, 1])

    def sample(self) -> Episode:
        names = list(self.samplers)
        name = names[0] if len(names) == 1 else names[self.choice_rng.choice(len(names), p=self.weights)]
        return self.samplers[name].sample()


def add_drift(features: np.ndarray, mask: np.ndarray, angles: np.ndarray, distances: np.ndarray) -> None:
    """Add a steady wrist drift to windows in place: ``distances[i]`` hand sizes over the window in
    direction ``angles[i]`` (radians in image coordinates; NaN = no drift).

    Only the movement columns of frames with a hand change, and movement stays relative to the
    window's first hand frame (where it remains 0). Shape and size are unaffected by moving the
    whole hand.
    """
    for i, (angle, distance) in enumerate(zip(angles, distances)):
        if np.isnan(angle) or not mask[i].any():
            continue
        ramp = np.linspace(0.0, distance, features.shape[1])
        ramp = ramp - ramp[np.argmax(mask[i])]
        step = np.outer(ramp, [np.cos(angle), np.sin(angle)]).astype(features.dtype)
        features[i, mask[i], MOVEMENT] += step[mask[i]]


def _rotate(xy: np.ndarray, radians: np.ndarray) -> np.ndarray:
    """Rotate ``(x, y)`` pairs ``[..., 2]`` by ``radians``, which broadcasts against ``xy[..., 0]``
    (e.g. ``[T, 1]`` for one angle per frame of ``[T, k, 2]``), in image coordinates."""
    c, s = np.cos(radians), np.sin(radians)
    x, y = xy[..., 0], xy[..., 1]
    return np.stack([c * x - s * y, s * x + c * y], -1).astype(xy.dtype)


def add_roll(features: np.ndarray, mask: np.ndarray, degrees: np.ndarray) -> None:
    """Turn the hand in the image plane over the window, in place: its shape rotates about the wrist
    by ``degrees[i] * r`` at window frame ``t``, ``r`` rising linearly over the window from 0 at the
    first hand frame (NaN = no roll). Movement and size are unchanged: the hand turns where it is,
    as IPN's TDN does (median +76 deg with little wrist travel).
    """
    for i, deg in enumerate(degrees):
        if np.isnan(deg) or not mask[i].any():
            continue
        ramp = np.linspace(0.0, 1.0, features.shape[1])
        ramp = ramp - ramp[np.argmax(mask[i])]
        shape = features[i, :, SHAPE].reshape(features.shape[1], -1, 2)
        rotated = _rotate(shape, np.deg2rad(deg) * ramp[:, None])
        features[i, mask[i], SHAPE] = rotated.reshape(features.shape[1], -1)[mask[i]]


def augment(features: np.ndarray, mask: np.ndarray, settings: EncoderSettings, rng: np.random.Generator) -> None:
    """Apply the enabled training augmentations of ``settings`` to windows in place, each window
    drawn independently, in this order: in-plane rotation (shape and movement turn together, as
    for a rolled camera), movement scale, landmark noise. Only frames with a hand change; disabled
    augmentations draw no random numbers, so with all of them off episodes are unchanged.

    Noise acts as on the landmarks before features: every landmark (wrist included) gets Gaussian
    noise of ``sigma`` hand sizes, ``sigma`` drawn per window from ``[0, augment_noise]``, so a shape
    value gets its landmark's noise minus the wrist's, and movement the wrist's minus its value at the
    reference frame. Noise in the hand size itself is ignored.
    """
    s = settings
    n, frames = features.shape[:2]
    for i in range(n):
        m = mask[i]
        if not m.any():
            continue
        shape = features[i, :, SHAPE].reshape(frames, -1, 2)
        move = features[i, :, MOVEMENT]
        if s.augment_rotation_degrees:
            angle = np.deg2rad(rng.uniform(-s.augment_rotation_degrees, s.augment_rotation_degrees))
            shape, move = _rotate(shape, np.array(angle)), _rotate(move[:, None], np.array(angle))[:, 0]
        if s.augment_movement_scale != (1.0, 1.0):
            move = move * rng.uniform(*s.augment_movement_scale)
        if s.augment_noise:
            sigma = rng.uniform(0.0, s.augment_noise)
            wrist = rng.normal(0.0, sigma, (frames, 2))
            shape = shape + rng.normal(0.0, sigma, shape.shape) - wrist[:, None, :]
            move = move + wrist - wrist[np.argmax(m)]
        features[i, m, SHAPE] = shape.reshape(frames, -1)[m].astype(features.dtype)
        features[i, m, MOVEMENT] = move[m].astype(features.dtype)
