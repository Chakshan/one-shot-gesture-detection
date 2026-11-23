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
- Background windows lie entirely inside non-gesture segments (conservative start: no pointing,
  no partial gestures). Training subjects have 110 min of non-gesture footage; windows passing the
  presence bar come from 948 / 475 / 336 distinct segments at 1 / 2 / 3 s. Pointing is never
  background here, so false positives during pointing should be checked at evaluation.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np

from gesture.config import DATA_DIR, FPS
from gesture.data.features import windows
from gesture.data.recording import CLASS_CODES, Recording, Source, list_videos, load_recording
from gesture.encoder.settings import EncoderSettings
from gesture.evaluation import recent_presence, split_subjects

NON_GESTURE = CLASS_CODES.index("NOG")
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


def validation_subjects(settings: EncoderSettings = EncoderSettings(), data_dir: Path = DATA_DIR) -> list[str]:
    """Training subjects held out for validation, chosen with ``validation_seed``."""
    rng = np.random.default_rng(settings.validation_seed)
    train = split_subjects("train", data_dir)
    return sorted(rng.choice(train, settings.num_validation_subjects, replace=False).tolist())


def training_recordings(settings: EncoderSettings = EncoderSettings(), source: Source = "raw",
                        data_dir: Path = DATA_DIR) -> list[Recording]:
    """Recordings of training subjects, minus the validation subjects."""
    held_out = set(validation_subjects(settings, data_dir))
    return [load_recording(v.video, source, data_dir) for v in list_videos(data_dir)
            if v.split == "train" and v.subject not in held_out]


def validation_recordings(settings: EncoderSettings = EncoderSettings(), source: Source = "raw",
                          data_dir: Path = DATA_DIR) -> list[Recording]:
    """Recordings of the validation subjects."""
    held_out = set(validation_subjects(settings, data_dir))
    return [load_recording(v.video, source, data_dir) for v in list_videos(data_dir) if v.subject in held_out]


class EpisodeSampler:
    """Draws `Episode`s from ``recordings`` (see module docstring for the rules)."""

    def __init__(self, recordings: Sequence[Recording], settings: EncoderSettings, rng: np.random.Generator) -> None:
        self.recs = list(recordings)
        self.settings = settings
        self.rng = rng
        s = settings
        self.supports: dict[str, list[tuple[int, int, int]]] = {}
        self.queries: dict[str, list[tuple[int, int, int]]] = {}
        for code in s.train_gestures:
            c = CLASS_CODES.index(code)
            instances = [(i, int(a), int(b)) for i, r in enumerate(self.recs) for k, a, b in r.segments if k == c]
            self.supports[code] = [(i, a, b) for i, a, b in instances
                                   if self.recs[i].present[a:b].mean() >= s.min_support_presence]
            self.queries[code] = [(i, a, b) for i, a, b in instances if self._hand_at(i, b)]
            if not self.supports[code] or not self.queries[code]:
                raise ValueError(f"no usable support or query instances for {code}")
        self.background = np.array([(i, a, b) for i, r in enumerate(self.recs) for k, a, b in r.segments
                                    if k == NON_GESTURE], dtype=np.int64).reshape(-1, 3)

    def _hand_at(self, i: int, end: int) -> bool:
        s = self.settings
        return bool(recent_presence(self.recs[i], np.array([end]), s.recent_window_s)[0] >= s.min_recent_presence)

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
        if (room <= 0).all():
            raise ValueError(f"no non-gesture segment holds {seconds:.2f} s")
        weights = np.maximum(room, 0) / np.maximum(room, 0).sum()
        for _ in range(MAX_TRIES):
            i, a, b = self.background[self.rng.choice(len(self.background), p=weights)]
            end = int(self.rng.integers(a + span, b + 1))
            if self._hand_at(int(i), end):
                return int(i), end
        raise ValueError(f"no {seconds:.2f} s non-gesture window with a hand")

    def sample(self) -> Episode:
        s = self.settings
        codes = tuple(self.rng.choice(s.train_gestures, s.episode_gestures, replace=False).tolist())
        support_src, query_src = [], []
        for code in codes:
            (si, sa, sb), (qi, _, qb) = self._support_and_query(code)
            seconds = min(s.window_headroom * (sb - sa) / FPS, s.max_window_s)
            support_src.append((si, sb, seconds))
            query_src.append((qi, qb, seconds))
        background_src = []
        for _ in range(s.background_windows):
            seconds = self._pick(support_src)[2]
            background_src.append((*self._background_end(seconds), seconds))

        def featurize(sources):
            feats, masks = zip(*(windows(self.recs[i], np.array([end]), sec) for i, end, sec in sources))
            named = tuple(WindowSource(self.recs[i].video, end, sec) for i, end, sec in sources)
            return np.concatenate(feats), np.concatenate(masks), named

        support, support_mask, support_sources = featurize(support_src)
        query, query_mask, query_sources = featurize(query_src)
        background, background_mask, background_sources = featurize(background_src)
        return Episode(codes, support, support_mask, query, query_mask, background, background_mask,
                       support_sources, query_sources, background_sources)
