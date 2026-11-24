"""Fixed episode sets for scoring encoders: which people, which gestures, whose query.

The standard sets answer "what does the encoder generalize to?" (all on the validation subjects):

    ================  ================================  ==================================
    gestures          demo and repeat, same person      demo and repeat, different people
    ================  ================================  ==================================
    trained           ``val/trained/same``              ``val/trained/different``
    held-out          ``val/heldout/same``              ``val/heldout/different``
    ================  ================================  ==================================

plus ``fit``, a frozen sample of the run's own training task (training subjects, its sampler
settings and augmentation), which measures how well it fits what it trains on. Test-subject
copies (``test/...``) exist but are only built when asked for, so routine reports never choose
designs on test subjects.

Rules:

- A set's episodes depend only on its definition, the run's sampler settings and the data, never on
  the training seed: the set's name seeds them. Every run is thus scored on identical episodes and
  baselines can be cached.
- The ``val/...`` sets are all-way (every gesture of the row in each episode), so confusions are not
  shaped by which gestures happen to meet in an episode; ``fit`` keeps the training episode size.
  Rows differ in way (7 vs 5) and gesture difficulty, so compare a cell with its own baselines.
- ``VALIDATION`` (held-out, different people) is the set logged during training: held-out
  same-person is near its ceiling for every method (5-way: raw features 0.81, DTW 0.94, untrained
  encoders 0.82-0.85) and draws from only 255 distinct support-query pairs, against 1131 across
  people.
"""

import dataclasses
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from gesture.config import DATA_DIR
from gesture.data.recording import Recording, Source, list_videos, load_recording
from gesture.encoder.sampler import Episode, EpisodeSampler, training_recordings, validation_recordings
from gesture.encoder.settings import EncoderSettings
from gesture.evaluation import EvalSettings

People = Literal["train", "val", "test"]
HELDOUT_GESTURES = EvalSettings().gestures


@dataclass(frozen=True)
class EvalSet:
    """Attributes:
    name: Unique name; also seeds the episodes.
    people: ``"train"`` (training subjects minus validation), ``"val"`` or ``"test"``.
    gestures: ``"trained"`` (the run's ``train_gestures``) or ``"heldout"`` (the evaluated ones).
    query_subject: Whose instance a query is, relative to its support's subject.
    all_way: Every gesture in each episode; otherwise the run's ``episode_gestures``.
    augmented: Keep the run's synthetic drift classes (only ``fit``).
    episodes: Number of episodes.
    """

    name: str
    people: People
    gestures: Literal["trained", "heldout"]
    query_subject: Literal["any", "same", "different"]
    all_way: bool = True
    augmented: bool = False
    episodes: int = 500

    @property
    def seed(self) -> int:
        return zlib.crc32(self.name.encode())


VALIDATION = EvalSet("val/heldout/different", "val", "heldout", "different")


def fit_set(settings: EncoderSettings) -> EvalSet:
    """The run's training task, frozen: its people, gestures, query rule, episode size and drift."""
    return EvalSet("fit", "train", "trained", settings.query_subject, all_way=False, augmented=True)


def standard_sets(settings: EncoderSettings, test: bool = False) -> list[EvalSet]:
    """``fit`` plus the four validation cells (and their test copies if ``test``)."""
    people: list[People] = ["val", "test"] if test else ["val"]
    return [fit_set(settings)] + [EvalSet(f"{p}/{g}/{q}", p, g, q) for p in people
                                  for g in ("trained", "heldout") for q in ("same", "different")]


def episode_settings(eval_set: EvalSet, settings: EncoderSettings) -> EncoderSettings:
    """The run's sampler settings adapted to ``eval_set``."""
    gestures = settings.train_gestures if eval_set.gestures == "trained" else HELDOUT_GESTURES
    return dataclasses.replace(
        settings, train_gestures=gestures, query_subject=eval_set.query_subject,
        episode_gestures=len(gestures) if eval_set.all_way else settings.episode_gestures,
        drift_directions=settings.drift_directions if eval_set.augmented else 0)


def people_recordings(people: People, settings: EncoderSettings, source: Source = "raw",
                      data_dir: Path = DATA_DIR) -> list[Recording]:
    if people == "train":
        return training_recordings(settings, source, data_dir)
    if people == "val":
        return validation_recordings(settings, source, data_dir)
    return [load_recording(v.video, source, data_dir) for v in list_videos(data_dir) if v.split == "test"]


def sample_episodes(eval_set: EvalSet, settings: EncoderSettings, recordings: Sequence[Recording]) -> list[Episode]:
    """``eval_set``'s episodes; ``recordings`` must be its people's (`people_recordings`)."""
    sampler = EpisodeSampler(recordings, episode_settings(eval_set, settings), np.random.default_rng(eval_set.seed))
    return [sampler.sample() for _ in range(eval_set.episodes)]
