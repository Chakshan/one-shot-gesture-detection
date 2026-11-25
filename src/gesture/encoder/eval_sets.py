"""Fixed episode sets for scoring encoders: which people, which gestures, whose query.

Sets are generated from a run's settings. For each dataset with trained gestures there are
``val/<dataset>/trained/{same,different}`` and for each dataset with held-out gestures
``val/<dataset>/heldout/{same,different}``, all on that dataset's validation subjects, with the
demo (support) and repeat (query) from the same or from different people. ``fit`` is a frozen
sample of the run's own training task (training subjects, its sampler and augmentation), which
measures how well it fits what it trains on. Test-subject copies (``test/ipn/...``; Zenodo has no
test split) are only built when asked for, so routine reports never choose designs on test subjects.

Rules:

- A set's episodes depend only on its definition, the run's sampler settings and the data, never on
  the training seed: the set's name seeds them. Runs with the same held-out gestures are thus scored
  on identical held-out episodes, and baselines can be cached.
- The ``val/...`` sets are all-way (every gesture of the cell in each episode), so confusions are not
  shaped by which gestures happen to meet in an episode; ``fit`` keeps the training episode size.
  Cells differ in way and gesture difficulty, so compare a cell with its own baselines.
- Background windows come from the background datasets' footage of the same people
  (`gesture.encoder.sampler.RecordingPool.background`).
- Training logs `logged_sets`: ``fit`` and every held-out cross-person set. Held-out same-person is
  near its ceiling for IPN's test gestures (5-way: raw features 0.81, DTW 0.94, untrained encoders
  0.82-0.85) and draws from only 255 distinct support-query pairs, against 1130 across people.
"""

import dataclasses
import zlib
from dataclasses import dataclass
from typing import Literal

import numpy as np

from gesture.data.datasets import DATASETS, dataset_of
from gesture.encoder.sampler import Episode, EpisodeSampler, MixedSampler, People, RecordingPool
from gesture.encoder.settings import NO_AUGMENTATION, EncoderSettings

TEST_DATASETS = ("ipn",)  # datasets with a test split


@dataclass(frozen=True)
class EvalSet:
    """Attributes:
    name: Unique name; also seeds the episodes.
    people: Whose recordings (`gesture.encoder.sampler.People`).
    dataset: The dataset of the people and gestures; None for ``fit`` (all training datasets).
    gestures: ``"trained"`` or ``"heldout"`` (the run's codes of that kind in ``dataset``).
    query_subject: Whose instance a query is, relative to its support's subject.
    all_way: Every gesture in each episode; otherwise the run's ``episode_gestures``.
    augmented: Keep the run's synthetic classes (drift, roll) and training augmentation (only ``fit``).
    episodes: Number of episodes.
    """

    name: str
    people: People
    dataset: str | None
    gestures: Literal["trained", "heldout"]
    query_subject: Literal["any", "same", "different"]
    all_way: bool = True
    augmented: bool = False
    episodes: int = 500

    @property
    def seed(self) -> int:
        return zlib.crc32(self.name.encode())


def fit_set(settings: EncoderSettings) -> EvalSet:
    """The run's training task, frozen: its people, gestures, query rule, episode size, synthetic
    classes and augmentation."""
    return EvalSet("fit", "train", None, "trained", settings.query_subject, all_way=False, augmented=True)


def _codes(settings: EncoderSettings, dataset: str, gestures: str) -> tuple[str, ...]:
    pool = settings.train_gestures if gestures == "trained" else settings.heldout_gestures
    return tuple(c for c in pool if dataset_of(c).name == dataset)


def standard_sets(settings: EncoderSettings, test: bool = False) -> list[EvalSet]:
    """``fit``, then per dataset its trained and held-out cells (and IPN's test copies if ``test``)."""
    sets = [fit_set(settings)]
    for people in ("val", "test") if test else ("val",):
        for dataset in DATASETS:
            if people == "test" and dataset not in TEST_DATASETS:
                continue
            for gestures in ("trained", "heldout"):
                if _codes(settings, dataset, gestures):
                    sets += [EvalSet(f"{people}/{dataset}/{gestures}/{q}", people, dataset, gestures, q)
                             for q in ("same", "different")]
    return sets


def logged_sets(settings: EncoderSettings) -> list[EvalSet]:
    """The sets training logs: ``fit`` and every held-out cross-person validation set."""
    return [s for s in standard_sets(settings)
            if s.name == "fit" or (s.gestures == "heldout" and s.query_subject == "different")]


def episode_settings(eval_set: EvalSet, settings: EncoderSettings) -> EncoderSettings:
    """The run's sampler settings adapted to ``eval_set`` (``fit``: the run's own)."""
    if eval_set.dataset is None:
        return dataclasses.replace(settings, query_subject=eval_set.query_subject)
    gestures = _codes(settings, eval_set.dataset, eval_set.gestures)
    held_out = tuple(c for c in settings.heldout_gestures if c not in gestures)
    synthetic = {} if eval_set.augmented else dict(drift_directions=0, roll_degrees=(), **NO_AUGMENTATION)
    return dataclasses.replace(
        settings, train_gestures=gestures, heldout_gestures=held_out, query_subject=eval_set.query_subject,
        episode_gestures=len(gestures) if eval_set.all_way else settings.episode_gestures, **synthetic)


def sample_episodes(eval_set: EvalSet, settings: EncoderSettings, pool: RecordingPool) -> list[Episode]:
    """``eval_set``'s episodes, from ``pool`` (which must hold ``settings``' recordings)."""
    sampler_settings = episode_settings(eval_set, settings)
    background = pool.background(eval_set.people)
    if eval_set.dataset is None:
        sampler = MixedSampler(pool.training(), sampler_settings, eval_set.seed, background)
    else:
        sampler = EpisodeSampler(pool.get(eval_set.dataset, eval_set.people), sampler_settings,
                                 np.random.default_rng(eval_set.seed), background)
    return [sampler.sample() for _ in range(eval_set.episodes)]
