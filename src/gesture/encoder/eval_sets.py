"""Fixed episode sets for scoring encoders, each spelled out: dataset, subjects, gestures, ways.

The sets (`standard_sets`):

- ``val/asl/20way``: ASL validation signers x the validation pool (``asl_val``); picks checkpoints
  and settings, and is logged during training.
- ``test/asl/{5,10,20}way``: ASL test signers x the test pool (``asl_test``): the report's numbers.
- ``transfer/zenodo/{5,10,20}way``: every Zenodo subject x every Zenodo gesture.
- ``transfer/ipn/{5,10}way``: every IPN subject x its 12 gestures without pointing (``ipn12``).

Test and transfer sets are only built when asked for, so routine reports never choose designs on
them. ``fit/<dataset>`` (`fit_sets`) is the run's own training task per training dataset: its
training subjects and gestures at its episode size and with its query rule, which measures how well
it fits what it trains on.

Rules:

- Subjects come from the split column of the dataset's video index (`gesture.encoder.sampler.dataset_subjects`).
- A set's episodes depend only on its definition, the run's window settings and the data, never on
  the training seed: the set's name seeds them, so every run, seed and baseline answers identical
  episodes, and baselines can be cached.
- Demo (support) and repeat (query) come from different people, except in ``fit`` sets, which copy
  the run's own rule (``query_subject``).
- Episodes carry no background windows: rejection is measured by the detection evaluation on
  continuous IPN recordings, not here.
- Episodes are never augmented, whatever the run trained with (`episode_settings`).
- No run may train on a gesture of a ``val/`` or ``test/`` set (`check_unseen`).
"""

import dataclasses
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from gesture.data.datasets import dataset_of, datasets_of
from gesture.encoder.presets import PRESETS
from gesture.encoder.sampler import Episode, EpisodeSampler, RecordingPool, dataset_subjects
from gesture.encoder.settings import NO_AUGMENTATION, EncoderSettings

EPISODES = 500


@dataclass(frozen=True)
class EvalSet:
    """Attributes:
    name: Unique name; also seeds the episodes.
    dataset: The dataset of the subjects and gestures.
    subjects: Whose recordings.
    gestures: The gesture codes episodes are drawn from.
    ways: Gestures per episode.
    query_subject: Whose instance a repeat is, relative to its demo's subject: ``"different"`` for
        every set but ``fit``, which copies the run's training rule.
    """

    name: str
    dataset: str
    subjects: tuple[str, ...]
    gestures: tuple[str, ...]
    ways: int
    query_subject: Literal["any", "same", "different"] = "different"

    def sample_episodes(self, pool: RecordingPool, settings: EncoderSettings, episodes: int = EPISODES) -> list[Episode]:
        """This set's episodes, from ``pool``, with the run's window rules (`episode_settings`)."""
        sampler = EpisodeSampler(pool.get(self.dataset, self.subjects), episode_settings(self, settings),
                                 np.random.default_rng(zlib.crc32(self.name.encode())))
        return [sampler.sample() for _ in range(episodes)]


def episode_settings(eval_set: EvalSet, settings: EncoderSettings) -> EncoderSettings:
    """The run's sampler settings for ``eval_set``: its gestures, ways and query rule, no background,
    no training augmentation (every set, ``fit`` included, scores clean windows) and no dataset
    weights (a set draws from one dataset; the weights only mix training datasets)."""
    return dataclasses.replace(settings, train_gestures=eval_set.gestures, episode_gestures=eval_set.ways,
                               query_subject=eval_set.query_subject, background_windows=0, dataset_weights=(),
                               **NO_AUGMENTATION)


def fit_sets(settings: EncoderSettings, data_dirs: Mapping[str, Path] | None = None) -> list[EvalSet]:
    """The run's training task, frozen, one set per training dataset."""
    return [EvalSet(f"fit/{name}", name, dataset_subjects(name, "train", data_dirs),
                    tuple(c for c in settings.train_gestures if dataset_of(c).name == name), settings.episode_gestures,
                    settings.query_subject)
            for name in datasets_of(settings.train_gestures)]


def standard_sets(data_dirs: Mapping[str, Path] | None = None, test: bool = False) -> list[EvalSet]:
    """``val/asl/20way``, then the test and transfer sets if ``test`` (see module docstring)."""
    def subjects(dataset, split=None):
        return dataset_subjects(dataset, split, data_dirs)

    sets = [EvalSet("val/asl/20way", "asl", subjects("asl", "val"), PRESETS["asl_val"], 20)]
    if test:
        sets += [EvalSet(f"test/asl/{n}way", "asl", subjects("asl", "test"), PRESETS["asl_test"], n) for n in (5, 10, 20)]
        sets += [EvalSet(f"transfer/zenodo/{n}way", "zenodo", subjects("zenodo"), PRESETS["zenodo"], n)
                 for n in (5, 10, 20)]
        sets += [EvalSet(f"transfer/ipn/{n}way", "ipn", subjects("ipn"), PRESETS["ipn12"], n) for n in (5, 10)]
    return sets


def logged_sets(settings: EncoderSettings, data_dirs: Mapping[str, Path] | None = None) -> list[EvalSet]:
    """The sets training logs: the run's ``fit`` sets and ``val/asl/20way``."""
    return fit_sets(settings, data_dirs) + standard_sets(data_dirs)


def check_unseen(settings: EncoderSettings, sets: Sequence[EvalSet]) -> None:
    """Raise if the run trains on a gesture of a validation or test set."""
    for s in sets:
        overlap = set(settings.train_gestures) & set(s.gestures)
        if s.name.startswith(("val/", "test/")) and overlap:
            raise ValueError(f"{s.name} scores gestures the run trains on: {sorted(overlap)[:5]} "
                             "(--asl-split clips allows shared signs, keeping clips apart)")
