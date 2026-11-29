"""Which ASL recordings a run may train on: the rule that keeps training and evaluation apart.

Two rules, chosen by ``EncoderSettings.asl_split`` (``--asl-split`` in `gesture.encoder.train`):

- ``"signers"`` (default, `SignerSplit`): ASL training uses only the training split's signers, and
  no run may train on a sign of a validation or test set (`gesture.encoder.eval_sets.check_unseen`).
  ASL validation and test then score unseen signs *and* unseen people: the one-shot setting.
- ``"clips"`` (`ClipSplit`): ASL training uses every clip of every signer except the clips the ASL
  validation and test sets draw from, and may train on their signs (use ``--gestures asl_all``).
  Training and evaluation share signs and signers but never a clip, which uses about 1.7x the
  training clips (27,468 of all 918 signs, against 16,151 of 802 signs on the training signers;
  519 clips are held out). ASL validation and test then measure *seen* signs on unseen clips, so
  they no longer test one-shot generalization; the clean measures are the transfer sets
  (Zenodo, IPN), which use no ASL data at all. Checkpoints are still selected on
  ``val/asl/20way``, which now favours fitting the seen signs.

Only ASL is affected: other datasets always train on their training split.

A new rule is a `TrainingSplit` subclass added to `SPLITS`.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from gesture.data.recording import Recording
from gesture.encoder.eval_sets import EvalSet, check_unseen, standard_sets
from gesture.encoder.sampler import RecordingPool, dataset_subjects
from gesture.encoder.settings import ASL_SPLITS, EncoderSettings

ASL = "asl"


class TrainingSplit(ABC):
    """Chooses a run's training recordings and checks they stay apart from its evaluation sets."""

    @abstractmethod
    def training(self, pool: RecordingPool) -> dict[str, list[Recording]]:
        """Training recordings per dataset with training gestures (what `MixedSampler` draws from)."""

    @abstractmethod
    def check(self, settings: EncoderSettings, sets: Sequence[EvalSet], pool: RecordingPool) -> None:
        """Raise if training could reach what ``sets`` score."""


class SignerSplit(TrainingSplit):
    """Train on the training signers only; never on a validation or test sign."""

    def training(self, pool: RecordingPool) -> dict[str, list[Recording]]:
        return pool.training()

    def check(self, settings: EncoderSettings, sets: Sequence[EvalSet], pool: RecordingPool) -> None:
        check_unseen(settings, sets)


class ClipSplit(TrainingSplit):
    """Train on every ASL clip except those the ASL validation and test sets draw from."""

    def training(self, pool: RecordingPool) -> dict[str, list[Recording]]:
        recordings = pool.training()
        if ASL in recordings:
            held_out = self.evaluation_videos(pool)
            everyone = pool.get(ASL, dataset_subjects(ASL, None, pool.data_dirs))
            recordings[ASL] = [r for r in everyone if r.video not in held_out]
        return recordings

    def check(self, settings: EncoderSettings, sets: Sequence[EvalSet], pool: RecordingPool) -> None:
        """Signs may be shared; clips may not: no training recording is one an ASL validation or
        test set can draw from (those in ``sets`` and the standard ones)."""
        trained = {r.video for recs in self.training(pool).values() for r in recs}
        scored = self.evaluation_videos(pool, sets)
        if trained & scored:
            raise ValueError(f"training uses {len(trained & scored)} clips that ASL evaluation sets score, "
                             f"e.g. {sorted(trained & scored)[:3]}")

    @staticmethod
    def evaluation_videos(pool: RecordingPool, sets: Sequence[EvalSet] = ()) -> set[str]:
        """Videos any ASL validation or test set can draw an instance from: its subjects' recordings
        that contain one of its gestures."""
        candidates = list(sets) + standard_sets(pool.data_dirs, test=True)
        videos = set()
        for s in candidates:
            if s.dataset != ASL or not s.name.startswith(("val/", "test/")):
                continue
            gestures = set(s.gestures)
            videos |= {r.video for r in pool.get(ASL, s.subjects) if gestures & set(r.labels)}
        return videos


SPLITS: dict[str, TrainingSplit] = {"signers": SignerSplit(), "clips": ClipSplit()}
DEFAULT_SPLIT = "signers"
if tuple(SPLITS) != ASL_SPLITS:
    raise RuntimeError("SPLITS and gesture.encoder.settings.ASL_SPLITS must name the same rules")


def split_of(settings: EncoderSettings) -> TrainingSplit:
    """The rule ``settings.asl_split`` names."""
    return SPLITS[settings.asl_split]
