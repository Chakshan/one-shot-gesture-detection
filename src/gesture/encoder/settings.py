from dataclasses import dataclass
from typing import Literal

from gesture.data.datasets import DATASETS, dataset_of, datasets_of
from gesture.encoder.inputs import WindowFeaturizer
from gesture.encoder.models.conv import ConvSettings
from gesture.encoder.models.dual_shape import DualShapeSettings
from gesture.encoder.models.tcn import TCNSettings
from gesture.encoder.presets import PRESETS
from gesture.evaluation import EvalSettings


ASL_SPLITS = ("signers", "clips")
"""Names of the training-data rules of `gesture.encoder.splits`."""


@dataclass(frozen=True)
class EncoderSettings:
    """Learned-encoder settings (rationale in the docstrings of the modules that use them).

    Attributes:
        train_gestures: Gesture classes episodes are drawn from (codes of any dataset), on the
            training split of each dataset's video index.
        episode_gestures: Gestures per episode (N).
        background_windows: Background windows per episode.
        window_headroom: A gesture's window lasts this multiple of its demo's (support's) duration.
        max_window_s: Window length cap; longer demos keep their last ``max_window_s`` seconds.
        query_subject: Whose instance a query may be, relative to its support's subject.
        min_support_presence: Supports need a hand in this share of their frames (the demo rule).
        min_recent_presence: Queries and background need a hand in this share of the last
            ``recent_window_s`` before their end (the no-hand rule).
        recent_window_s: Window for ``min_recent_presence``.
        model: Architecture settings; their type selects the architecture and, through its
            ``featurizer``, the input windows (`gesture.encoder.models`).
        augment_noise: Training augmentation: per window, landmark noise of up to this many hand sizes
            (`gesture.encoder.sampler.augment`; 0 = off). This and the three below apply to training
            episodes only, never to any evaluation set, ``fit`` included
            (`gesture.encoder.eval_sets.episode_settings`).
        augment_movement_scale: Per window, scale wrist movement by a factor in this range.
        augment_span: Per gesture window, multiply its span in seconds by a factor in this range (a
            speed change).
        augment_rotation_degrees: Per window, rotate it in the image plane by up to +-this angle.
            Rotation and the other augmentations leave the position columns alone.
        dataset_weights: Share of training episodes drawn from each training dataset, as
            ``((name, weight), ...)`` normalized to sum 1; every dataset of ``train_gestures`` must be
            named. Empty (the default): proportional to each dataset's number of training gestures
            (`gesture.encoder.sampler.MixedSampler`), which gives ASL's 802 signs 98.5% of the episodes
            next to IPN's 12 gestures. Weights of datasets not in ``train_gestures`` are ignored.
        position: Append the wrist's image position to every frame (`gesture.data.features`).
        asl_trim: Cut ASL sign segments to the frames within this many hand sizes of the wrist's
            highest point (`gesture.data.asl.trim_sign`), for training and every evaluation set
            alike; None keeps them from the first to the last frame with a hand.
        asl_split: Which ASL recordings training may use (`gesture.encoder.splits`): ``"signers"``,
            the training signers only and never an evaluation sign; ``"clips"``, every clip that no
            ASL validation or test set draws from, signs shared with evaluation allowed.
    """

    train_gestures: tuple[str, ...] = PRESETS["asl_train"]
    episode_gestures: int = 5
    background_windows: int = 10
    window_headroom: float = 1.25
    max_window_s: float = 3.0
    query_subject: Literal["any", "same", "different"] = "any"
    min_support_presence: float = EvalSettings.min_demo_presence
    min_recent_presence: float = EvalSettings.min_recent_presence
    recent_window_s: float = EvalSettings.recent_window_s
    model: ConvSettings | TCNSettings | DualShapeSettings = ConvSettings()
    augment_noise: float = 0.0
    augment_movement_scale: tuple[float, float] = (1.0, 1.0)
    augment_span: tuple[float, float] = (1.0, 1.0)
    augment_rotation_degrees: float = 0.0
    dataset_weights: tuple[tuple[str, float], ...] = ()
    position: bool = False
    asl_trim: float | None = None
    asl_split: Literal["signers", "clips"] = "signers"

    def __post_init__(self) -> None:
        for code in self.train_gestures:
            dataset_of(code)  # raises for unknown codes
        if self.asl_split not in ASL_SPLITS:
            raise ValueError(f"asl_split must be one of {ASL_SPLITS}, got {self.asl_split!r}")
        if self.dataset_weights:
            # Copies with fewer gestures (one dataset's sampler, evaluation sets) keep the weights, so
            # weights of datasets not trained on are allowed and ignored.
            names = [name for name, _ in self.dataset_weights]
            unknown = set(names) - set(DATASETS)
            missing = set(datasets_of(self.train_gestures)) - set(names)
            if unknown or missing or len(set(names)) != len(names):
                raise ValueError(f"dataset_weights must name each training dataset "
                                 f"({datasets_of(self.train_gestures)}) once, and only known datasets; got {names}")
            if any(not w > 0 for _, w in self.dataset_weights):
                raise ValueError(f"dataset_weights must be positive, got {self.dataset_weights}")
        if self.augment_span != (1.0, 1.0) and not self.featurizer.uses_seconds:
            raise ValueError(f"span (speed) augmentation needs windows whose length follows the gesture; "
                             f"{type(self.featurizer).__name__} ({type(self.model).__name__}) has a fixed length")

    @property
    def featurizer(self) -> WindowFeaturizer:
        """How this run cuts its input windows: the architecture's choice (`gesture.encoder.inputs`)."""
        return self.model.featurizer(self.position)

    @property
    def num_features(self) -> int:
        """Feature columns per frame of this run's windows (the model's input width)."""
        return self.featurizer.num_features


NO_AUGMENTATION: dict[str, object] = {"augment_noise": 0.0, "augment_movement_scale": (1.0, 1.0),
                                     "augment_span": (1.0, 1.0), "augment_rotation_degrees": 0.0}
"""The augmentation fields switched off (their defaults)."""

AUGMENTATIONS: dict[str, dict[str, object]] = {
    # Zenodo landmarks plus noise of 0.013 hand sizes match IPN's tracking jitter (median second
    # difference of the shape values 0.33 vs 0.11 clean), so the range reaches IPN's level.
    "noise": {"augment_noise": 0.015},
    # IPN's throws travel 0.65-0.8x as far as Zenodo's moves in the same direction (net wrist travel
    # 0.86 vs 1.06, 0.79 vs 1.21, 0.80 vs 1.26 hand sizes).
    "scale": {"augment_movement_scale": (0.6, 1.4)},
    # Repeats already run at 0.65-1.5x their demo's duration (`gesture.encoder.sampler`); this varies
    # each window on top of that.
    "speed": {"augment_span": (0.8, 1.25)},
    # Camera and hand roll; small enough that directions 90 deg apart (left vs up) stay distinct.
    "rotation": {"augment_rotation_degrees": 20.0},
}
"""Named augmentations for `gesture.encoder.train` (``--augment noise,scale`` or ``all``)."""


def augmentation(spec: str) -> dict[str, object]:
    """Settings fields for ``spec``: ``""`` (none), ``"all"``, or names of `AUGMENTATIONS` joined by commas."""
    names = list(AUGMENTATIONS) if spec == "all" else [n for n in spec.split(",") if n]
    fields: dict[str, object] = {}
    for name in names:
        if name not in AUGMENTATIONS:
            raise ValueError(f"unknown augmentation {name!r}; known: {sorted(AUGMENTATIONS)} or 'all'")
        fields |= AUGMENTATIONS[name]
    return fields
