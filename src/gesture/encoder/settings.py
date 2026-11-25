from dataclasses import dataclass
from typing import Literal

from gesture.data.datasets import dataset_of
from gesture.encoder.models.conv import ConvSettings
from gesture.encoder.presets import PRESETS
from gesture.evaluation import EvalSettings


@dataclass(frozen=True)
class EncoderSettings:
    """Learned-encoder settings (rationale in the docstrings of the modules that use them).

    Attributes:
        train_gestures: Gesture classes episodes are drawn from (codes of any dataset).
        heldout_gestures: Gesture classes never trained on, scored by the held-out evaluation sets
            (`gesture.encoder.eval_sets`); must not overlap ``train_gestures``.
        episode_gestures: Gestures per episode (N).
        background_windows: Background windows per episode.
        window_headroom: A gesture's window lasts this multiple of its demo's (support's) duration.
        max_window_s: Window length cap; longer demos keep their last ``max_window_s`` seconds.
        query_subject: Whose instance a query may be, relative to its support's subject.
        min_support_presence: Supports need a hand in this share of their frames (the demo rule).
        min_recent_presence: Queries and background need a hand in this share of the last
            ``recent_window_s`` before their end (the no-hand rule).
        recent_window_s: Window for ``min_recent_presence``.
        validation_subjects: Per dataset, how many of its training-split subjects are held out for
            validation (none of their recordings are trained on).
        validation_seed: Seed for choosing them.
        drift_directions: Synthetic drift classes: each training gesture also appears with a
            steady wrist drift in each of this many evenly spaced directions (0 = off).
        drift_hand_sizes: Range of the total drift over a window, in hand sizes (drawn per window).
        roll_degrees: Synthetic roll classes: each training gesture also appears with its hand shape
            rotating in the image plane from 0 to each of these angles over the window, each a
            separate class (empty = off; `gesture.encoder.sampler.add_roll`).
        augment_noise: Training augmentation: per window, landmark noise of up to this many hand sizes
            (`gesture.encoder.sampler.augment`; 0 = off). This and the three below apply to training
            episodes and ``fit`` only, never to the evaluation sets.
        augment_movement_scale: Per window, scale wrist movement by a factor in this range.
        augment_span: Per window, multiply its span in seconds by a factor in this range (a speed change).
        augment_rotation_degrees: Per window, rotate it in the image plane by up to +-this angle.
        model: Architecture settings; their type selects the architecture.
    """

    train_gestures: tuple[str, ...] = PRESETS["ipn7"]
    heldout_gestures: tuple[str, ...] = PRESETS["heldout"]
    episode_gestures: int = 5
    background_windows: int = 10
    window_headroom: float = 1.25
    max_window_s: float = 3.0
    query_subject: Literal["any", "same", "different"] = "any"
    min_support_presence: float = EvalSettings.min_demo_presence
    min_recent_presence: float = EvalSettings.min_recent_presence
    recent_window_s: float = EvalSettings.recent_window_s
    validation_subjects: tuple[tuple[str, int], ...] = (("ipn", 5), ("zenodo", 4))
    validation_seed: int = 0
    drift_directions: int = 0
    drift_hand_sizes: tuple[float, float] = (1.0, 2.0)
    roll_degrees: tuple[float, ...] = ()
    augment_noise: float = 0.0
    augment_movement_scale: tuple[float, float] = (1.0, 1.0)
    augment_span: tuple[float, float] = (1.0, 1.0)
    augment_rotation_degrees: float = 0.0
    model: ConvSettings = ConvSettings()

    def __post_init__(self) -> None:
        for code in self.train_gestures + self.heldout_gestures:
            dataset_of(code)  # raises for unknown codes
        overlap = set(self.train_gestures) & set(self.heldout_gestures)
        if overlap:
            raise ValueError(f"gestures both trained on and held out: {sorted(overlap)}")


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
