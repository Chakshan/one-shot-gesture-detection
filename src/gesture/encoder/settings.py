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
    model: ConvSettings = ConvSettings()

    def __post_init__(self) -> None:
        for code in self.train_gestures + self.heldout_gestures:
            dataset_of(code)  # raises for unknown codes
        overlap = set(self.train_gestures) & set(self.heldout_gestures)
        if overlap:
            raise ValueError(f"gestures both trained on and held out: {sorted(overlap)}")
