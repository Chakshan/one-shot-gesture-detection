from dataclasses import dataclass
from typing import Literal

from gesture.encoder.models.conv import ConvSettings
from gesture.evaluation import EvalSettings


@dataclass(frozen=True)
class EncoderSettings:
    """Learned-encoder settings (rationale in the docstrings of the modules that use them).

    Attributes:
        train_gestures: Gesture classes episodes are drawn from; never the evaluated ones.
        episode_gestures: Gestures per episode (N).
        background_windows: Background windows per episode.
        window_headroom: A gesture's window lasts this multiple of its demo's (support's) duration.
        max_window_s: Window length cap; longer demos keep their last ``max_window_s`` seconds.
        query_subject: Whose instance a query may be, relative to its support's subject.
        min_support_presence: Supports need a hand in this share of their frames (the demo rule).
        min_recent_presence: Queries and background need a hand in this share of the last
            ``recent_window_s`` before their end (the no-hand rule).
        recent_window_s: Window for ``min_recent_presence``.
        num_validation_subjects: Training subjects held out for checkpoint and threshold choice.
        validation_seed: Seed for choosing them.
        drift_directions: Synthetic drift classes: each training gesture also appears with a
            steady wrist drift in each of this many evenly spaced directions (0 = off).
        drift_hand_sizes: Range of the total drift over a window, in hand sizes (drawn per window).
        model: Architecture settings; their type selects the architecture.
    """

    train_gestures: tuple[str, ...] = ("C1F", "C2F", "2C1", "2C2", "ZIN", "ZOT", "GRB")
    episode_gestures: int = 5
    background_windows: int = 10
    window_headroom: float = 1.25
    max_window_s: float = 3.0
    query_subject: Literal["any", "same", "different"] = "any"
    min_support_presence: float = EvalSettings.min_demo_presence
    min_recent_presence: float = EvalSettings.min_recent_presence
    recent_window_s: float = EvalSettings.recent_window_s
    num_validation_subjects: int = 5
    validation_seed: int = 0
    drift_directions: int = 0
    drift_hand_sizes: tuple[float, float] = (1.0, 2.0)
    model: ConvSettings = ConvSettings()
