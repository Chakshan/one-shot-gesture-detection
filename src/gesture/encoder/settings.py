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
        model: Architecture settings; their type selects the architecture.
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
    model: ConvSettings = ConvSettings()

    def __post_init__(self) -> None:
        for code in self.train_gestures:
            dataset_of(code)  # raises for unknown codes
