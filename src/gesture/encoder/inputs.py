"""Window featurizers: how an encoder's input is cut from a Recording.

The sampler knows *where* a window ends and how long its gesture is (``end``, ``seconds``); a
featurizer decides *what* the model sees there. Each architecture declares the featurizer it needs
(``ModelSettings.featurizer``), so a run's sampler, evaluation sets and checkpoints always agree:

- `ResampledWindows`: the last ``seconds`` resampled to `WINDOW_FRAMES` frames, motion measured from
  the window's first hand frame (`gesture.data.features.windows`). For encoders that embed a whole
  window at once (`gesture.encoder.models.conv`).
- `FrameWindows`: the last ``frames`` native frames, motion measured frame to frame
  (`gesture.data.features.frame_windows`); ``seconds`` is ignored, since the model's own receptive
  field sets how much history it sees. For causal streaming encoders (`gesture.encoder.models.tcn`).

A new kind of input is a new subclass; nothing else in the sampler or training loop changes.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, Literal

import numpy as np

from gesture.data.features import WINDOW_FRAMES, frame_windows, num_features, windows
from gesture.data.recording import Recording

Motion = Literal["displacement", "velocity"]


class WindowFeaturizer(ABC):
    """Turns windows ending at ``ends`` of a Recording into ``features [N, num_frames, num_features]``
    and ``mask [N, num_frames]``.

    Class attributes:
        motion: What the motion columns (`gesture.data.features.MOVEMENT`) hold: ``"displacement"``
            from the window's reference frame, or frame-to-frame ``"velocity"``. Augmentation
            (`gesture.encoder.sampler.augment`) adds landmark noise accordingly.
        uses_seconds: Whether the window's length follows ``seconds``; span (speed) augmentation
            only acts through it.
    """

    motion: ClassVar[Motion]
    uses_seconds: ClassVar[bool]
    position: bool

    @property
    @abstractmethod
    def num_frames(self) -> int:
        """Frames per window."""

    @property
    def num_features(self) -> int:
        """Feature columns per frame (the model's input width)."""
        return num_features(self.position)

    @abstractmethod
    def __call__(self, rec: Recording, ends: np.ndarray, seconds: float) -> tuple[np.ndarray, np.ndarray]:
        """Windows of ``rec`` ending before each of ``ends``; ``seconds`` is the gesture-based length."""


@dataclass(frozen=True)
class ResampledWindows(WindowFeaturizer):
    """`gesture.data.features.windows`: ``seconds`` of video resampled to `WINDOW_FRAMES` frames."""

    position: bool = False
    motion: ClassVar[Motion] = "displacement"
    uses_seconds: ClassVar[bool] = True

    @property
    def num_frames(self) -> int:
        return WINDOW_FRAMES

    def __call__(self, rec: Recording, ends: np.ndarray, seconds: float) -> tuple[np.ndarray, np.ndarray]:
        return windows(rec, ends, seconds, self.position)


@dataclass(frozen=True)
class FrameWindows(WindowFeaturizer):
    """`gesture.data.features.frame_windows`: the last ``frames`` native frames, whatever ``seconds``."""

    frames: int
    position: bool = False
    motion: ClassVar[Motion] = "velocity"
    uses_seconds: ClassVar[bool] = False

    def __post_init__(self) -> None:
        if self.frames < 1:
            raise ValueError(f"frames must be positive, got {self.frames}")

    @property
    def num_frames(self) -> int:
        return self.frames

    def __call__(self, rec: Recording, ends: np.ndarray, seconds: float) -> tuple[np.ndarray, np.ndarray]:
        return frame_windows(rec, ends, self.frames, self.position)
