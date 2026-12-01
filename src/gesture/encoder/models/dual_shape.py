"""Two learned views of wrist-relative hand shape, without whole-hand translation.

The shape branch reads the existing 40 shape coordinates. The dynamic branch reads a
masked-smoothed shape sequence after subtracting its temporal mean, concatenated with its
adjacent-frame differences (80 channels). Neither branch reads wrist displacement, scale
change or absolute position. Deltas are changes along resampled gesture progress, not /second
velocities. Frames without a hand do not enter smoothing, centering or adjacent differences.

Both branches use the existing residual ConvEncoder and independently normalize their output.
Concatenating sqrt(1-w) * shape and sqrt(w) * dynamic gives a unit vector whose squared Euclidean
distance is exactly the fixed weighted sum of the two branch squared distances. There is no
learned post-fusion projection or gate that can suppress one branch. This is a pilot hypothesis,
not a claim that either branch has learned a disentangled physical representation.
"""

from dataclasses import dataclass
from math import sqrt
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F

from gesture.data.features import NUM_FEATURES, SHAPE, WINDOW_FRAMES
from gesture.encoder.inputs import ResampledWindows
from gesture.encoder.models.conv import ConvEncoder, ConvSettings

SHAPE_FEATURES = SHAPE.stop - SHAPE.start


@dataclass(frozen=True)
class DualShapeSettings:
    """192 output dimensions: 128 shape + 64 dynamic by default.

    width: Shape branch channels; dynamic_width: dynamic branch channels.
    dynamic_weight: Fixed share of squared distance assigned to the dynamic branch.
    smoothing_kernel: Odd masked box-filter width on the 32 resampled frames, dynamic branch only.
    Other architecture options have the same meaning as ConvSettings, for both branches.
    """

    width: int = 128
    embedding_dim: int = 192
    dynamic_width: int = 64
    dynamic_embedding_dim: int = 64
    dilations: tuple[int, ...] = (1, 2, 4, 8)
    kernel_size: int = 3
    dropout: float = 0.1
    pooling: Literal["mean", "segments", "flatten"] = "segments"
    segments: int = 3
    smoothing_kernel: int = 3
    dynamic_weight: float = 0.5

    def __post_init__(self) -> None:
        if min(self.width, self.dynamic_width, self.dynamic_embedding_dim) < 1:
            raise ValueError("branch widths and dynamic_embedding_dim must be positive")
        if self.embedding_dim <= self.dynamic_embedding_dim:
            raise ValueError("embedding_dim must leave at least one dimension for each branch")
        if not 0.0 < self.dynamic_weight < 1.0:
            raise ValueError("dynamic_weight must lie strictly between 0 and 1")
        if not 1 <= self.smoothing_kernel <= WINDOW_FRAMES or self.smoothing_kernel % 2 != 1:
            raise ValueError("smoothing_kernel must be positive, odd, and no longer than the window")
        self.branch_settings(False)  # validate shared pooling options with the existing architecture

    def branch_settings(self, dynamic: bool) -> ConvSettings:
        return ConvSettings(width=self.dynamic_width if dynamic else self.width,
                            embedding_dim=self.dynamic_embedding_dim if dynamic else
                            self.embedding_dim - self.dynamic_embedding_dim,
                            dilations=self.dilations, kernel_size=self.kernel_size, dropout=self.dropout,
                            pooling=self.pooling, segments=self.segments)

    def featurizer(self, position: bool = False) -> ResampledWindows:
        if position:
            raise ValueError("dual_shape does not use absolute position; omit --position")
        # Keep identical sampled windows and baseline caches. The model selects SHAPE internally.
        return ResampledWindows()


def shape_dynamics(shape: torch.Tensor, mask: torch.Tensor, smoothing_kernel: int = 3) -> torch.Tensor:
    """[B,T,40] + [B,T] -> [B,T,80]: centered shape and deltas, excluding missing frames."""
    keep = mask.unsqueeze(-1).to(shape.dtype)
    shape = torch.where(mask.unsqueeze(-1), shape, 0.0)
    if smoothing_kernel > 1:
        k = smoothing_kernel
        values = F.avg_pool1d(shape.transpose(1, 2), k, stride=1, padding=k // 2)
        weights = F.avg_pool1d(keep.transpose(1, 2), k, stride=1, padding=k // 2)
        shape = (values / weights.clamp(min=1.0 / k)).transpose(1, 2) * keep
    mean = shape.sum(1, keepdim=True) / keep.sum(1, keepdim=True).clamp(min=1.0)
    centered = (shape - mean) * keep
    adjacent = mask[:, 1:] & mask[:, :-1]
    delta = (shape[:, 1:] - shape[:, :-1]) * adjacent.unsqueeze(-1)
    delta = torch.cat([torch.zeros_like(shape[:, :1]), delta], dim=1)
    return torch.cat([centered, delta], dim=-1)


class DualShapeEncoder(nn.Module):
    def __init__(self, settings: DualShapeSettings = DualShapeSettings(), num_features: int = NUM_FEATURES):
        super().__init__()
        if num_features != NUM_FEATURES:
            raise ValueError(f"dual_shape expects the reference {NUM_FEATURES}-feature windows")
        self.shape_branch = ConvEncoder(settings.branch_settings(False), SHAPE_FEATURES)
        self.dynamic_branch = ConvEncoder(settings.branch_settings(True), 2 * SHAPE_FEATURES)
        self.smoothing_kernel = settings.smoothing_kernel
        self.dynamic_weight = settings.dynamic_weight

    def encode_branches(self, features: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shape = torch.where(mask.unsqueeze(-1), features[..., SHAPE], 0.0)
        dynamic = shape_dynamics(shape, mask, self.smoothing_kernel)
        return self.shape_branch(shape, mask), self.dynamic_branch(dynamic, mask)

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        shape, dynamic = self.encode_branches(features, mask)
        return torch.cat([sqrt(1.0 - self.dynamic_weight) * shape,
                          sqrt(self.dynamic_weight) * dynamic], dim=-1)
