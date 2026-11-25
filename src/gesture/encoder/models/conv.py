"""Dilated residual 1D-conv encoder (the milestone's design).

Every encoder architecture shares one contract: ``model(features [B, T, F], mask [B, T]) -> [B, D]``
unit vectors, so sampler, losses, training loop and detector work with any of them.

Pipeline: a per-frame MLP (same weights for every frame) maps each frame's features to ``width``
channels; residual blocks ``x + Dropout(GELU(LayerNorm(Conv1d(x))))`` with growing dilations mix
frames (kernel 3, dilations 1, 2, 4, 8: a 31-frame receptive field); a mean over frames with a
hand, a linear projection and L2 normalization give the embedding.

Pooling options keep order, which the mean discards:

- ``"segments"`` also takes the mean over each of ``segments`` equal parts of the window and
  concatenates them after the overall mean, so the embedding keeps coarse order (what happens early
  vs late). Windows are resampled to `gesture.data.features.WINDOW_FRAMES` samples spanning the
  window, so the parts are fractions of the window's duration, not fixed frame counts.
- ``"flatten"`` concatenates every frame's output (full order, but each weight tied to one position
  in the window, and ``WINDOW_FRAMES`` times the projection's inputs).

Motivation: DTW over the per-frame outputs of the mean-pooled encoders scored 0.50-0.56 on
cross-person IPN held-out against 0.43-0.52 for their embeddings, so averaging over time loses
something. Evidence (zenodo_strict, cross-person IPN held-out, mean of 3 seeds at step 10000): mean
0.522, segments=3 0.629, segments=3 with rotation augmentation 0.653 (DTW 0.635).

Frames without a hand are set to zero after the MLP and after every block, so they carry nothing
and look like the convolutions' zero padding at the window edges, and the mean ignores them.
LayerNorm (per frame, over channels) rather than BatchNorm, whose per-channel batch statistics
would include those zeroed frames and make one window's output depend on how empty the others
are. "Same" padding is not a leak: each window ends at the current frame and is embedded whole.
"""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F

from gesture.data.features import NUM_FEATURES, WINDOW_FRAMES


@dataclass(frozen=True)
class ConvSettings:
    """Attributes:
    width: Channels per frame inside the network.
    embedding_dim: Output dimension.
    dilations: One residual block per entry.
    kernel_size: Frames each convolution reads (odd).
    dropout: Dropout rate inside the blocks (training only).
    pooling: ``"mean"`` over frames with a hand; ``"segments"``: that mean plus the mean of each of
        ``segments`` parts of the window, concatenated; ``"flatten"``: every frame's output,
        concatenated (see module docstring).
    segments: Parts of the window for ``pooling="segments"``.
    """

    width: int = 128
    embedding_dim: int = 128
    dilations: tuple[int, ...] = (1, 2, 4, 8)
    kernel_size: int = 3
    dropout: float = 0.1
    pooling: Literal["mean", "segments", "flatten"] = "mean"
    segments: int = 3


class ResidualBlock(nn.Module):
    def __init__(self, width: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(width, width, kernel_size, dilation=dilation, padding=dilation * (kernel_size - 1) // 2)
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, T, C] -> [B, T, C]
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return x + self.dropout(F.gelu(self.norm(h)))


class ConvEncoder(nn.Module):
    def __init__(self, settings: ConvSettings = ConvSettings(), num_features: int = NUM_FEATURES) -> None:
        super().__init__()
        w = settings.width
        self.frame_mlp = nn.Sequential(nn.Linear(num_features, w), nn.GELU(), nn.Linear(w, w))
        self.blocks = nn.ModuleList(
            ResidualBlock(w, settings.kernel_size, d, settings.dropout) for d in settings.dilations
        )
        self.pooling, self.segments = settings.pooling, settings.segments
        pooled_width = {"mean": 1, "segments": 1 + settings.segments, "flatten": WINDOW_FRAMES}[settings.pooling]
        self.project = nn.Linear(w * pooled_width, settings.embedding_dim)

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``features`` float ``[B, T, F]``, ``mask`` bool ``[B, T]`` -> unit vectors ``[B, D]``."""
        keep = mask.unsqueeze(-1).to(features.dtype)
        h = self.frame_mlp(features) * keep
        for block in self.blocks:
            h = block(h) * keep
        if self.pooling == "flatten":
            return F.normalize(self.project(h.flatten(1)), dim=-1)
        pooled = h.sum(1) / keep.sum(1).clamp(min=1.0)
        if self.pooling == "segments":
            parts = [p.sum(1) / k.sum(1).clamp(min=1.0) for p, k in
                     zip(torch.tensor_split(h, self.segments, dim=1), torch.tensor_split(keep, self.segments, dim=1))]
            pooled = torch.cat([pooled, *parts], dim=-1)
        return F.normalize(self.project(pooled), dim=-1)
