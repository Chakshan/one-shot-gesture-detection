"""Building blocks shared by the encoder architectures."""

import torch
from torch import nn
from torch.nn import functional as F


class TemporalBlock(nn.Module):
    """Residual dilated convolution over time: ``x + Dropout(GELU(LayerNorm(Conv1d(x))))`` on ``[B, T, C]``.

    ``causal=False`` pads both sides ("same" padding: frame t also reads later frames), for encoders
    that embed a finished window. ``causal=True`` pads on the left only, so frame t reads frames
    ``t - dilation * (kernel_size - 1) .. t`` and never the future, for streaming encoders.
    LayerNorm is per frame (over channels), so it is causal too.
    """

    def __init__(self, width: int, kernel_size: int, dilation: int, dropout: float, causal: bool = False) -> None:
        super().__init__()
        if kernel_size % 2 == 0 and not causal:
            raise ValueError("non-causal blocks need an odd kernel_size for symmetric padding")
        self.causal_padding = dilation * (kernel_size - 1) if causal else 0
        self.conv = nn.Conv1d(width, width, kernel_size, dilation=dilation,
                              padding=0 if causal else dilation * (kernel_size - 1) // 2)
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, T, C] -> [B, T, C]
        h = x.transpose(1, 2)
        if self.causal_padding:
            h = F.pad(h, (self.causal_padding, 0))
        h = self.conv(h).transpose(1, 2)
        return x + self.dropout(F.gelu(self.norm(h)))


def frame_mlp(num_features: int, width: int) -> nn.Sequential:
    """The per-frame input layer every encoder starts with (same weights for every frame)."""
    return nn.Sequential(nn.Linear(num_features, width), nn.GELU(), nn.Linear(width, width))
