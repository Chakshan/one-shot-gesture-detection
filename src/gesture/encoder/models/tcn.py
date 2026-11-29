"""Causal temporal convolutional encoder (TCN): one embedding per frame, from that frame's past only.

Same contract as every encoder: ``model(features [B, T, F], mask [B, T]) -> [B, D]`` unit vectors,
here the embedding of the window's last frame with a hand, so the sampler, losses, evaluation sets
and training loop are unchanged. `TCNEncoder.embed_frames` gives the embedding of every frame at
once, which is what a live detector reads.

Pipeline: the per-frame MLP of the conv encoder, then residual blocks of *causal* dilated
convolutions (`gesture.encoder.models.blocks.TemporalBlock`: left padding only, so frame t never
reads a later frame), then a per-frame linear projection and L2 normalization. There is no
pooling: the frame's output already summarizes its history.

How far back a frame sees is fixed by the architecture, the receptive field
``1 + (kernel_size - 1) * sum(dilations)`` frames (127, about 4.2 s at 30 fps, by default). The input
windows are exactly that long (`gesture.encoder.inputs.FrameWindows`, native frames with
frame-to-frame motion), so the embedding of a window's last frame equals what the same frame gets
inside any longer stream: training on windows is training the streaming model. Anything older than
the receptive field is forgotten by construction, unlike a recurrent model's learned memory.

Inputs differ from the conv encoder's: no resampling to the demo's length, so speed differences
must be learned rather than normalized away, and span (speed) augmentation does not apply yet
(`gesture.encoder.settings.EncoderSettings` rejects it).

Frames without a hand are zeroed after the input layer and after every block, as in the conv
encoder, so they carry nothing; their outputs are not used (the last frame *with a hand* is read).
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gesture.data.features import NUM_FEATURES
from gesture.encoder.inputs import FrameWindows
from gesture.encoder.models.blocks import TemporalBlock, frame_mlp


@dataclass(frozen=True)
class TCNSettings:
    """Attributes:
    width: Channels per frame inside the network.
    embedding_dim: Output dimension.
    dilations: One causal residual block per entry; with ``kernel_size`` they set the receptive field.
    kernel_size: Frames each convolution reads.
    dropout: Dropout rate inside the blocks (training only).
    """

    width: int = 128
    embedding_dim: int = 128
    dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    kernel_size: int = 3
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if not self.dilations or min(self.dilations) < 1 or self.kernel_size < 2:
            raise ValueError("need at least one dilation >= 1 and kernel_size >= 2")

    @property
    def receptive_field(self) -> int:
        """Frames each output depends on, the current one included."""
        return 1 + (self.kernel_size - 1) * sum(self.dilations)

    def featurizer(self, position: bool = False) -> FrameWindows:
        """Native frames, exactly one receptive field long (`gesture.encoder.inputs`)."""
        return FrameWindows(self.receptive_field, position)


class TCNEncoder(nn.Module):
    def __init__(self, settings: TCNSettings = TCNSettings(), num_features: int = NUM_FEATURES) -> None:
        super().__init__()
        w = settings.width
        self.receptive_field = settings.receptive_field
        self.frame_mlp = frame_mlp(num_features, w)
        self.blocks = nn.ModuleList(
            TemporalBlock(w, settings.kernel_size, d, settings.dropout, causal=True) for d in settings.dilations
        )
        self.project = nn.Linear(w, settings.embedding_dim)

    def hidden(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``[B, T, F]``, ``[B, T]`` -> per-frame hidden states ``[B, T, width]``, each from its past only."""
        keep = mask.unsqueeze(-1).to(features.dtype)
        h = self.frame_mlp(features) * keep
        for block in self.blocks:
            h = block(h) * keep
        return h

    def embed_frames(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Unit embedding of every frame ``[B, T, D]`` (frames without a hand get the projection's bias
        direction; callers should ignore them)."""
        return F.normalize(self.project(self.hidden(features, mask)), dim=-1)

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``features`` float ``[B, T, F]``, ``mask`` bool ``[B, T]`` -> unit vectors ``[B, D]``: the
        embedding of each window's last frame with a hand (its last frame if it has none)."""
        h = self.hidden(features, mask)
        frames = mask.shape[1]
        last = frames - 1 - torch.flip(mask, dims=[1]).to(torch.int64).argmax(dim=1)  # last True; T-1 if none
        h_last = h[torch.arange(len(h), device=h.device), last]
        return F.normalize(self.project(h_last), dim=-1)
