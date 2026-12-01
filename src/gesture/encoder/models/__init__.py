"""Encoder architectures and their registry.

Every architecture is a pair: a frozen settings dataclass and an ``nn.Module`` built from it. The
settings class also declares the input its encoder needs (``featurizer``), so choosing an
architecture chooses its input windows too. Every module honours one contract:
``model(features [B, T, F], mask [B, T]) -> [B, D]`` unit vectors.

To add an architecture: write its settings (with ``featurizer``) and module, and add one
`Architecture` to `ARCHITECTURES`; the ``--model`` flag of `gesture.encoder.train`, checkpoint
loading and evaluation pick it up from there.
"""

from dataclasses import dataclass
from typing import Protocol

from torch import nn

from gesture.data.features import NUM_FEATURES
from gesture.encoder.inputs import WindowFeaturizer
from gesture.encoder.models.conv import ConvEncoder, ConvSettings
from gesture.encoder.models.dual_shape import DualShapeEncoder, DualShapeSettings
from gesture.encoder.models.tcn import TCNEncoder, TCNSettings


class ModelSettings(Protocol):
    """What every architecture's settings provide besides their own fields."""

    def featurizer(self, position: bool = False) -> WindowFeaturizer: ...


@dataclass(frozen=True)
class Architecture:
    """Attributes:
    name: Short name for the command line (``--model <name>``).
    settings: The settings dataclass; its class name is stored in checkpoints as ``model_type``.
    module: The encoder built from those settings and the input width.
    """

    name: str
    settings: type
    module: type[nn.Module]


ARCHITECTURES: dict[str, Architecture] = {a.name: a for a in (
    Architecture("conv", ConvSettings, ConvEncoder),
    Architecture("dual_shape", DualShapeSettings, DualShapeEncoder),
    Architecture("tcn", TCNSettings, TCNEncoder),
)}
DEFAULT_ARCHITECTURE = "conv"
_BY_SETTINGS = {a.settings: a for a in ARCHITECTURES.values()}


def architecture_of(settings) -> Architecture:
    """The architecture whose settings type is ``type(settings)``."""
    try:
        return _BY_SETTINGS[type(settings)]
    except KeyError:
        raise ValueError(f"no architecture for settings of type {type(settings).__name__}") from None


def settings_type(model_type: str) -> type:
    """Settings class from its stored name (a checkpoint's ``model_type``, e.g. ``"TCNSettings"``)."""
    for a in ARCHITECTURES.values():
        if a.settings.__name__ == model_type:
            return a.settings
    raise ValueError(f"unknown model_type {model_type!r}; known: {[a.settings.__name__ for a in ARCHITECTURES.values()]}")


def build_model(settings, num_features: int = NUM_FEATURES) -> nn.Module:
    """The encoder for ``settings`` (any registered settings type), reading ``num_features`` columns per frame."""
    return architecture_of(settings).module(settings, num_features)
