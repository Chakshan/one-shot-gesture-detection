from torch import nn

from gesture.encoder.models.conv import ConvEncoder, ConvSettings

ARCHITECTURES = {ConvSettings: ConvEncoder}


def build_model(settings) -> nn.Module:
    """The encoder whose settings type is ``type(settings)``."""
    return ARCHITECTURES[type(settings)](settings)
