import pytest
import torch

from gesture.encoder.models.conv import ConvEncoder, ConvSettings


def inputs(batch=4, frames=32, features=44, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, frames, features, generator=g)
    mask = torch.rand(batch, frames, generator=g) > 0.4
    return x * mask.unsqueeze(-1), mask


@pytest.fixture(params=[("mean", 3), ("segments", 3), ("segments", 8), ("flatten", 3)])
def pooling(request):
    return request.param


def model(pooling=("mean", 3)):
    torch.manual_seed(0)
    return ConvEncoder(ConvSettings(pooling=pooling[0], segments=pooling[1])).eval()


def test_shape_and_unit_length(pooling):
    x, mask = inputs()
    z = model(pooling)(x, mask)
    assert z.shape == (4, 128)
    torch.testing.assert_close(z.norm(dim=-1), torch.ones(4))


def test_frames_without_a_hand_have_no_effect(pooling):
    x, mask = inputs()
    garbage = x + 100 * torch.randn_like(x) * (~mask).unsqueeze(-1)
    m = model(pooling)
    torch.testing.assert_close(m(garbage, mask), m(x, mask))


def test_eval_mode_is_deterministic(pooling):
    x, mask = inputs()
    m = model(pooling)
    torch.testing.assert_close(m(x, mask), m(x, mask))


def test_window_without_any_hand(pooling):
    x, mask = inputs(batch=1)
    z = model(pooling)(torch.zeros_like(x), torch.zeros_like(mask))
    assert torch.isfinite(z).all()
    torch.testing.assert_close(z.norm(dim=-1), torch.ones(1))


@pytest.mark.parametrize("pooling", [("segments", 3), ("flatten", 3)])
def test_order_keeping_pooling_sees_order(pooling):
    x, mask = inputs(batch=1)
    mask[:] = True
    flipped = torch.flip(x, dims=[1])
    assert not torch.allclose(model(pooling)(x, mask), model(pooling)(flipped, mask))
