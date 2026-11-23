import torch

from gesture.encoder.models.conv import ConvEncoder


def inputs(batch=4, frames=32, features=44, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, frames, features, generator=g)
    mask = torch.rand(batch, frames, generator=g) > 0.4
    return x * mask.unsqueeze(-1), mask


def model():
    torch.manual_seed(0)
    return ConvEncoder().eval()


def test_shape_and_unit_length():
    x, mask = inputs()
    z = model()(x, mask)
    assert z.shape == (4, 128)
    torch.testing.assert_close(z.norm(dim=-1), torch.ones(4))


def test_frames_without_a_hand_have_no_effect():
    x, mask = inputs()
    garbage = x + 100 * torch.randn_like(x) * (~mask).unsqueeze(-1)
    m = model()
    torch.testing.assert_close(m(garbage, mask), m(x, mask))


def test_eval_mode_is_deterministic():
    x, mask = inputs()
    m = model()
    torch.testing.assert_close(m(x, mask), m(x, mask))


def test_window_without_any_hand():
    x, mask = inputs(batch=1)
    z = model()(torch.zeros_like(x), torch.zeros_like(mask))
    assert torch.isfinite(z).all()
    torch.testing.assert_close(z.norm(dim=-1), torch.ones(1))
