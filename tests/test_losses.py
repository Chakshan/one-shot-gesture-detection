import math

import pytest
import torch

from gesture.encoder.losses import background_loss, prototype_loss


def test_identical_embeddings_give_log_n():
    z = torch.ones(3, 5, 8) / math.sqrt(8)  # 3 episodes, 5 gestures, all the same unit vector
    assert prototype_loss(z, z, temperature=10.0).item() == pytest.approx(math.log(5))


def test_separated_embeddings_give_near_zero():
    support = torch.eye(5).unsqueeze(0)  # orthogonal prototypes: d = 2 between different ones
    assert prototype_loss(support, support.clone(), temperature=10.0).item() < 1e-6


def test_episodes_do_not_mix():
    g = torch.Generator().manual_seed(0)
    support, query = (torch.nn.functional.normalize(torch.randn(2, 5, 8, generator=g), dim=-1) for _ in range(2))
    both = prototype_loss(support, query, 10.0)
    each = [prototype_loss(support[i : i + 1], query[i : i + 1], 10.0) for i in range(2)]
    assert torch.isclose(both, (each[0] + each[1]) / 2)


def background_example():
    """Prototypes e1, e2; a background vector at d = 0.6 from e1 (cos 0.7) and 0.8 from e2 (cos 0.6)."""
    support = torch.eye(3)[:2].unsqueeze(0).requires_grad_(True)
    bg = torch.tensor([[[0.7, 0.6, math.sqrt(1 - 0.7**2 - 0.6**2)]]])
    return support, bg


def test_background_hinge_uses_nearest_prototype_only():
    support, bg = background_example()
    loss = background_loss(support, bg, margin=1.0)
    assert loss.item() == pytest.approx(0.4)
    loss.backward()
    assert support.grad[0, 0].abs().sum() > 0  # nearest prototype is pushed
    assert support.grad[0, 1].abs().sum() == 0  # second nearest is not


def test_background_far_enough_costs_nothing():
    support, _ = background_example()
    far = torch.tensor([[[-0.6, -0.8, 0.0]]])  # cos <= 0 with both: d >= 2
    assert background_loss(support, far, margin=1.0).item() == 0.0
