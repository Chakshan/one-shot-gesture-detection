"""Episode losses (Eq. 2 and 3 of the final report, `docs/report.pdf`), batched over episodes.

Each episode is its own N-way task: queries and background windows are compared only with their
own episode's prototypes. Pooling prototypes across the batch would be wrong for L_proto: a
gesture appears in most episodes, so a query would be pushed away from other instances of its own
gesture. Embeddings are unit vectors, so squared distances lie in [0, 4] (d = 2 - 2 cos).
"""

import torch
from torch.nn import functional as F


def squared_distances(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``[E, n, D]`` and ``[E, m, D]`` -> ``[E, n, m]`` squared Euclidean distances."""
    return ((a.unsqueeze(-2) - b.unsqueeze(-3)) ** 2).sum(-1)


def prototype_loss(support: torch.Tensor, query: torch.Tensor, temperature: float) -> torch.Tensor:
    """L_proto: mean cross-entropy of each query's softmax over ``-temperature * d`` to its episode's
    prototypes. ``support`` and ``query`` are ``[E, N, D]``; query ``i`` belongs to prototype ``i``.

    The temperature lets the softmax become confident despite bounded distances: without it the
    largest logit gap is 4, so even a perfect 5-way answer gets at most e^4 / (e^4 + 4) = 93%.
    """
    num_episodes, n, _ = support.shape
    logits = -temperature * squared_distances(query, support)  # [E, N queries, N prototypes]
    labels = torch.arange(n, device=support.device).repeat(num_episodes)
    return F.cross_entropy(logits.reshape(num_episodes * n, n), labels)


def background_loss(support: torch.Tensor, background: torch.Tensor, margin: float) -> torch.Tensor:
    """L_bg: mean over background windows of ``max(0, margin - d to the nearest prototype)``.

    Only the nearest prototype counts, as only the closest gesture can fire at test time; the
    hinge leaves windows alone once they are ``margin`` away (1.0: cos <= 0.5, i.e. >= 60 degrees).
    ``support`` is ``[E, N, D]``, ``background`` ``[E, B, D]``.
    """
    nearest = squared_distances(background, support).min(-1).values  # [E, B]
    return F.relu(margin - nearest).mean()
