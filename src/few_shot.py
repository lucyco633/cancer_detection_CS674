import math
from typing import Callable

import torch
import torch.nn.functional as F


def compute_prototypes(
    support_embeddings: torch.Tensor,
    support_labels: torch.Tensor,
    num_ways: int,
) -> torch.Tensor:
    """
    Computes the mean prototype vector for each episode class.

    Args:
        support_embeddings: Tensor of shape `(N * K, embed_dim)`.
        support_labels: 1D tensor of shape `(N * K,)` with episode class indices in `0 .. num_ways - 1`.
        num_ways: Number of classes (`N`) in the episode.

    Returns:
        Prototypes tensor of shape `(num_ways, embed_dim)`.
    """
    if support_embeddings.ndim != 2:
        raise ValueError(
            f"Expected 2D support_embeddings (N*K, D), got shape {tuple(support_embeddings.shape)}"
        )

    prototypes = torch.zeros(
        (num_ways, support_embeddings.size(1)),
        dtype=support_embeddings.dtype,
        device=support_embeddings.device,
    )

    for class_idx in range(num_ways):
        class_mask = support_labels == class_idx
        if not torch.any(class_mask):
            raise ValueError(f"Support set is missing samples for episode class {class_idx}.")
        prototypes[class_idx] = support_embeddings[class_mask].mean(dim=0)

    return prototypes


def prototypical_logits(
    query_embeddings: torch.Tensor,
    prototypes: torch.Tensor,
    metric: str = "cosine",
    normalize: bool = True,
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    Computes classification logits/scores between query embeddings and class prototypes.

    Higher values indicate closer alignment with a prototype so `argmax(dim=-1)`
    predicts the nearest class for both cosine and negative squared Euclidean metrics.

    Args:
        query_embeddings: Tensor of shape `(N * Q, embed_dim)`.
        prototypes: Tensor of shape `(num_ways, embed_dim)`.
        metric: `'cosine'` for cosine similarity or `'euclidean'` for negative squared L2 distance.
        normalize: Whether to L2-normalize query embeddings and prototypes along the feature dim.
        temperature: Optional scaling factor applied to logits (default `1.0`).

    Returns:
        Scores tensor of shape `(N * Q, num_ways)`.
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")

    q_feats = F.normalize(query_embeddings, p=2, dim=-1) if normalize else query_embeddings
    p_feats = F.normalize(prototypes, p=2, dim=-1) if normalize else prototypes

    if metric == "cosine":
        scores = q_feats @ p_feats.T
    elif metric == "euclidean":
        # Negative squared Euclidean distance so larger values mean closer prototypes
        scores = -torch.cdist(q_feats, p_feats, p=2).pow(2)
    else:
        raise ValueError(
            f"Unsupported distance metric '{metric}'. Choose 'cosine' or 'euclidean'."
        )

    return scores / temperature


def evaluate_episode(
    support_embeddings: torch.Tensor,
    support_labels: torch.Tensor,
    query_embeddings: torch.Tensor,
    query_labels: torch.Tensor,
    num_ways: int | None = None,
    metric: str = "cosine",
    normalize: bool = True,
    temperature: float = 1.0,
) -> tuple[float, torch.Tensor]:
    """
    Runs prototypical classification on a single episode.

    Returns:
        Tuple of `(accuracy, logits)` where `accuracy` is a float in `[0.0, 1.0]`
        and `logits` has shape `(num_queries, num_ways)`.
    """
    inferred_ways = num_ways if num_ways is not None else int(support_labels.max().item()) + 1
    prototypes = compute_prototypes(
        support_embeddings=support_embeddings,
        support_labels=support_labels,
        num_ways=inferred_ways,
    )
    logits = prototypical_logits(
        query_embeddings=query_embeddings,
        prototypes=prototypes,
        metric=metric,
        normalize=normalize,
        temperature=temperature,
    )
    preds = logits.argmax(dim=-1)
    accuracy = (preds == query_labels).float().mean().item()
    return accuracy, logits


def evaluate_few_shot_episodes(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    episode_sampler,
    gather_episode_fn: Callable,
    num_ways: int | None = None,
    metric: str = "cosine",
    normalize: bool = True,
    temperature: float = 1.0,
) -> dict[str, float]:
    """
    Evaluates prototypical few-shot accuracy across all episodes yielded by `episode_sampler`.

    Args:
        embeddings: Pre-extracted feature matrix of shape `(M, embed_dim)`.
        labels: 1D label tensor of shape `(M,)` aligned with `embeddings`.
        episode_sampler: Iterable yielding `(support_idx, query_idx)` per episode.
        gather_episode_fn: Function taking `(embeddings, labels, support_idx, query_idx)`
            and returning `(support_x, support_y, query_x, query_y)`.
        num_ways: Optional explicit number of classes per episode; inferred from `support_y` if None.
        metric: `'cosine'` or `'euclidean'`.
        normalize: Whether to L2-normalize embeddings and prototypes before scoring.
        temperature: Optional temperature divisor for logits.

    Returns:
        Dictionary containing `mean_acc`, `std_acc`, `ci95`, and `num_episodes`.
    """
    episode_accs: list[float] = []

    for support_idx, query_idx in episode_sampler:
        support_x, support_y, query_x, query_y = gather_episode_fn(
            embeddings, labels, support_idx, query_idx
        )
        acc, _ = evaluate_episode(
            support_embeddings=support_x,
            support_labels=support_y,
            query_embeddings=query_x,
            query_labels=query_y,
            num_ways=num_ways,
            metric=metric,
            normalize=normalize,
            temperature=temperature,
        )
        episode_accs.append(acc)

    num_episodes = len(episode_accs)
    if num_episodes == 0:
        raise ValueError("episode_sampler yielded zero episodes.")

    mean_acc = sum(episode_accs) / num_episodes
    if num_episodes > 1:
        sample_var = sum((acc - mean_acc) ** 2 for acc in episode_accs) / (num_episodes - 1)
        std_acc = math.sqrt(sample_var)
        ci95 = 1.96 * (std_acc / math.sqrt(num_episodes))
    else:
        std_acc = 0.0
        ci95 = 0.0

    return {
        "mean_acc": mean_acc,
        "std_acc": std_acc,
        "ci95": ci95,
        "num_episodes": float(num_episodes),
    }