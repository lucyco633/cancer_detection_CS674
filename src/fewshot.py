from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F

from data import Episode, EpisodeSampler, gather_episode_tensors


@dataclass
class FewShotResult:
    """Summary metrics across N-way K-shot evaluation episodes."""
    mean_acc: float
    std_acc: float
    ci95_low: float
    ci95_high: float
    num_episodes: int
    episode_accuracies: list[float]


def compute_prototypes(
    support_embeddings: torch.Tensor,
    support_labels: torch.Tensor,
    num_classes: int | None = None,
    normalize: bool = False,
) -> torch.Tensor:
    """Compute mean class prototypes of shape (C, D) from support embeddings.

    `support_labels` are expected to be contiguous episode labels in `0 .. C-1`.
    """
    if support_embeddings.ndim != 2:
        raise ValueError(
            f"Expected 2D support_embeddings (N_s, D), got {tuple(support_embeddings.shape)}."
        )
    if support_labels.ndim != 1 or support_labels.shape[0] != support_embeddings.shape[0]:
        raise ValueError("support_labels must be 1D and match support_embeddings row count.")

    if num_classes is None:
        num_classes = int(support_labels.max().item()) + 1 if support_labels.numel() > 0 else 0
    if num_classes <= 0:
        raise ValueError("num_classes must be positive.")

    dim = support_embeddings.shape[1]
    prototypes = torch.zeros((num_classes, dim), dtype=support_embeddings.dtype, device=support_embeddings.device)

    for cls_idx in range(num_classes):
        mask = support_labels == cls_idx
        if not torch.any(mask):
            raise ValueError(f"Support set contains no samples for episode class {cls_idx}.")
        proto = support_embeddings[mask].mean(dim=0)
        if normalize:
            proto = F.normalize(proto, dim=-1)
        prototypes[cls_idx] = proto

    return prototypes


def predict_prototypes(
    prototypes: torch.Tensor,
    query_embeddings: torch.Tensor,
    metric: str = "euclidean",
    temperature: float = 1.0,
) -> torch.Tensor:
    """Compute class logits of shape (N_q, C) from prototypes (C, D) to query embeddings (N_q, D).

    Supports `'euclidean'` (negative squared distance) or `'cosine'` similarity.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    if prototypes.ndim != 2 or query_embeddings.ndim != 2:
        raise ValueError("Expected 2D prototypes (C, D) and query_embeddings (N_q, D).")
    if prototypes.shape[1] != query_embeddings.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch: prototypes {prototypes.shape[1]} vs "
            f"query_embeddings {query_embeddings.shape[1]}."
        )

    if metric == "euclidean":
        # Negative squared Euclidean distance: higher score = closer prototype.
        dists_sq = torch.cdist(query_embeddings.float(), prototypes.float(), p=2.0).pow(2)
        logits = -dists_sq / temperature
    elif metric == "cosine":
        q_norm = F.normalize(query_embeddings.float(), dim=-1)
        p_norm = F.normalize(prototypes.float(), dim=-1)
        logits = (q_norm @ p_norm.T) / temperature
    else:
        raise ValueError(f"Unsupported metric '{metric}'. Choose 'euclidean' or 'cosine'.")

    return logits.to(dtype=query_embeddings.dtype)


def confidence_interval_95(scores: list[float] | torch.Tensor) -> tuple[float, float, float, float]:
    """Return (mean, std, ci95_low, ci95_high) using normal approximation (1.96 * SE)."""
    tensor = torch.as_tensor(scores, dtype=torch.float64)
    if tensor.numel() == 0:
        raise ValueError("Cannot compute confidence interval from an empty score list.")

    mean = float(tensor.mean().item())
    n = tensor.numel()
    std = float(tensor.std(unbiased=True).item()) if n > 1 else 0.0
    se = std / math.sqrt(n) if n > 1 else 0.0
    margin = 1.96 * se
    return mean, std, mean - margin, mean + margin


@torch.no_grad()
def evaluate_episode(
    support_x: torch.Tensor,
    support_y: torch.Tensor,
    query_x: torch.Tensor,
    query_y: torch.Tensor,
    n_way: int,
    metric: str = "euclidean",
    normalize_prototypes: bool = False,
    temperature: float = 1.0,
) -> float:
    """Return top-1 classification accuracy (in [0.0, 1.0]) on a single episode."""
    prototypes = compute_prototypes(
        support_embeddings=support_x,
        support_labels=support_y,
        num_classes=n_way,
        normalize=normalize_prototypes,
    )
    logits = predict_prototypes(
        prototypes=prototypes,
        query_embeddings=query_x,
        metric=metric,
        temperature=temperature,
    )
    preds = logits.argmax(dim=-1)
    correct = (preds == query_y.to(preds.device)).float().mean()
    return float(correct.item())


@torch.no_grad()
def evaluate_fewshot(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    sampler: EpisodeSampler,
    metric: str = "euclidean",
    normalize_prototypes: bool = False,
    temperature: float = 1.0,
    device: torch.device | str = "cpu",
) -> FewShotResult:
    """Evaluate prototype classification across all episodes yielded by `sampler`."""
    device = torch.device(device)
    embeddings_cpu = embeddings.cpu()
    labels_cpu = labels.cpu()

    episode_accs: list[float] = []
    for episode in sampler:
        if not isinstance(episode, Episode):
            raise TypeError(f"Expected Episode instance from sampler, got {type(episode)}.")

        support_x, support_y, query_x, query_y = gather_episode_tensors(
            embeddings=embeddings_cpu,
            labels=labels_cpu,
            episode=episode,
        )
        acc = evaluate_episode(
            support_x=support_x.to(device),
            support_y=support_y.to(device),
            query_x=query_x.to(device),
            query_y=query_y.to(device),
            n_way=sampler.n_way,
            metric=metric,
            normalize_prototypes=normalize_prototypes,
            temperature=temperature,
        )
        episode_accs.append(acc)

    mean_acc, std_acc, ci95_low, ci95_high = confidence_interval_95(episode_accs)
    return FewShotResult(
        mean_acc=mean_acc,
        std_acc=std_acc,
        ci95_low=ci95_low,
        ci95_high=ci95_high,
        num_episodes=len(episode_accs),
        episode_accuracies=episode_accs,
    )