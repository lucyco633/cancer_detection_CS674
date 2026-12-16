from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from backbone import load_backbone
from few_shot import (
    compute_prototypes,
    evaluate_few_shot_episodes,
    prototypical_logits,
)
from my_models import (
    LoRAViTClassifier,
    encode_features,
    extract_embeddings,
    get_trainable_parameters,
    print_trainable_summary,
)

from my_data import gather_episode_tensors


def evaluate_classifier_loader(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluates loss and top-1 accuracy over a standard `(images, labels)` DataLoader."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, dtype=torch.long, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / max(total, 1)
    avg_acc = correct / max(total, 1)
    return avg_loss, avg_acc


# ==============================================================================
# 1. LORA FINE-TUNING
# ==============================================================================

def train_lora_classifier(
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader | None = None,
    num_classes: int = 5,
    epochs: int = 15,
    lr: float = 1e-4,
    head_lr: float | None = None,
    weight_decay: float = 1e-2,
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.1,
    target_modules: list[str] | None = None,
    bias: str = "none",
    save_dir: str | Path | None = None,
    device: torch.device | str | None = None,
) -> tuple[LoRAViTClassifier, dict[str, list[float]]]:
    """
    Fine-tunes `LoRAViTClassifier` on `(images, labels)` batches using PEFT LoRA
    adapters and a trainable linear classification head.
    """
    dev = torch.device(device) if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = LoRAViTClassifier(
        model_name=model_name,
        num_classes=num_classes,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias=bias,
    ).to(dev)

    print_trainable_summary(model)

    effective_head_lr = head_lr if head_lr is not None else lr
    optimizer = torch.optim.AdamW(
        [
            {
                "params": get_trainable_parameters(model.backbone),
                "lr": lr,
            },
            {
                "params": get_trainable_parameters(model.head),
                "lr": effective_head_lr,
            },
        ],
        weight_decay=weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    best_val_acc = -1.0
    out_path = Path(save_dir) if save_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(dev, non_blocking=True)
            labels = labels.to(dev, dtype=torch.long, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)

        log_msg = (
            f"[LoRA | Epoch {epoch:02d}/{epochs:02d}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f}"
        )

        if val_loader is not None:
            val_loss, val_acc = evaluate_classifier_loader(model, val_loader, criterion, dev)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            log_msg += f" | val_loss={val_loss:.4f} val_acc={val_acc:.4f}"

            if out_path is not None and val_acc > best_val_acc:
                best_val_acc = val_acc
                model.backbone.save_pretrained(out_path / "lora_adapter")
                torch.save(model.head.state_dict(), out_path / "classifier_head.pt")

        print(log_msg)

    if out_path is not None and val_loader is None:
        model.backbone.save_pretrained(out_path / "lora_adapter")
        torch.save(model.head.state_dict(), out_path / "classifier_head.pt")

    return model, history


# ==============================================================================
# 2. LINEAR PROBING (Frozen Backbone + Linear Head)
# ==============================================================================

class LinearProbeClassifier(nn.Module):
    """Frozen vision backbone paired with a single trainable linear classification head."""

    def __init__(self, backbone: nn.Module, embed_dim: int, num_classes: int = 5):
        super().__init__()
        self.backbone = backbone
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            features = encode_features(self.backbone, images)
        return self.head(features)


def train_linear_probe(
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader | None = None,
    num_classes: int = 5,
    epochs: int = 25,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    use_cached_embeddings: bool = True,
    device: torch.device | str | None = None,
) -> tuple[LinearProbeClassifier, dict[str, list[float]]]:
    """
    Trains a linear probe on top of a frozen backbone.

    When `use_cached_embeddings=True`, extracts embeddings once via `extract_embeddings`
    so linear head epochs run very quickly. Set `use_cached_embeddings=False` to run
    `encode_features` per batch (useful if `train_loader` uses random augmentations).
    """
    dev = torch.device(device) if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    backbone, _, embed_dim = load_backbone(model_name=model_name)
    probe_model = LinearProbeClassifier(
        backbone=backbone,
        embed_dim=embed_dim,
        num_classes=num_classes,
    ).to(dev)

    optimizer = torch.optim.AdamW(
        probe_model.head.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    if use_cached_embeddings:
        train_feats, train_labels = extract_embeddings(backbone, train_loader, dev)
        train_feats = train_feats.to(dev)
        train_labels = train_labels.to(dev, dtype=torch.long)

        val_data = None
        if val_loader is not None:
            val_feats, val_labels = extract_embeddings(backbone, val_loader, dev)
            val_data = (val_feats.to(dev), val_labels.to(dev, dtype=torch.long))

        for epoch in range(1, epochs + 1):
            probe_model.head.train()
            optimizer.zero_grad(set_to_none=True)
            logits = probe_model.head(train_feats)
            loss = criterion(logits, train_labels)
            loss.backward()
            optimizer.step()

            train_loss = loss.item()
            train_acc = (logits.argmax(dim=-1) == train_labels).float().mean().item()
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)

            log_msg = (
                f"[LinearProbe | Epoch {epoch:02d}/{epochs:02d}] "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f}"
            )

            if val_data is not None:
                val_feats, val_labels = val_data
                probe_model.head.eval()
                with torch.no_grad():
                    val_logits = probe_model.head(val_feats)
                    val_loss = criterion(val_logits, val_labels).item()
                    val_acc = (val_logits.argmax(dim=-1) == val_labels).float().mean().item()
                history["val_loss"].append(val_loss)
                history["val_acc"].append(val_acc)
                log_msg += f" | val_loss={val_loss:.4f} val_acc={val_acc:.4f}"

            print(log_msg)

        return probe_model, history

    for epoch in range(1, epochs + 1):
        probe_model.backbone.eval()
        probe_model.head.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(dev, non_blocking=True)
            labels = labels.to(dev, dtype=torch.long, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = probe_model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)

        log_msg = (
            f"[LinearProbe | Epoch {epoch:02d}/{epochs:02d}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f}"
        )

        if val_loader is not None:
            val_loss, val_acc = evaluate_classifier_loader(probe_model, val_loader, criterion, dev)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            log_msg += f" | val_loss={val_loss:.4f} val_acc={val_acc:.4f}"

        print(log_msg)

    return probe_model, history


# ==============================================================================
# 3. FEW-SHOT EPISODIC TRAINING & PROTOTYPICAL EVALUATION
# ==============================================================================

def train_few_shot_episodes(
    train_embeddings: torch.Tensor,
    train_labels: torch.Tensor,
    episode_sampler_factory: Callable[[], object],
    gather_episode_fn: Callable,
    epochs: int = 20,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    metric: str = "cosine",
    normalize: bool = True,
    temperature: float = 0.1,
    device: torch.device | str | None = None,
) -> tuple[nn.Module, list[float]]:
    """
    Trains a lightweight projection/metric head episodically on cached embeddings
    using prototypical class centroids and query cross-entropy loss.

    Args:
        train_embeddings: Pre-extracted feature matrix of shape `(M, embed_dim)`.
        train_labels: 1D label tensor of shape `(M,)` aligned with `train_embeddings`.
        episode_sampler_factory: Zero-arg callable returning a fresh episode iterable
            (yielding `(support_idx, query_idx)`) for each training epoch.
        gather_episode_fn: Function `(embeddings, labels, support_idx, query_idx)` ->
            `(support_x, support_y, query_x, query_y)`.
        temperature: Softmax temperature divisor (`0.1` is typical for cosine similarity).
    """
    dev = torch.device(device) if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    embed_dim = train_embeddings.size(1)
    # Identity initialization preserves pretrained geometry at epoch 0 while allowing adaptation
    proj_head = nn.Linear(embed_dim, embed_dim, bias=False).to(dev)
    nn.init.eye_(proj_head.weight)

    optimizer = torch.optim.AdamW(proj_head.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    feats_cpu = train_embeddings.cpu()
    labels_cpu = train_labels.cpu()
    epoch_accs: list[float] = []

    for epoch in range(1, epochs + 1):
        proj_head.train()
        sampler = episode_sampler_factory()
        episode_losses: list[float] = []
        episode_accs: list[float] = []

        # for support_idx, query_idx in sampler:
        #     support_x, support_y, query_x, query_y = gather_episode_fn(
        #         feats_cpu, labels_cpu, support_idx, query_idx
        #     )
        for episode in sampler:
            support_idx = episode.support_indices
            query_idx = episode.query_indices
            support_x, support_y, query_x, query_y = gather_episode_tensors(
                feats_cpu, labels_cpu, episode
            )
            
            support_x = support_x.to(dev)
            support_y = support_y.to(dev, dtype=torch.long)
            query_x = query_x.to(dev)
            query_y = query_y.to(dev, dtype=torch.long)

            num_ways = int(support_y.max().item()) + 1
            sup_emb = proj_head(support_x)
            qry_emb = proj_head(query_x)

            prototypes = compute_prototypes(sup_emb, support_y, num_ways=num_ways)
            logits = prototypical_logits(
                query_embeddings=qry_emb,
                prototypes=prototypes,
                metric=metric,
                normalize=normalize,
                temperature=temperature,
            )

            loss = criterion(logits, query_y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            acc = (logits.argmax(dim=-1) == query_y).float().mean().item()
            episode_losses.append(loss.item())
            episode_accs.append(acc)

        mean_loss = sum(episode_losses) / max(len(episode_losses), 1)
        mean_acc = sum(episode_accs) / max(len(episode_accs), 1)
        epoch_accs.append(mean_acc)
        print(
            f"[FewShotTrain | Epoch {epoch:02d}/{epochs:02d}] "
            f"episode_loss={mean_loss:.4f} episode_acc={mean_acc:.4f}"
        )

    return proj_head, epoch_accs


def run_few_shot_evaluation(
    model_name: str,
    eval_loader: DataLoader,
    episode_sampler,
    gather_episode_fn: Callable,
    proj_head: nn.Module | None = None,
    metric: str = "cosine",
    normalize: bool = True,
    temperature: float = 1.0,
    device: torch.device | str | None = None,
) -> dict[str, float]:
    """
    Extracts embeddings from `model_name` on `eval_loader` (must have `shuffle=False`)
    and evaluates prototypical few-shot episodes via `evaluate_few_shot_episodes`.
    """
    dev = torch.device(device) if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    backbone, _, _ = load_backbone(model_name=model_name)
    backbone = backbone.to(dev)
    embeddings, labels = extract_embeddings(backbone, eval_loader, dev)

    if proj_head is not None:
        proj_head = proj_head.to(dev)
        proj_head.eval()
        with torch.no_grad():
            embeddings = proj_head(embeddings.to(dev)).cpu()

    return evaluate_few_shot_episodes(
        embeddings=embeddings,
        labels=labels,
        episode_sampler=episode_sampler,
        gather_episode_fn=gather_episode_fn,
        metric=metric,
        normalize=normalize,
        temperature=temperature,
    )