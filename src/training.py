from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn

from data import EpisodeSampler
from features import get_or_extract_embeddings
from fewshot import FewShotResult, evaluate_fewshot
from models import ViTClassifier, inject_lora, save_lora_weights


@dataclass
class TrainResult:
    """History and best validation metrics for a training run."""
    best_val_acc: float
    best_epoch: int
    history: list[dict[str, float]]


def freeze_except(
    model: nn.Module,
    trainable_prefixes: tuple[str, ...] = ("head",),
    trainable_substrings: tuple[str, ...] = (),
) -> nn.Module:
    """Freeze all parameters except those matching name prefixes or substrings."""
    for name, param in model.named_parameters():
        matches_prefix = any(name.startswith(p) for p in trainable_prefixes)
        matches_substr = any(s in name for s in trainable_substrings)
        param.requires_grad = matches_prefix or matches_substr
    return model


def count_parameters(model: nn.Module) -> dict[str, int | float]:
    """Return trainable, frozen, and total parameter counts plus trainable percentage."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    frozen = total - trainable
    trainable_pct = (100.0 * trainable / total) if total > 0 else 0.0
    return {
        "trainable": trainable,
        "frozen": frozen,
        "total": total,
        "trainable_pct": trainable_pct,
    }


def build_optimizer(
    model: nn.Module,
    lr: float = 1e-4,
    weight_decay: float = 1e-2,
    optimizer_name: str = "adamw",
) -> torch.optim.Optimizer:
    """Create an optimizer over currently trainable parameters."""
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("No trainable parameters found. Check freeze settings before building optimizer.")

    name = optimizer_name.lower()
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer '{optimizer_name}'. Choose 'adamw', 'adam', or 'sgd'.")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs: int,
    scheduler_name: str = "cosine",
    min_lr: float = 1e-6,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Create a learning rate scheduler across `epochs`."""
    if epochs <= 0:
        raise ValueError("epochs must be positive.")

    name = scheduler_name.lower()
    if name == "none":
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=min_lr)
    if name == "step":
        step_size = max(1, epochs // 3)
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.1)
    raise ValueError(f"Unsupported scheduler '{scheduler_name}'. Choose 'none', 'cosine', or 'step'.")


def _unpack_batch(batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract (inputs, labels) from tuple or dict batches."""
    if isinstance(batch, dict):
        inputs = batch["pixel_values"]
        targets = batch.get("labels", batch.get("label"))
    else:
        inputs, targets = batch
    if targets is None:
        raise ValueError("Batch is missing target labels.")
    return inputs, targets


def train_one_epoch(
    model: nn.Module,
    dataloader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device | str = "cpu",
    max_grad_norm: float | None = None,
) -> dict[str, float]:
    """Run one training epoch and return loss and top-1 accuracy."""
    device = torch.device(device)
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch in dataloader:
        inputs, targets = _unpack_batch(batch)
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True).long()

        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()

        if max_grad_norm is not None and max_grad_norm > 0:
            nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=max_grad_norm,
            )

        optimizer.step()

        batch_size = targets.size(0)
        total_loss += float(loss.item()) * batch_size
        total_correct += int((logits.argmax(dim=-1) == targets).sum().item())
        total_samples += batch_size

    if total_samples == 0:
        return {"loss": 0.0, "acc": 0.0}
    return {
        "loss": total_loss / total_samples,
        "acc": total_correct / total_samples,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader,
    criterion: nn.Module | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Evaluate classification accuracy (and optional loss) on a dataloader."""
    device = torch.device(device)
    was_training = model.training
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch in dataloader:
        inputs, targets = _unpack_batch(batch)
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True).long()

        logits = model(inputs)
        if criterion is not None:
            loss = criterion(logits, targets)
            total_loss += float(loss.item()) * targets.size(0)

        total_correct += int((logits.argmax(dim=-1) == targets).sum().item())
        total_samples += targets.size(0)

    model.train(was_training)

    if total_samples == 0:
        return {"loss": 0.0, "acc": 0.0}
    return {
        "loss": (total_loss / total_samples) if criterion is not None else 0.0,
        "acc": total_correct / total_samples,
    }


def fit(
    model: nn.Module,
    train_loader,
    val_loader,
    epochs: int = 10,
    lr: float = 1e-4,
    weight_decay: float = 1e-2,
    optimizer_name: str = "adamw",
    scheduler_name: str = "cosine",
    min_lr: float = 1e-6,
    max_grad_norm: float | None = 1.0,
    device: torch.device | str = "cpu",
    checkpoint_path: str | Path | None = None,
    save_fn: Callable[[nn.Module, Path], None] | None = None,
    on_epoch_end: Callable[[int, dict[str, float]], None] | None = None,
) -> TrainResult:
    """Train a model across epochs, tracking best validation accuracy and optional checkpoints."""
    device = torch.device(device)
    model.to(device)

    optimizer = build_optimizer(
        model=model,
        lr=lr,
        weight_decay=weight_decay,
        optimizer_name=optimizer_name,
    )
    scheduler = build_scheduler(
        optimizer=optimizer,
        epochs=epochs,
        scheduler_name=scheduler_name,
        min_lr=min_lr,
    )
    criterion = nn.CrossEntropyLoss()

    history: list[dict[str, float]] = []
    best_val_acc = -1.0
    best_epoch = 0

    ckpt_file = Path(checkpoint_path) if checkpoint_path is not None else None
    if ckpt_file is not None:
        ckpt_file.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            max_grad_norm=max_grad_norm,
        )
        val_metrics = evaluate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
        )

        current_lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()

        row = {
            "epoch": float(epoch),
            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["acc"],
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],
            "lr": float(current_lr),
        }
        history.append(row)

        if val_metrics["acc"] > best_val_acc:
            best_val_acc = val_metrics["acc"]
            best_epoch = epoch
            if ckpt_file is not None:
                if save_fn is not None:
                    save_fn(model, ckpt_file)
                else:
                    torch.save(model.state_dict(), ckpt_file)

        if on_epoch_end is not None:
            on_epoch_end(epoch, row)

    return TrainResult(
        best_val_acc=best_val_acc,
        best_epoch=best_epoch,
        history=history,
    )


def run_linear_probe(
    backbone: nn.Module,
    train_loader,
    val_loader,
    num_classes: int,
    embed_dim: int,
    feature_mode: str = "cls",
    epochs: int = 15,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    scheduler_name: str = "cosine",
    device: torch.device | str = "cpu",
    checkpoint_path: str | Path | None = None,
) -> dict[str, object]:
    """Train a linear head on top of a frozen ViT backbone."""
    model = ViTClassifier(
        backbone=backbone,
        num_classes=num_classes,
        embed_dim=embed_dim,
        feature_mode=feature_mode,
        keep_backbone_eval=True,
    )
    freeze_except(model, trainable_prefixes=("head",))
    stats = count_parameters(model)

    result = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        scheduler_name=scheduler_name,
        max_grad_norm=None,
        device=device,
        checkpoint_path=checkpoint_path,
    )
    return {
        "model": model,
        "param_stats": stats,
        "result": result,
    }


def run_lora_training(
    backbone: nn.Module,
    train_loader,
    val_loader,
    num_classes: int,
    embed_dim: int,
    target_names: tuple[str, ...] = ("q_proj", "v_proj"),
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    feature_mode: str = "cls",
    keep_backbone_eval: bool = False,
    epochs: int = 15,
    lr: float = 1e-4,
    weight_decay: float = 1e-2,
    scheduler_name: str = "cosine",
    max_grad_norm: float | None = 1.0,
    device: torch.device | str = "cpu",
    checkpoint_path: str | Path | None = None,
) -> dict[str, object]:
    """Inject LoRA adapters into `backbone` and fine-tune LoRA weights + classifier head."""
    adapted_backbone, wrapped_count = inject_lora(
        model=backbone,
        target_names=target_names,
        rank=rank,
        alpha=alpha,
        dropout=dropout,
    )
    model = ViTClassifier(
        backbone=adapted_backbone,
        num_classes=num_classes,
        embed_dim=embed_dim,
        feature_mode=feature_mode,
        keep_backbone_eval=keep_backbone_eval,
    )
    freeze_except(
        model,
        trainable_prefixes=("head",),
        trainable_substrings=("lora_",),
    )
    stats = count_parameters(model)

    result = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        scheduler_name=scheduler_name,
        max_grad_norm=max_grad_norm,
        device=device,
        checkpoint_path=checkpoint_path,
        save_fn=save_lora_weights if checkpoint_path is not None else None,
    )
    return {
        "model": model,
        "wrapped_layers": wrapped_count,
        "param_stats": stats,
        "result": result,
    }


def run_fewshot_evaluation(
    backbone: nn.Module,
    dataloader,
    sampler: EpisodeSampler,
    cache_dir: str | Path | None = None,
    cache_key: dict | None = None,
    feature_mode: str = "cls",
    normalize_embeddings: bool = False,
    metric: str = "euclidean",
    normalize_prototypes: bool = False,
    temperature: float = 1.0,
    overwrite_cache: bool = False,
    device: torch.device | str = "cpu",
) -> FewShotResult:
    """Extract (or load cached) embeddings and evaluate prototypical episodes."""
    if cache_dir is not None and cache_key is not None:
        embeddings, labels = get_or_extract_embeddings(
            backbone=backbone,
            dataloader=dataloader,
            cache_dir=cache_dir,
            cache_key=cache_key,
            device=device,
            feature_mode=feature_mode,
            normalize=normalize_embeddings,
            overwrite=overwrite_cache,
        )
    else:
        from features import extract_embeddings

        embeddings, labels = extract_embeddings(
            backbone=backbone,
            dataloader=dataloader,
            device=device,
            feature_mode=feature_mode,
            normalize=normalize_embeddings,
        )

    return evaluate_fewshot(
        embeddings=embeddings,
        labels=labels,
        sampler=sampler,
        metric=metric,
        normalize_prototypes=normalize_prototypes,
        temperature=temperature,
        device=device,
    )