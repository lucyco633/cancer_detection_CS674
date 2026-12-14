"""Run linear probing, LoRA (across rank/alpha pairs), and few-shot sweeps.

Run from the project root with:
    PYTHONPATH=src python main.py
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import ViTModel

from data import EpisodeSampler, build_dataloaders
from features import get_or_extract_embeddings
from fewshot import evaluate_fewshot
from training import run_linear_probe, run_lora_training


DEFAULT_MODEL = "google/vit-base-patch16-224"
DEFAULT_LORA_CONFIGS = ((4, 8.0), (8, 16.0), (16, 32.0))
DEFAULT_PERCENTS = (1.0, 5.0, 10.0)


def _synthetic_splits(
    image_size: int,
    num_classes: int = 6,
    train_per_class: int = 12,
    val_per_class: int = 6,
    eval_per_class: int = 80,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader, list[int]]:
    """Create small synthetic train/val/eval loaders when no --data-dir is passed."""
    g = torch.Generator().manual_seed(seed)

    def make_split(per_class: int, offset: float) -> tuple[TensorDataset, list[int]]:
        xs, ys = [], []
        for c in range(num_classes):
            center = (c - num_classes / 2.0) * 0.35 + offset
            imgs = torch.randn((per_class, 3, image_size, image_size), generator=g) * 0.25 + center
            xs.append(imgs)
            ys.extend([c] * per_class)
        y_tensor = torch.tensor(ys, dtype=torch.long)
        return TensorDataset(torch.cat(xs, dim=0), y_tensor), ys

    train_ds, _ = make_split(train_per_class, offset=0.0)
    val_ds, _ = make_split(val_per_class, offset=0.02)
    eval_ds, eval_labels = make_split(eval_per_class, offset=0.04)

    return (
        DataLoader(train_ds, batch_size=8, shuffle=True),
        DataLoader(val_ds, batch_size=8, shuffle=False),
        DataLoader(eval_ds, batch_size=16, shuffle=False),
        eval_labels,
    )


def prepare_data(
    data_dir: Path | None,
    image_size: int,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> tuple[DataLoader, DataLoader, DataLoader, list[int], int, str]:
    """Return (train_loader, val_loader, eval_loader, eval_labels, num_classes, tag)."""
    if data_dir is not None:
        bundle = build_dataloaders(
            data_dir=data_dir,
            batch_size=batch_size,
            num_workers=num_workers,
            image_size=image_size,
        )
        loaders = bundle["loaders"]
        eval_split = "test" if "test" in loaders else "val"
        eval_loader = loaders[eval_split]
        eval_labels = [int(y) for _, y in eval_loader.dataset.samples]
        return (
            loaders["train"],
            loaders["val"],
            eval_loader,
            eval_labels,
            int(bundle["num_classes"]),
            f"{data_dir.name}/{eval_split}",
        )

    print("[INFO] No --data-dir provided; using synthetic tensors for quick testing.")
    train_l, val_l, eval_l, eval_labels = _synthetic_splits(image_size=image_size, seed=seed)
    return train_l, val_l, eval_l, eval_labels, 6, "synthetic"


def run_probe_experiment(
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_classes: int,
    feature_mode: str,
    epochs: int,
    lr: float,
    device: torch.device,
) -> None:
    backbone = ViTModel.from_pretrained(model_name, add_pooling_layer=False)
    out = run_linear_probe(
        backbone=backbone,
        train_loader=train_loader,
        val_loader=val_loader,
        num_classes=num_classes,
        embed_dim=backbone.config.hidden_size,
        feature_mode=feature_mode,
        epochs=epochs,
        lr=lr,
        device=device,
    )
    res = out["result"]
    stats = out["param_stats"]
    print(
        f"[LINEAR PROBE] mode={feature_mode} epochs={epochs} "
        f"trainable={stats['trainable']:,} ({stats['trainable_pct']:.2f}%) | "
        f"best_val_acc={res.best_val_acc * 100:.2f}% (epoch {res.best_epoch})"
    )


def run_lora_sweep(
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_classes: int,
    lora_pairs: list[tuple[int, float]],
    targets: tuple[str, ...],
    dropout: float,
    feature_mode: str,
    epochs: int,
    lr: float,
    device: torch.device,
) -> None:
    print(f"\n[LORA SWEEP] targets={targets} epochs={epochs} lr={lr}")
    for rank, alpha in lora_pairs:
        backbone = ViTModel.from_pretrained(model_name, add_pooling_layer=False)
        out = run_lora_training(
            backbone=backbone,
            train_loader=train_loader,
            val_loader=val_loader,
            num_classes=num_classes,
            embed_dim=backbone.config.hidden_size,
            target_names=targets,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            feature_mode=feature_mode,
            epochs=epochs,
            lr=lr,
            device=device,
        )
        res = out["result"]
        stats = out["param_stats"]
        print(
            f"  - rank={rank:2d}, alpha={alpha:4.1f} | wrapped={out['wrapped_layers']} | "
            f"trainable={stats['trainable']:,} ({stats['trainable_pct']:.2f}%) | "
            f"best_val_acc={res.best_val_acc * 100:.2f}% (epoch {res.best_epoch})"
        )


def run_fewshot_sweep(
    model_name: str,
    eval_loader: DataLoader,
    eval_labels: list[int],
    split_tag: str,
    cache_dir: Path,
    percents: list[float],
    feature_mode: str,
    n_way: int,
    n_query: int,
    num_episodes: int,
    metric: str,
    seed: int,
    device: torch.device,
) -> None:
    backbone = ViTModel.from_pretrained(model_name, add_pooling_layer=False)
    cache_key = {
        "model_name": model_name,
        "split": split_tag,
        "feature_mode": feature_mode,
        "normalize": True,
    }
    embeddings, emb_labels = get_or_extract_embeddings(
        backbone=backbone,
        dataloader=eval_loader,
        cache_dir=cache_dir,
        cache_key=cache_key,
        device=device,
        feature_mode=feature_mode,
        normalize=True,
    )

    min_per_class = min(Counter(eval_labels).values())
    print(
        f"\n[FEW-SHOT SWEEP] split={split_tag} metric={metric} "
        f"min_per_class={min_per_class} n_way={n_way} n_query={n_query}"
    )

    for pct in percents:
        k_shot = max(1, round((pct / 100.0) * min_per_class))
        if k_shot + n_query > min_per_class:
            print(
                f"  - {pct:4.1f}% (k_shot={k_shot}): skipped "
                f"(k_shot + n_query = {k_shot + n_query} > {min_per_class})"
            )
            continue

        sampler = EpisodeSampler(
            dataset_or_labels=emb_labels,
            n_way=n_way,
            k_shot=k_shot,
            n_query=n_query,
            num_episodes=num_episodes,
            seed=seed,
        )
        res = evaluate_fewshot(
            embeddings=embeddings,
            labels=emb_labels,
            sampler=sampler,
            metric=metric,
            normalize_prototypes=(metric == "cosine"),
            device=device,
        )
        print(
            f"  - {pct:5.1f}% (k_shot={k_shot:2d}): "
            f"acc={res.mean_acc * 100:5.2f}% "
            f"[95% CI: {res.ci95_low * 100:5.2f}%, {res.ci95_high * 100:5.2f}%]"
        )


def parse_lora_pairs(raw_pairs: list[str]) -> list[tuple[int, float]]:
    """Parse CLI entries like '4:8' or '8:16.0' into (rank, alpha) tuples."""
    parsed: list[tuple[int, float]] = []
    for item in raw_pairs:
        rank_s, sep, alpha_s = item.partition(":")
        if not sep:
            raise ValueError(f"Invalid LoRA pair '{item}'. Expected format 'rank:alpha', e.g. '8:16'.")
        parsed.append((int(rank_s), float(alpha_s)))
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean runner for linear probe, LoRA, and few-shot sweeps.")
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/cache"))
    parser.add_argument("--feature-mode", default="cls", choices=("cls", "mean_patch", "mean_all"))
    parser.add_argument("--targets", nargs="+", default=["q_proj", "v_proj"])
    parser.add_argument(
        "--lora-pairs",
        nargs="+",
        default=[f"{r}:{a:g}" for r, a in DEFAULT_LORA_CONFIGS],
        help="List of rank:alpha pairs, e.g. 4:8 8:16 16:32",
    )
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument(
        "--percents",
        nargs="+",
        type=float,
        default=list(DEFAULT_PERCENTS),
        help="Labeled data percentages for few-shot support shots, e.g. 1 5 10",
    )
    parser.add_argument("--n-way", type=int, default=5)
    parser.add_argument("--n-query", type=int, default=5)
    parser.add_argument("--num-episodes", type=int, default=200)
    parser.add_argument("--metric", default="cosine", choices=("cosine", "euclidean"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--probe-lr", type=float, default=1e-3)
    parser.add_argument("--lora-lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-probe", action="store_true")
    parser.add_argument("--skip-lora", action="store_true")
    parser.add_argument("--skip-fewshot", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device} | Model: {args.model_name}")

    backbone_cfg = ViTModel.from_pretrained(args.model_name, add_pooling_layer=False).config
    image_size = int(getattr(backbone_cfg, "image_size", 224))

    train_loader, val_loader, eval_loader, eval_labels, num_classes, split_tag = prepare_data(
        data_dir=args.data_dir,
        image_size=image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    if not args.skip_probe:
        run_probe_experiment(
            model_name=args.model_name,
            train_loader=train_loader,
            val_loader=val_loader,
            num_classes=num_classes,
            feature_mode=args.feature_mode,
            epochs=args.epochs,
            lr=args.probe_lr,
            device=device,
        )

    if not args.skip_lora:
        run_lora_sweep(
            model_name=args.model_name,
            train_loader=train_loader,
            val_loader=val_loader,
            num_classes=num_classes,
            lora_pairs=parse_lora_pairs(args.lora_pairs),
            targets=tuple(args.targets),
            dropout=args.lora_dropout,
            feature_mode=args.feature_mode,
            epochs=args.epochs,
            lr=args.lora_lr,
            device=device,
        )

    if not args.skip_fewshot:
        run_fewshot_sweep(
            model_name=args.model_name,
            eval_loader=eval_loader,
            eval_labels=eval_labels,
            split_tag=split_tag,
            cache_dir=args.cache_dir,
            percents=args.percents,
            feature_mode=args.feature_mode,
            n_way=args.n_way,
            n_query=args.n_query,
            num_episodes=args.num_episodes,
            metric=args.metric,
            seed=args.seed,
            device=device,
        )


if __name__ == "__main__":
    main()
