import csv
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import torch
from torch.utils.data import TensorDataset

from backbone import load_backbone
from my_data import CSVImageDataset, EpisodeSampler, build_transforms, gather_episode_tensors
from few_shot import compute_prototypes, evaluate_few_shot_episodes, prototypical_logits
from my_models import encode_features, extract_embeddings
from train import (
    LinearProbeClassifier,
    train_few_shot_episodes,
    train_linear_probe,
    train_lora_classifier,
)

MODELS = [
    "google/vit-base-patch16-224",
    "owkin/phikon-v2",
    "openai/clip-vit-base-patch16",
    "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
]

LINEAR_PROBE_CONFIGS = [
    {"name": "lp_lr1e-3_ep25", "lr": 1e-3, "weight_decay": 1e-4, "epochs": 25},
    {"name": "lp_lr5e-4_ep25", "lr": 5e-4, "weight_decay": 1e-4, "epochs": 25},
]

LORA_CONFIGS = [
    {
        "name": "lora_r8_a16_lr1e-4",
        "r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.1,
        "lr": 1e-4,
        "head_lr": 5e-4,
        "weight_decay": 1e-2,
        "epochs": 15,
    },
    {
        "name": "lora_r16_a32_lr5e-5",
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.1,
        "lr": 5e-5,
        "head_lr": 5e-4,
        "weight_decay": 1e-2,
        "epochs": 15,
    },
]

FEW_SHOT_CONFIGS = [
    {
        "name": "fs_5w_5s_cos",
        "n_way": 5,
        "k_shot": 5,
        "q_query": 10,
        "num_episodes": 300,
        "metric": "cosine",
        "normalize": True,
        "train_head": False,
    },
    {
        "name": "fs_5w_1s_cos",
        "n_way": 5,
        "k_shot": 1,
        "q_query": 10,
        "num_episodes": 300,
        "metric": "cosine",
        "normalize": True,
        "train_head": False,
    },
    {
        "name": "fs_5w_5s_euc_head",
        "n_way": 5,
        "k_shot": 5,
        "q_query": 10,
        "num_episodes": 300,
        "metric": "euclidean",
        "normalize": True,
        "train_head": True,
        "head_epochs": 15,
        "head_lr": 1e-3,
    },
]


class EmbeddingDataset(TensorDataset):
    def __init__(self, features, labels):
        feat_tensor = torch.as_tensor(features)
        lbl_tensor = torch.as_tensor(labels)
        super().__init__(feat_tensor, lbl_tensor)
        self.img_labels = lbl_tensor.detach().cpu()
        self.labels = self.img_labels.numpy()
        self.targets = self.labels


def compute_accuracy_and_macro_f1(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = 5,
) -> tuple[float, float]:
    """Computes top-1 accuracy and unweighted macro F1 score across `num_classes`."""
    preds = preds.detach().cpu().long()
    targets = targets.detach().cpu().long()

    accuracy = (preds == targets).float().mean().item()

    f1_scores = []
    for c in range(num_classes):
        tp = ((preds == c) & (targets == c)).sum().item()
        fp = ((preds == c) & (targets != c)).sum().item()
        fn = ((preds != c) & (targets == c)).sum().item()

        denom = 2 * tp + fp + fn
        f1_c = (2.0 * tp / denom) if denom > 0 else 0.0
        f1_scores.append(f1_c)

    macro_f1 = sum(f1_scores) / max(num_classes, 1)
    return accuracy, macro_f1


@torch.no_grad()
def evaluate_module_metrics(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int = 5,
    use_cached_backbone: bool = False,
) -> tuple[float, float]:
    """Evaluates a classifier (`LoRAViTClassifier` or `LinearProbeClassifier`) for Acc and Macro F1."""
    model.eval()
    all_preds = []
    all_targets = []

    if use_cached_backbone and isinstance(model, LinearProbeClassifier):
        feats, targets = extract_embeddings(model.backbone, dataloader, device)
        logits = model.head(feats.to(device))
        all_preds.append(logits.argmax(dim=-1).cpu())
        all_targets.append(targets.long().cpu())
    else:
        for images, labels in dataloader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, dtype=torch.long, non_blocking=True)
            logits = model(images)
            all_preds.append(logits.argmax(dim=-1).cpu())
            all_targets.append(labels.cpu())

    return compute_accuracy_and_macro_f1(
        torch.cat(all_preds, dim=0),
        torch.cat(all_targets, dim=0),
        num_classes=num_classes,
    )


@torch.no_grad()
def evaluate_few_shot_acc_and_f1(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    episode_sampler,
    metric: str = "cosine",
    normalize: bool = True,
    proj_head: nn.Module | None = None,
    device: torch.device | None = None,
) -> tuple[float, float, float]:
    """
    Computes aggregate Accuracy, Macro F1, and 95% confidence interval across episodes.
    """
    dev = device or torch.device("cpu")
    feats = embeddings.to(dev)
    lbls = labels.to(dev, dtype=torch.long)

    if proj_head is not None:
        proj_head = proj_head.to(dev)
        proj_head.eval()
        feats = proj_head(feats)

    all_preds = []
    all_targets = []
    ep_accs = []

    for episode in episode_sampler:
        support_idx = episode.support_indices
        query_idx = episode.query_indices
        support_x, support_y, query_x, query_y = gather_episode_tensors(feats, lbls, episode)
        num_ways = int(support_y.max().item()) + 1
        prototypes = compute_prototypes(support_x, support_y, num_ways=num_ways)
        logits = prototypical_logits(
            query_x, prototypes, metric=metric, normalize=normalize
        )
        preds = logits.argmax(dim=-1)

        ep_acc = (preds == query_y).float().mean().item()
        ep_accs.append(ep_acc)
        all_preds.append(preds.cpu())
        all_targets.append(query_y.cpu())

    preds_cat = torch.cat(all_preds, dim=0)
    targets_cat = torch.cat(all_targets, dim=0)
    num_episode_classes = int(targets_cat.max().item()) + 1
    acc, macro_f1 = compute_accuracy_and_macro_f1(
        preds_cat, targets_cat, num_classes=num_episode_classes
    )

    n = len(ep_accs)
    mean_ep = sum(ep_accs) / max(n, 1)
    if n > 1:
        var = sum((a - mean_ep) ** 2 for a in ep_accs) / (n - 1)
        ci95 = 1.96 * ((var / n) ** 0.5)
    else:
        ci95 = 0.0

    return acc, macro_f1, ci95


def build_loaders(
    model_name: str,
    train_csv: str | Path,
    val_csv: str | Path,
    img_dir: str | Path,
    batch_size: int = 32,
    num_workers: int = 4,
):
    _, processor_or_preprocess, _ = load_backbone(model_name=model_name)
    train_transform = build_transforms(processor_or_preprocess, is_train=True)
    eval_transform = build_transforms(processor_or_preprocess, is_train=False)

    train_ds = CSVImageDataset(train_csv, img_dir, transform=train_transform, path_col='relpath', label_col='y')
    val_ds = CSVImageDataset(val_csv, img_dir, transform=eval_transform, path_col='relpath', label_col='y')

    # Eval-style train dataset (deterministic transform, shuffle=False) for clean caching/episodes
    train_eval_ds = CSVImageDataset(train_csv, img_dir, transform=eval_transform, path_col='relpath', label_col='y')

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    train_eval_loader = DataLoader(
        train_eval_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, train_eval_loader


def save_results(records: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "benchmark_results.json"
    csv_path = out_dir / "benchmark_results.csv"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    if records:
        fieldnames = sorted({k for r in records for k in r.keys()})
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)


def main():
    train_csv = "/home/jupyter-lucyco7/cancer_detection_CS674/src/data/sipakmed/train_seed0_processed.csv"
    val_csv = "/home/jupyter-lucyco7/cancer_detection_CS674/src/data/sipakmed/val_seed0_processed.csv"
    img_dir = "data/sipakmed/processed_224"
    output_dir = Path("outputs/benchmark")

    num_classes = 5
    batch_size = 32
    num_workers = 4
    seed = 42

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running full multi-paradigm benchmark on device: {device}")

    all_records: list[dict] = []

    for model_name in MODELS:
        model_slug = model_name.replace("/", "__")
        print("\n" + "#" * 80)
        print(f"BACKBONE: {model_name}")
        print("#" * 80)

        try:
            train_loader, val_loader, train_eval_loader = build_loaders(
                model_name=model_name,
                train_csv=train_csv,
                val_csv=val_csv,
                img_dir=img_dir,
                batch_size=batch_size,
                num_workers=num_workers,
            )

            # ------------------------------------------------------------------
            # 1. LINEAR PROBING SWEEP
            # ------------------------------------------------------------------
            for cfg in LINEAR_PROBE_CONFIGS:
                print(f"\n--- [Linear Probe] {model_name} | {cfg['name']} ---")
                probe_model, _ = train_linear_probe(
                    model_name=model_name,
                    train_loader=train_eval_loader,
                    val_loader=val_loader,
                    num_classes=num_classes,
                    epochs=cfg["epochs"],
                    lr=cfg["lr"],
                    weight_decay=cfg["weight_decay"],
                    use_cached_embeddings=True,
                    device=device,
                )
                val_acc, val_f1 = evaluate_module_metrics(
                    probe_model,
                    val_loader,
                    device=device,
                    num_classes=num_classes,
                    use_cached_backbone=True,
                )
                print(f"Result [{cfg['name']}] -> Val Acc: {val_acc:.4f} | Val Macro F1: {val_f1:.4f}")
                all_records.append({
                    "model": model_name,
                    "paradigm": "linear_probe",
                    "config": cfg["name"],
                    "val_acc": val_acc,
                    "val_macro_f1": val_f1,
                    "params": json.dumps(cfg),
                })

            # ------------------------------------------------------------------
            # 2. LORA FINE-TUNING SWEEP
            # ------------------------------------------------------------------
            for cfg in LORA_CONFIGS:
                print(f"\n--- [LoRA] {model_name} | {cfg['name']} ---")
                ckpt_dir = output_dir / "checkpoints" / model_slug / cfg["name"]
                lora_model, _ = train_lora_classifier(
                    model_name=model_name,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    num_classes=num_classes,
                    epochs=cfg["epochs"],
                    lr=cfg["lr"],
                    head_lr=cfg["head_lr"],
                    weight_decay=cfg["weight_decay"],
                    r=cfg["r"],
                    lora_alpha=cfg["lora_alpha"],
                    lora_dropout=cfg["lora_dropout"],
                    save_dir=ckpt_dir,
                    device=device,
                )
                val_acc, val_f1 = evaluate_module_metrics(
                    lora_model,
                    val_loader,
                    device=device,
                    num_classes=num_classes,
                    use_cached_backbone=False,
                )
                print(f"Result [{cfg['name']}] -> Val Acc: {val_acc:.4f} | Val Macro F1: {val_f1:.4f}")
                all_records.append({
                    "model": model_name,
                    "paradigm": "lora",
                    "config": cfg["name"],
                    "val_acc": val_acc,
                    "val_macro_f1": val_f1,
                    "params": json.dumps(cfg),
                })

            # ------------------------------------------------------------------
            # 3. FEW-SHOT SWEEP (Extract cached embeddings once per backbone)
            # ------------------------------------------------------------------
            backbone, _, _ = load_backbone(model_name=model_name)
            backbone = backbone.to(device)
            train_emb, train_lbl = extract_embeddings(backbone, train_eval_loader, device)
            val_emb, val_lbl = extract_embeddings(backbone, val_loader, device)
            del backbone
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            train_fs_dataset = EmbeddingDataset(train_emb, train_lbl)
            val_fs_dataset = EmbeddingDataset(val_emb, val_lbl)

            for cfg in FEW_SHOT_CONFIGS:
                print(f"\n--- [Few-Shot] {model_name} | {cfg['name']} ---")
                proj_head = None
                if cfg.get("train_head", False):
                    proj_head, _ = train_few_shot_episodes(
                        train_embeddings=train_emb,
                        train_labels=train_lbl,
                        episode_sampler_factory=lambda c=cfg: EpisodeSampler(
                            dataset=train_fs_dataset,
                            n_way=c["n_way"],
                            k_shot=c["k_shot"],
                            n_query=c["q_query"],
                            num_episodes=c["num_episodes"],
                            seed=seed,
                        ),
                        gather_episode_fn=gather_episode_tensors,
                        epochs=cfg.get("head_epochs", 15),
                        lr=cfg.get("head_lr", 1e-3),
                        metric=cfg["metric"],
                        normalize=cfg["normalize"],
                        device=device,
                    )

                eval_sampler = EpisodeSampler(
                    dataset=val_fs_dataset,
                    n_way=cfg["n_way"],
                    k_shot=cfg["k_shot"],
                    n_query=cfg["q_query"],
                    num_episodes=cfg["num_episodes"],
                    seed=seed,
                )
                fs_acc, fs_f1, ci95 = evaluate_few_shot_acc_and_f1(
                    embeddings=val_emb,
                    labels=val_lbl,
                    episode_sampler=eval_sampler,
                    metric=cfg["metric"],
                    normalize=cfg["normalize"],
                    proj_head=proj_head,
                    device=device,
                )
                print(
                    f"Result [{cfg['name']}] -> "
                    f"Val Acc: {fs_acc:.4f} (+/- {ci95:.4f}) | Val Macro F1: {fs_f1:.4f}"
                )
                all_records.append({
                    "model": model_name,
                    "paradigm": "few_shot",
                    "config": cfg["name"],
                    "val_acc": fs_acc,
                    "val_macro_f1": fs_f1,
                    "ci95": ci95,
                    "params": json.dumps(cfg),
                })

        except Exception as exc:
            print(f"[ERROR] Backbone {model_name} failed: {exc}")
            all_records.append({
                "model": model_name,
                "paradigm": "error",
                "config": "all",
                "error": str(exc),
            })

        save_results(all_records, output_dir)

    print("\n" + "=" * 80)
    print(f"Benchmark complete. Results saved to: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()