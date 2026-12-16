from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from backbone import load_backbone
from my_data import CSVImageDataset, build_transforms
from my_models import encode_features, extract_embeddings
from train import LinearProbeClassifier, train_linear_probe

MODELS_TO_TEST = [
    "google/vit-base-patch16-224",
    "owkin/phikon-v2",
    "openai/clip-vit-base-patch16",
    "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
]


def compute_accuracy_and_macro_f1(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = 5,
) -> tuple[float, float]:
    """Computes top-1 accuracy and unweighted macro F1 score across `num_classes`."""
    preds = preds.detach().cpu().long()
    targets = targets.detach().cpu().long()

    accuracy = (preds == targets).float().mean().item()

    f1_per_class = []
    for c in range(num_classes):
        tp = ((preds == c) & (targets == c)).sum().item()
        fp = ((preds == c) & (targets != c)).sum().item()
        fn = ((preds != c) & (targets == c)).sum().item()

        denom = 2 * tp + fp + fn
        f1_c = (2.0 * tp / denom) if denom > 0 else 0.0
        f1_per_class.append(f1_c)

    macro_f1 = sum(f1_per_class) / max(num_classes, 1)
    return accuracy, macro_f1


@torch.no_grad()
def evaluate_linear_probe_metrics(
    probe_model: LinearProbeClassifier,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int = 5,
    use_cached_embeddings: bool = True,
) -> tuple[float, float]:
    """Evaluates a trained `LinearProbeClassifier` and returns `(accuracy, macro_f1)`."""
    probe_model.eval()
    all_preds = []
    all_targets = []

    if use_cached_embeddings:
        feats, targets = extract_embeddings(probe_model.backbone, dataloader, device)
        logits = probe_model.head(feats.to(device))
        all_preds.append(logits.argmax(dim=-1).cpu())
        all_targets.append(targets.long().cpu())
    else:
        for images, labels in dataloader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, dtype=torch.long, non_blocking=True)
            feats = encode_features(probe_model.backbone, images)
            logits = probe_model.head(feats)
            all_preds.append(logits.argmax(dim=-1).cpu())
            all_targets.append(labels.cpu())

    preds_cat = torch.cat(all_preds, dim=0)
    targets_cat = torch.cat(all_targets, dim=0)
    return compute_accuracy_and_macro_f1(preds_cat, targets_cat, num_classes=num_classes)


def make_loaders_for_model(
    model_name: str,
    train_csv: str | Path,
    val_csv: str | Path,
    img_dir: str | Path,
    batch_size: int = 32,
    num_workers: int = 4,
) -> tuple[DataLoader, DataLoader]:
    """Builds train and validation DataLoaders using the model's expected preprocessing."""
    _, processor_or_preprocess, _ = load_backbone(model_name=model_name)

    train_transform = build_transforms(processor_or_preprocess, is_train=True)
    val_transform = build_transforms(processor_or_preprocess, is_train=False)

    # Adjust keyword arguments if your `CSVImageDataset.__init__` uses different names
    # (for example `csv_path` / `root_dir` instead of `csv_file` / `img_dir`).
    train_dataset = CSVImageDataset(train_csv, img_dir, transform=train_transform, path_col='relpath', label_col='y')
    val_dataset = CSVImageDataset(val_csv, img_dir, transform=val_transform, path_col='relpath', label_col='y')

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,  # False aligns cleanly with cached embedding extraction
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader


def main():
    train_csv = "/home/jupyter-lucyco7/cancer_detection_CS674/src/data/sipakmed/train_seed0_processed.csv"
    val_csv = "/home/jupyter-lucyco7/cancer_detection_CS674/src/data/sipakmed/val_seed0_processed.csv"
    img_dir = "data/sipakmed/processed_224"

    num_classes = 5
    epochs = 25
    lr = 1e-3
    weight_decay = 1e-4
    batch_size = 32
    num_workers = 4
    use_cached_embeddings = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running linear probing smoke/benchmark suite on device: {device}\n")

    results = []

    for model_name in MODELS_TO_TEST:
        print("=" * 72)
        print(f"Testing linear probe on: {model_name}")
        print("=" * 72)

        try:
            train_loader, val_loader = make_loaders_for_model(
                model_name=model_name,
                train_csv=train_csv,
                val_csv=val_csv,
                img_dir=img_dir,
                batch_size=batch_size,
                num_workers=num_workers,
            )

            probe_model, _ = train_linear_probe(
                model_name=model_name,
                train_loader=train_loader,
                val_loader=val_loader,
                num_classes=num_classes,
                epochs=epochs,
                lr=lr,
                weight_decay=weight_decay,
                use_cached_embeddings=use_cached_embeddings,
                device=device,
            )

            train_acc, train_f1 = evaluate_linear_probe_metrics(
                probe_model=probe_model,
                dataloader=train_loader,
                device=device,
                num_classes=num_classes,
                use_cached_embeddings=use_cached_embeddings,
            )
            val_acc, val_f1 = evaluate_linear_probe_metrics(
                probe_model=probe_model,
                dataloader=val_loader,
                device=device,
                num_classes=num_classes,
                use_cached_embeddings=use_cached_embeddings,
            )

            print(
                f"Summary [{model_name}] -> "
                f"Train Acc: {train_acc:.4f}, Train F1: {train_f1:.4f} | "
                f"Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}\n"
            )

            results.append({
                "model": model_name,
                "status": "OK",
                "train_acc": train_acc,
                "train_f1": train_f1,
                "val_acc": val_acc,
                "val_f1": val_f1,
            })

        except Exception as exc:
            print(f"[ERROR] Failed on {model_name}: {exc}\n")
            results.append({
                "model": model_name,
                "status": f"FAIL: {exc}",
                "train_acc": float("nan"),
                "train_f1": float("nan"),
                "val_acc": float("nan"),
                "val_f1": float("nan"),
            })

    print("\n" + "=" * 72)
    print("FINAL LINEAR PROBING SUMMARY")
    print("=" * 72)
    for row in results:
        if row["status"] == "OK":
            print(
                f"{row['model']:<52} | "
                f"Val Acc: {row['val_acc']:.4f} | Val F1: {row['val_f1']:.4f}"
            )
        else:
            print(f"{row['model']:<52} | {row['status']}")


if __name__ == "__main__":
    main()