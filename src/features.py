from pathlib import Path
import hashlib
import json
import torch


VALID_MODES = ("cls", "mean_patch", "mean_all")


def select_feature(tokens: torch.Tensor, mode: str = "cls") -> torch.Tensor:
    """Pool ViT sequence tokens of shape (B, N, D) into features of shape (B, D).

    Assumes index 0 is the [CLS] token and indices 1: are patch tokens.
    """
    if tokens.ndim != 3:
        raise ValueError(f"Expected 3D token tensor (B, N, D), got shape {tuple(tokens.shape)}")
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid feature mode '{mode}'. Expected one of {VALID_MODES}.")

    if mode == "cls":
        return tokens[:, 0]
    if mode == "mean_patch":
        if tokens.shape[1] < 2:
            raise ValueError("Need at least 2 tokens (CLS + patches) for 'mean_patch'.")
        return tokens[:, 1:].mean(dim=1)
    return tokens.mean(dim=1)


@torch.no_grad()
def extract_embeddings(
    backbone: torch.nn.Module,
    dataloader,
    device: torch.device | str = "cpu",
    feature_mode: str = "cls",
    normalize: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a backbone over a dataloader and return (embeddings, labels) on CPU.

    Supports dataloaders yielding either (images, labels) or dicts containing
    'pixel_values' and 'label' (or 'labels').
    """
    device = torch.device(device)
    backbone = backbone.to(device)
    was_training = backbone.training
    backbone.eval()

    all_feats: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    for batch in dataloader:
        if isinstance(batch, dict):
            inputs = batch["pixel_values"]
            targets = batch.get("labels", batch.get("label"))
        else:
            inputs, targets = batch

        inputs = inputs.to(device, non_blocking=True)
        outputs = backbone(pixel_values=inputs)
        tokens = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs
        feats = select_feature(tokens, mode=feature_mode)

        if normalize:
            feats = torch.nn.functional.normalize(feats, dim=-1)

        all_feats.append(feats.cpu())
        if targets is not None:
            all_labels.append(targets.cpu() if torch.is_tensor(targets) else torch.as_tensor(targets))

    backbone.train(was_training)

    embeddings = torch.cat(all_feats, dim=0) if all_feats else torch.empty(0)
    labels = torch.cat(all_labels, dim=0) if all_labels else torch.empty(0, dtype=torch.long)
    return embeddings, labels


def _cache_path(cache_dir: str | Path, cache_key: dict) -> Path:
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(json.dumps(cache_key, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return cache_path / f"embeddings_{digest}.pt"


def get_or_extract_embeddings(
    backbone: torch.nn.Module,
    dataloader,
    cache_dir: str | Path,
    cache_key: dict,
    device: torch.device | str = "cpu",
    feature_mode: str = "cls",
    normalize: bool = False,
    overwrite: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load cached (embeddings, labels) if present for cache_key; otherwise extract and save."""
    path = _cache_path(cache_dir, cache_key)
    if path.exists() and not overwrite:
        payload = torch.load(path, map_location="cpu")
        return payload["embeddings"], payload["labels"]

    embeddings, labels = extract_embeddings(
        backbone=backbone,
        dataloader=dataloader,
        device=device,
        feature_mode=feature_mode,
        normalize=normalize,
    )
    torch.save({"embeddings": embeddings, "labels": labels, "meta": cache_key}, path)
    return embeddings, labels