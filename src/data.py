from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import random
from typing import Iterator

import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import datasets, transforms


DEFAULT_IMAGE_SIZE = 224
DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class Episode:
    """Indices into the underlying dataset for one N-way K-shot episode."""
    support_indices: list[int]
    query_indices: list[int]
    class_indices: list[int]


def build_transforms(
    image_size: int = DEFAULT_IMAGE_SIZE,
    mean: tuple[float, float, float] = DEFAULT_MEAN,
    std: tuple[float, float, float] = DEFAULT_STD,
    augment_train: bool = True,
    horizontal_flip: bool = True,
) -> tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, eval_transform) matched to ViT input expectations."""
    train_steps: list = []
    if augment_train:
        train_steps.append(
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.8, 1.0),
                interpolation=transforms.InterpolationMode.BICUBIC,
            )
        )
        if horizontal_flip:
            train_steps.append(transforms.RandomHorizontalFlip())
    else:
        train_steps.append(
            transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
            )
        )

    train_steps.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(
            (image_size, image_size),
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    return transforms.Compose(train_steps), eval_transform


def _remap_image_folder(folder: datasets.ImageFolder, target_class_to_idx: dict[str, int]) -> None:
    """Remap an ImageFolder's samples and targets to a shared class_to_idx mapping."""
    idx_to_class = {v: k for k, v in folder.class_to_idx.items()}
    remapped_samples: list[tuple[str, int]] = []
    for path, old_idx in folder.samples:
        class_name = idx_to_class[old_idx]
        if class_name not in target_class_to_idx:
            raise ValueError(
                f"Class '{class_name}' found in split '{folder.root}' is missing from reference "
                f"class_to_idx: {sorted(target_class_to_idx.keys())}"
            )
        remapped_samples.append((path, target_class_to_idx[class_name]))

    folder.samples = remapped_samples
    folder.imgs = remapped_samples
    folder.targets = [label for _, label in remapped_samples]
    folder.class_to_idx = dict(target_class_to_idx)
    folder.classes = [k for k, _ in sorted(target_class_to_idx.items(), key=lambda kv: kv[1])]


def _extract_labels(dataset: Dataset) -> list[int]:
    """Extract integer class labels from a Dataset or subset wrapper."""
    if isinstance(dataset, torch.utils.data.Subset):
        parent_labels = _extract_labels(dataset.dataset)
        return [parent_labels[i] for i in dataset.indices]
    if hasattr(dataset, "targets"):
        return [int(t) for t in dataset.targets]
    if hasattr(dataset, "labels"):
        return [int(label) for label in dataset.labels]

    labels: list[int] = []
    for idx in range(len(dataset)):
        item = dataset[idx]
        raw_label = item["label"] if isinstance(item, dict) else item[1]
        labels.append(int(raw_label.item() if torch.is_tensor(raw_label) else raw_label))
    return labels


def build_dataloaders(
    data_dir: str | Path,
    batch_size: int = 32,
    eval_batch_size: int | None = None,
    num_workers: int = 2,
    image_size: int = DEFAULT_IMAGE_SIZE,
    mean: tuple[float, float, float] = DEFAULT_MEAN,
    std: tuple[float, float, float] = DEFAULT_STD,
    augment_train: bool = True,
    horizontal_flip: bool = True,
    pin_memory: bool | None = None,
) -> dict[str, object]:
    """Build train, val, and optional test DataLoaders from an ImageFolder layout.

    Expects `<data_dir>/train` and `<data_dir>/val` (and optionally `<data_dir>/test`).
    Returns a dictionary containing `loaders`, `class_to_idx`, and `num_classes`.
    """
    root = Path(data_dir)
    train_dir = root / "train"
    val_dir = root / "val"
    test_dir = root / "test"

    if not train_dir.is_dir() or not val_dir.is_dir():
        raise FileNotFoundError(
            f"Expected 'train' and 'val' subdirectories under '{root}'. "
            f"Found: train={train_dir.is_dir()}, val={val_dir.is_dir()}"
        )

    train_tf, eval_tf = build_transforms(
        image_size=image_size,
        mean=mean,
        std=std,
        augment_train=augment_train,
        horizontal_flip=horizontal_flip,
    )

    train_ds = datasets.ImageFolder(root=train_dir, transform=train_tf)
    class_to_idx = dict(train_ds.class_to_idx)
    _remap_image_folder(train_ds, class_to_idx)

    val_ds = datasets.ImageFolder(root=val_dir, transform=eval_tf)
    _remap_image_folder(val_ds, class_to_idx)

    use_pin_memory = torch.cuda.is_available() if pin_memory is None else pin_memory
    eval_bs = eval_batch_size if eval_batch_size is not None else batch_size

    loaders: dict[str, DataLoader] = {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=use_pin_memory,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=eval_bs,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=use_pin_memory,
        ),
    }

    if test_dir.is_dir():
        test_ds = datasets.ImageFolder(root=test_dir, transform=eval_tf)
        _remap_image_folder(test_ds, class_to_idx)
        loaders["test"] = DataLoader(
            test_ds,
            batch_size=eval_bs,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=use_pin_memory,
        )

    return {
        "loaders": loaders,
        "class_to_idx": class_to_idx,
        "num_classes": len(class_to_idx),
    }


class EpisodeSampler(Sampler[Episode]):
    """Yields N-way K-shot episodes with disjoint support and query sample indices.

    Each episode draws `n_way` classes and `k_shot + n_query` samples per class
    without replacement within that episode.
    """

    def __init__(
        self,
        dataset_or_labels: Dataset | list[int] | torch.Tensor,
        n_way: int = 5,
        k_shot: int = 5,
        n_query: int = 15,
        num_episodes: int = 600,
        seed: int = 42,
    ) -> None:
        if n_way <= 0 or k_shot <= 0 or n_query <= 0 or num_episodes <= 0:
            raise ValueError("n_way, k_shot, n_query, and num_episodes must all be positive.")

        if isinstance(dataset_or_labels, Dataset):
            labels = _extract_labels(dataset_or_labels)
        elif torch.is_tensor(dataset_or_labels):
            labels = [int(x) for x in dataset_or_labels.tolist()]
        else:
            labels = [int(x) for x in dataset_or_labels]

        class_to_indices: dict[int, list[int]] = defaultdict(list)
        for idx, label in enumerate(labels):
            class_to_indices[label].append(idx)

        needed_per_class = k_shot + n_query
        eligible_classes = sorted(
            cls_idx for cls_idx, idxs in class_to_indices.items() if len(idxs) >= needed_per_class
        )

        if len(eligible_classes) < n_way:
            raise ValueError(
                f"Need at least {n_way} classes with >= {needed_per_class} samples each "
                f"(k_shot + n_query), but only {len(eligible_classes)} classes qualify."
            )

        self.class_to_indices = {cls_idx: class_to_indices[cls_idx] for cls_idx in eligible_classes}
        self.eligible_classes = eligible_classes
        self.n_way = n_way
        self.k_shot = k_shot
        self.n_query = n_query
        self.num_episodes = num_episodes
        self.seed = seed

    def __len__(self) -> int:
        return self.num_episodes

    def __iter__(self) -> Iterator[Episode]:
        rng = random.Random(self.seed)
        per_class = self.k_shot + self.n_query

        for _ in range(self.num_episodes):
            sampled_classes = sorted(rng.sample(self.eligible_classes, self.n_way))
            support_indices: list[int] = []
            query_indices: list[int] = []

            for cls_idx in sampled_classes:
                chosen = rng.sample(self.class_to_indices[cls_idx], per_class)
                support_indices.extend(chosen[: self.k_shot])
                query_indices.extend(chosen[self.k_shot :])

            yield Episode(
                support_indices=support_indices,
                query_indices=query_indices,
                class_indices=sampled_classes,
            )


def gather_episode_tensors(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    episode: Episode,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice pre-extracted embeddings/labels into episode support and query sets.

    Maps original class labels into contiguous episode indices `0 .. n_way - 1`.
    """
    label_to_episode_idx = {cls_idx: i for i, cls_idx in enumerate(episode.class_indices)}

    sup_idx = torch.tensor(episode.support_indices, dtype=torch.long)
    qry_idx = torch.tensor(episode.query_indices, dtype=torch.long)

    support_x = embeddings[sup_idx]
    support_y = torch.tensor(
        [label_to_episode_idx[int(labels[i].item())] for i in episode.support_indices],
        dtype=torch.long,
    )

    query_x = embeddings[qry_idx]
    query_y = torch.tensor(
        [label_to_episode_idx[int(labels[i].item())] for i in episode.query_indices],
        dtype=torch.long,
    )

    return support_x, support_y, query_x, query_y