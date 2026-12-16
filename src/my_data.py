import os
import random
from dataclasses import dataclass

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from torchvision import transforms


# TYPES:
#   Episode(support_indices, query_indices, class_indices)

@dataclass
class Episode:
    support_indices: list[int]
    query_indices: list[int]
    class_indices: list[int]

# CsvImageDataset(csv_path, image_root, transform, path_col, label_col, class_to_idx):
#   Read rows from csv_path
#   Resolve each image path against image_root (and fallback locations if needed)
#   Convert string or int labels using class_to_idx
#   __getitem__(idx):
#     Load image, apply transform (if any), return (tensor, int_label)

class CSVImageDataset(Dataset):
    def __init__(self, img_csv, img_dir, path_col, label_col, transform=None, target_transform=None):
        self.img_csv = pd.read_csv(img_csv)
        self.img_labels = self.img_csv[label_col]
        self.img_paths = self.img_csv[path_col]
        self.img_dir = img_dir
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_paths.iloc[idx])
        img = Image.open(img_path).convert("RGB")
        label = int(self.img_labels.iloc[idx])
        if self.transform:
            img = self.transform(img)
        if self.target_transform:
            label = self.target_transform(label)
        return img, label


def get_norm_stats(processor_or_preprocess) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """
    Extracts `(mean, std)` normalization tuples from either:
    - a Hugging Face image processor (`image_mean`, `image_std`), or
    - an OpenCLIP transform pipeline (`transforms.Normalize` inside `.transforms`).
    """
    if hasattr(processor_or_preprocess, "image_mean") and hasattr(processor_or_preprocess, "image_std"):
        mean = tuple(processor_or_preprocess.image_mean)
        std = tuple(processor_or_preprocess.image_std)
        return mean, std

    if hasattr(processor_or_preprocess, "transforms"):
        for t in processor_or_preprocess.transforms:
            if isinstance(t, transforms.Normalize):
                mean = tuple(float(x) for x in t.mean)
                std = tuple(float(x) for x in t.std)
                return mean, std

    raise ValueError(
        f"Could not extract (mean, std) from processor/preprocess object: {type(processor_or_preprocess)}"
    )


def build_transforms(
    processor_or_preprocess,
    is_train: bool = False,
    image_size: int = 224,
    use_native_eval_preprocess: bool = True,
):
    """
    Builds a `torchvision.transforms.Compose` pipeline aligned with `load_backbone`.

    For evaluation (`is_train=False`), if `processor_or_preprocess` is already a
    callable `torchvision` transform (such as OpenCLIP's `preprocess_val`) and
    `use_native_eval_preprocess=True`, it can be returned directly.
    For training (`is_train=True`), applies optional light flips/rotations suitable
    for cell/pathology images while preserving the backbone's exact `mean` and `std`.
    """
    if not is_train and use_native_eval_preprocess and callable(processor_or_preprocess):
        # Note: Hugging Face processors also define `__call__`, so only return directly
        # when it is a torchvision transform pipeline (`transforms.Compose`).
        if isinstance(processor_or_preprocess, transforms.Compose):
            return processor_or_preprocess

    mean, std = get_norm_stats(processor_or_preprocess)

    if is_train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


# def build_transforms(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), augment_train=False, horizontal_flip=True):
#     # get mean and std from ViT image processor
#     train_steps = []
#     if augment_train and horizontal_flip:
#         train_steps.append(transforms.RandomHorizontalFlip())
#     train_steps.extend([
#         transforms.ToTensor(),
#         transforms.Normalize(mean=mean, std=std),
#     ])

#     eval_transform = transforms.Compose([
#         transforms.ToTensor(),
#         transforms.Normalize(mean=mean, std=std),
#     ])

#     return transforms.Compose(train_steps), eval_transform


def build_dataloaders(splits_dir, image_dir, seed, path_col, label_col, batch_size, eval_batch_size, num_workers, train_transform=None, eval_transform=None):
    train_path = os.path.join(splits_dir, f"train_seed{seed}.csv")
    val_path = os.path.join(splits_dir, f"val_seed{seed}.csv")
    test_path = os.path.join(splits_dir, f"test_seed{seed}.csv")

    train_data = CSVImageDataset(train_path, image_dir, path_col, label_col, transform=train_transform)
    val_data = CSVImageDataset(val_path, image_dir, path_col, label_col, transform=eval_transform)
    test_data = CSVImageDataset(test_path, image_dir, path_col, label_col, transform=eval_transform)

    pin_memory = torch.cuda.is_available()

    train_dataloader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    val_dataloader = DataLoader(val_data, batch_size=eval_batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    test_dataloader = DataLoader(test_data, batch_size=eval_batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)

    return train_dataloader, val_dataloader, test_dataloader

# EpisodeSampler(dataset_or_labels, n_way, k_shot, n_query, num_episodes, seed):
#   Same structure as before (groups indices by class, samples disjoint support + query per episode)

class EpisodeSampler(Sampler):
    """Yields disjoint support and query sample indices from a CSVImageDataset."""

    def __init__(self, dataset, n_way: int, k_shot: int, n_query: int, num_episodes: int, seed: int = 0,
    ):
        if n_way <= 0 or k_shot <= 0 or n_query <= 0 or num_episodes <= 0:
            raise ValueError("n_way, k_shot, n_query, and num_episodes must all be positive.")

        labels = [int(x) for x in dataset.img_labels.tolist()]
        class_to_indices: dict[int, list[int]] = {}
        for idx, lbl in enumerate(labels):
            class_to_indices.setdefault(lbl, []).append(idx)

        needed_per_class = k_shot + n_query
        eligible_classes = sorted(
            cls_id for cls_id, idxs in class_to_indices.items() if len(idxs) >= needed_per_class
        )

        if len(eligible_classes) < n_way:
            raise ValueError(
                f"Need at least {n_way} classes with >= {needed_per_class} samples each, "
                f"but only {len(eligible_classes)} qualify."
            )

        self.dataset = dataset
        self.class_to_indices = class_to_indices
        self.eligible_classes = eligible_classes
        self.n_way = n_way
        self.k_shot = k_shot
        self.n_query = n_query
        self.num_episodes = num_episodes
        self.seed = seed

    def __len__(self) -> int:
        return self.num_episodes

    def __iter__(self):
        rng = random.Random(self.seed)
        per_class = self.k_shot + self.n_query

        for _ in range(self.num_episodes):
            sampled_classes = sorted(rng.sample(self.eligible_classes, self.n_way))
            support_indices: list[int] = []
            query_indices: list[int] = []

            for cls_id in sampled_classes:
                chosen = rng.sample(self.class_to_indices[cls_id], per_class)
                support_indices.extend(chosen[: self.k_shot])
                query_indices.extend(chosen[self.k_shot :])

            yield Episode(
                support_indices=support_indices,
                query_indices=query_indices,
                class_indices=sampled_classes,
            )

# gather_episode_tensors(embeddings, labels, episode):
#   Same structure as before (slices cached embeddings and remaps episode labels to 0 .. n_way - 1)

def gather_episode_tensors(
    embeddings: torch.Tensor,
    labels: torch.Tensor | list[int],
    episode,
):
    """Gather support and query embeddings and remap labels to 0 .. n_way - 1."""
    if isinstance(labels, torch.Tensor):
        label_list = [int(x) for x in labels.detach().cpu().tolist()]
    else:
        label_list = [int(x) for x in labels]

    cls_to_local = {cls_id: idx for idx, cls_id in enumerate(episode.class_indices)}

    support_x = embeddings[episode.support_indices]
    query_x = embeddings[episode.query_indices]

    support_y = torch.tensor(
        [cls_to_local[label_list[i]] for i in episode.support_indices],
        dtype=torch.long,
        device=support_x.device,
    )
    query_y = torch.tensor(
        [cls_to_local[label_list[i]] for i in episode.query_indices],
        dtype=torch.long,
        device=query_x.device,
    )

    return support_x, support_y, query_x, query_y

