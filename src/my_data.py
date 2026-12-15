import os
import pandas as pd
from torchvision.io import decode_image
import torch 
from torch.utils.data import Dataset
from PIL import Image 
from torchvision import transforms


# TYPES:
#   Episode(support_indices, query_indices, class_indices)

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


# build_transforms(image_size, mean, std, augment_train, horizontal_flip, already_sized):
#   If already_sized:
#     Skip Resize/RandomResizedCrop; optionally apply mild flip if augment_train & horizontal_flip
#     Convert to tensor and normalize only if needed by your saved image format
#   Else:
#     Use Resize / RandomResizedCrop + ToTensor + Normalize

def build_transforms(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), augment_train=False, horizontal_flip=True):
    # get mean and std from ViT image processor
    train_steps = []
    if augment_train and horizontal_flip:
        train_steps.append(transforms.RandomHorizontalFlip())
    train_steps.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    return transforms.Compose(train_steps), eval_transform

# build_dataloaders(splits_dir, image_dir, seed, batch_size, eval_batch_size, num_workers, ...):
#   Locate <splits_dir>/train_seed{seed}.csv, val_seed{seed}.csv, and optional test_seed{seed}.csv
#   Build shared class_to_idx across splits and construct CsvImageDataset per split
#   Wrap each split in a DataLoader (shuffle=True for train, shuffle=False for val/test)
#   Return {"loaders": ..., "class_to_idx": ..., "num_classes": ...}

def build_dataloaders():
    pass

# EpisodeSampler(dataset_or_labels, n_way, k_shot, n_query, num_episodes, seed):
#   Same structure as before (groups indices by class, samples disjoint support + query per episode)

class EpisodeSampler(Sampler):
    def __init__(self):
        pass

# gather_episode_tensors(embeddings, labels, episode):
#   Same structure as before (slices cached embeddings and remaps episode labels to 0 .. n_way - 1)