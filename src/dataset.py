"""DataLoaders for the cached AAMI scalogram dataset.

The cache produced by scalogram.build_scalogram_cache (out_dir/<aami_label>/*.png)
is already in torchvision's ImageFolder layout, so we reuse it directly instead
of writing a custom Dataset.
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_image_folder(cache_dir: str | Path, image_size: int = 224) -> datasets.ImageFolder:
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return datasets.ImageFolder(str(cache_dir), transform=transform)


def build_train_val_loaders(cache_dir: str | Path, batch_size: int = 32,
                            val_fraction: float = 0.2, image_size: int = 224,
                            seed: int = 42) -> tuple[DataLoader, DataLoader, list[str]]:
    dataset = build_image_folder(cache_dir, image_size=image_size)

    n_val = int(len(dataset) * val_fraction)
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(
        dataset, [n_train, n_val], generator=torch.Generator().manual_seed(seed)
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, dataset.classes


def build_test_loader(cache_dir: str | Path, batch_size: int = 32,
                      image_size: int = 224) -> tuple[DataLoader, list[str]]:
    dataset = build_image_folder(cache_dir, image_size=image_size)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False), dataset.classes
