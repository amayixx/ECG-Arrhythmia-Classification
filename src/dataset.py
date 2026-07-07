"""DataLoaders for the cached AAMI scalogram dataset.

The cache produced by scalogram.build_scalogram_cache (out_dir/<aami_label>/*.png)
is already in torchvision's ImageFolder layout, so we reuse it directly instead
of writing a custom Dataset.
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, random_split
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


class _RemappedDataset(Dataset):
    """Wraps an ImageFolder, remapping and optionally filtering class labels.

    ``class_remap``: {old_class_name: new_class_name}. Classes whose old name
    is absent from the map are excluded from the dataset entirely — useful for
    dropping under-represented classes (e.g. F and Q) from the 3-class stage
    without having to rebuild the scalogram cache.
    """

    def __init__(self, folder: datasets.ImageFolder, class_remap: dict[str, str]):
        self._folder = folder
        new_class_names = sorted(set(class_remap.values()))
        self.classes = new_class_names
        new_class_to_idx = {c: i for i, c in enumerate(new_class_names)}

        old_to_new: dict[int, int] = {}
        for old_name, old_idx in folder.class_to_idx.items():
            new_name = class_remap.get(old_name)
            if new_name is not None:
                old_to_new[old_idx] = new_class_to_idx[new_name]

        self._indices = [i for i, (_, c) in enumerate(folder.samples) if c in old_to_new]
        self._new_targets = [old_to_new[folder.samples[i][1]] for i in self._indices]
        self.targets = self._new_targets  # needed by compute_class_weights

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int):
        img, _ = self._folder[self._indices[idx]]
        return img, self._new_targets[idx]


def build_train_val_loaders(cache_dir: str | Path, batch_size: int = 32,
                            val_fraction: float = 0.2, image_size: int = 224,
                            seed: int = 42,
                            class_remap: dict[str, str] | None = None,
                            ) -> tuple[DataLoader, DataLoader, list[str]]:
    folder = build_image_folder(cache_dir, image_size=image_size)
    dataset: Dataset = _RemappedDataset(folder, class_remap) if class_remap else folder

    n_val = int(len(dataset) * val_fraction)
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(
        dataset, [n_train, n_val], generator=torch.Generator().manual_seed(seed)
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, dataset.classes


def build_test_loader(cache_dir: str | Path, batch_size: int = 32,
                      image_size: int = 224,
                      class_remap: dict[str, str] | None = None,
                      ) -> tuple[DataLoader, list[str]]:
    folder = build_image_folder(cache_dir, image_size=image_size)
    dataset: Dataset = _RemappedDataset(folder, class_remap) if class_remap else folder
    return DataLoader(dataset, batch_size=batch_size, shuffle=False), dataset.classes
