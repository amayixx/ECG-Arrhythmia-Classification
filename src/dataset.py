"""DataLoaders for the cached AAMI scalogram dataset.

The cache produced by scalogram.build_scalogram_cache (out_dir/<aami_label>/*.png)
is already in torchvision's ImageFolder layout, so we reuse it directly instead
of writing a custom Dataset.

Each sample now returns a 3-tuple (image, rr_features, label) where rr_features
is a float32 tensor of shape (4,) containing the normalised pre/post RR-interval
ratios saved by scalogram.save_rr_features.  If no rr_features.csv is present the
tensor is all-zeros (backward-compatible with the plain ResNet18 head).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler, random_split
from torchvision import datasets, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

_RR_DIM = 4  # pre_rr_local, pre_rr_global, post_rr_local, post_rr_global


def build_image_folder(cache_dir: str | Path, image_size: int = 224) -> datasets.ImageFolder:
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return datasets.ImageFolder(str(cache_dir), transform=transform)


def _load_rr_lookup(cache_dir: Path) -> dict[tuple[int, int], np.ndarray]:
    """Load rr_features.csv → dict keyed by (record, sample_idx)."""
    csv_path = cache_dir / 'rr_features.csv'
    if not csv_path.exists():
        return {}
    df = pd.read_csv(csv_path)
    lookup: dict[tuple[int, int], np.ndarray] = {}
    cols = ['pre_rr_local', 'pre_rr_global', 'post_rr_local', 'post_rr_global']
    for row in df.itertuples(index=False):
        key = (int(row.record), int(row.sample_idx))
        lookup[key] = np.array([getattr(row, c) for c in cols], dtype=np.float32)
    return lookup


def _parse_rr_key(path: str) -> tuple[int, int]:
    """Extract (record, sample_idx) from a PNG path like …/N/100_12345.png."""
    stem = Path(path).stem          # "100_12345"
    record, sample_idx = stem.split('_', 1)
    return int(record), int(sample_idx)


def _get_targets(dataset: Dataset) -> np.ndarray:
    if hasattr(dataset, 'targets'):
        return np.asarray(dataset.targets)
    if hasattr(dataset, 'dataset') and hasattr(dataset, 'indices'):   # torch Subset
        return np.asarray(dataset.dataset.targets)[dataset.indices]
    raise TypeError(f"Cannot extract targets from {type(dataset)}")


class _RemappedDataset(Dataset):
    """Wraps an ImageFolder, remapping/filtering class labels and attaching RR features.

    ``class_remap``: {old_class_name: new_class_name}. Classes absent from the
    map are excluded from the dataset — useful for dropping under-represented
    classes (e.g. F and Q) from the 3-class stage without rebuilding the cache.

    Each sample is a 3-tuple ``(image_tensor, rr_tensor, label_int)``.
    ``rr_tensor`` is shape (4,) float32; all-zeros when no rr_features.csv exists.
    """

    def __init__(self, folder: datasets.ImageFolder,
                 class_remap: dict[str, str],
                 rr_lookup: dict[tuple[int, int], np.ndarray] | None = None):
        self._folder = folder
        self._rr_lookup = rr_lookup or {}

        new_class_names = sorted(set(class_remap.values()))
        self.classes = new_class_names
        new_class_to_idx = {c: i for i, c in enumerate(new_class_names)}

        old_to_new: dict[int, int] = {}
        for old_name, old_idx in folder.class_to_idx.items():
            new_name = class_remap.get(old_name)
            if new_name is not None:
                old_to_new[old_idx] = new_class_to_idx[new_name]

        self._indices    = [i for i, (_, c) in enumerate(folder.samples) if c in old_to_new]
        self._new_targets = [old_to_new[folder.samples[i][1]] for i in self._indices]
        self.targets = self._new_targets   # needed by _get_targets / WeightedRandomSampler

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int):
        orig_idx = self._indices[idx]
        img, _   = self._folder[orig_idx]
        path     = self._folder.samples[orig_idx][0]

        key = _parse_rr_key(path)
        rr  = self._rr_lookup.get(key, np.zeros(_RR_DIM, dtype=np.float32))

        return img, torch.tensor(rr), self._new_targets[idx]


def _make_sampler(dataset: Dataset) -> WeightedRandomSampler:
    """Weighted sampler that oversamples minority classes to balance each batch."""
    targets = _get_targets(dataset)
    counts  = np.bincount(targets)
    weights = (1.0 / counts)[targets]
    return WeightedRandomSampler(weights.tolist(), len(weights), replacement=True)


def build_train_val_loaders(cache_dir: str | Path, batch_size: int = 32,
                            val_fraction: float = 0.2, image_size: int = 224,
                            seed: int = 42,
                            class_remap: dict[str, str] | None = None,
                            oversample: bool = True,
                            ) -> tuple[DataLoader, DataLoader, list[str]]:
    cache_dir = Path(cache_dir)
    folder    = build_image_folder(cache_dir, image_size=image_size)
    rr_lookup = _load_rr_lookup(cache_dir)

    # Always route through _RemappedDataset (identity map when no remap given)
    effective_remap = class_remap if class_remap else {c: c for c in folder.classes}
    dataset = _RemappedDataset(folder, effective_remap, rr_lookup=rr_lookup)

    n_val   = int(len(dataset) * val_fraction)
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(seed),
    )

    sampler      = _make_sampler(train_set) if oversample else None
    train_loader = DataLoader(train_set, batch_size=batch_size,
                              sampler=sampler, shuffle=(sampler is None))
    val_loader   = DataLoader(val_set,   batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, dataset.classes


def build_test_loader(cache_dir: str | Path, batch_size: int = 32,
                      image_size: int = 224,
                      class_remap: dict[str, str] | None = None,
                      ) -> tuple[DataLoader, list[str]]:
    cache_dir = Path(cache_dir)
    folder    = build_image_folder(cache_dir, image_size=image_size)
    rr_lookup = _load_rr_lookup(cache_dir)

    effective_remap = class_remap if class_remap else {c: c for c in folder.classes}
    dataset = _RemappedDataset(folder, effective_remap, rr_lookup=rr_lookup)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False), dataset.classes
