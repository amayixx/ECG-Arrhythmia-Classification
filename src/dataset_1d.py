"""In-memory 1D ECG beat dataset — no PNG cache required.

Unlike the scalogram approach (which caches CWT images as PNGs on disk and uses
torchvision.ImageFolder), this dataset operates entirely in memory: raw beat
windows are extracted on-the-fly from the signals dict and returned as
(signal_tensor, rr_tensor, label) 3-tuples compatible with the existing
train_model / evaluate functions in src/train.py.

Setup time: seconds instead of hours.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler, random_split

from preprocessing import extract_beat_windows
from scalogram import compute_rr_features

WINDOW_LEN = 250   # samples_before=90 + samples_after=160 (extract_beat_windows defaults)
_RR_DIM    = 4


def _build_rr_lookup(beats: pd.DataFrame, fs: float) -> dict[tuple[int, int], np.ndarray]:
    rr_df = compute_rr_features(beats, fs)
    cols = ['pre_rr_local', 'pre_rr_global', 'post_rr_local', 'post_rr_global']
    lookup: dict[tuple[int, int], np.ndarray] = {}
    for row in rr_df.itertuples(index=False):
        lookup[(int(row.record), int(row.sample_idx))] = np.array(
            [getattr(row, c) for c in cols], dtype=np.float32
        )
    return lookup


def _extract_window(signals: dict[int, np.ndarray], record: int,
                    sample_idx: int) -> np.ndarray:
    signal = signals[record]
    window = extract_beat_windows(signal, np.array([sample_idx]))[0]
    window = window.astype(np.float32)
    std = window.std()
    return (window - window.mean()) / (std if std > 1e-6 else 1.0)


class BeatDataset1D(Dataset):
    """Beat-level 1D ECG dataset.

    Parameters
    ----------
    beats : DataFrame with columns [record, sample_idx, aami_label]
    signals : dict mapping record_id → raw ECG signal array
    fs : sampling frequency (Hz)
    class_remap : {aami_label: new_label}.  Beats whose label is absent are excluded.
    rr_lookup : pre-computed {(record, sample_idx): np.ndarray(4,)} — built by
                _build_rr_lookup; if None, RR features are all zeros.
    """

    def __init__(self,
                 beats: pd.DataFrame,
                 signals: dict[int, np.ndarray],
                 class_remap: dict[str, str],
                 rr_lookup: dict[tuple[int, int], np.ndarray] | None = None):

        self._signals   = signals
        self._rr_lookup = rr_lookup or {}

        new_class_names = sorted(set(class_remap.values()))
        self.classes    = new_class_names
        cls_to_idx      = {c: i for i, c in enumerate(new_class_names)}

        self._rows: list   = []
        self.targets: list[int] = []

        for row in beats.itertuples(index=False):
            new_label = class_remap.get(row.aami_label)
            if new_label is None:
                continue
            self._rows.append(row)
            self.targets.append(cls_to_idx[new_label])

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx: int):
        row    = self._rows[idx]
        window = _extract_window(self._signals, int(row.record), int(row.sample_idx))

        sig_tensor = torch.from_numpy(window).unsqueeze(0)   # (1, WINDOW_LEN)

        key = (int(row.record), int(row.sample_idx))
        rr  = self._rr_lookup.get(key, np.zeros(_RR_DIM, dtype=np.float32))

        return sig_tensor, torch.from_numpy(rr), self.targets[idx]


def _make_sampler(targets: np.ndarray) -> WeightedRandomSampler:
    counts  = np.bincount(targets)
    weights = (1.0 / counts)[targets]
    return WeightedRandomSampler(weights.tolist(), len(weights), replacement=True)


def _get_targets(dataset: Dataset) -> np.ndarray:
    if hasattr(dataset, 'targets'):
        return np.asarray(dataset.targets)
    if hasattr(dataset, 'dataset') and hasattr(dataset, 'indices'):
        return np.asarray(dataset.dataset.targets)[dataset.indices]
    raise TypeError(f"Cannot extract targets from {type(dataset)}")


def build_train_val_loaders_1d(
        beats: pd.DataFrame,
        signals: dict[int, np.ndarray],
        fs: float,
        class_remap: dict[str, str],
        batch_size: int = 128,
        val_fraction: float = 0.2,
        seed: int = 42,
        oversample: bool = True,
) -> tuple[DataLoader, DataLoader, list[str]]:
    """Build train and validation loaders from DS1 beats.

    Returns (train_loader, val_loader, class_names).
    """
    rr_lookup = _build_rr_lookup(beats, fs)
    dataset   = BeatDataset1D(beats, signals, class_remap, rr_lookup=rr_lookup)

    n_val   = int(len(dataset) * val_fraction)
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(seed),
    )

    if oversample:
        tgts         = _get_targets(train_set)
        train_loader = DataLoader(train_set, batch_size=batch_size,
                                  sampler=_make_sampler(tgts))
    else:
        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)

    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, dataset.classes


def build_test_loader_1d(
        beats: pd.DataFrame,
        signals: dict[int, np.ndarray],
        fs: float,
        class_remap: dict[str, str],
        batch_size: int = 128,
) -> tuple[DataLoader, list[str]]:
    """Build test loader from DS2 beats.

    Returns (test_loader, class_names).
    """
    rr_lookup  = _build_rr_lookup(beats, fs)
    dataset    = BeatDataset1D(beats, signals, class_remap, rr_lookup=rr_lookup)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False), dataset.classes
