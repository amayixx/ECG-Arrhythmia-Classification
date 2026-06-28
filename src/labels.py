"""AAMI EC57 beat labeling and the de Chazal et al. inter-patient train/test split."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

from preprocessing import preprocess_ecg

# AAMI EC57 superclass mapping (de Chazal et al., 2004).
SYMBOL_TO_AAMI = {
    'N': 'N', 'L': 'N', 'R': 'N', 'e': 'N', 'j': 'N',
    'A': 'S', 'a': 'S', 'J': 'S', 'S': 'S',
    'V': 'V', 'E': 'V',
    'F': 'F',
    '/': 'Q', 'f': 'Q', 'Q': 'Q',
}

AAMI_CLASSES = ['N', 'S', 'V', 'F', 'Q']

# Standard inter-patient split (de Chazal et al., 2004). Records 102, 104, 107
# and 217 are excluded by AAMI convention (paced/poor-quality signals).
DS1_RECORDS = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124,
               201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2_RECORDS = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212,
               213, 214, 219, 221, 222, 228, 231, 232, 233, 234]


@dataclass
class BeatDataset:
    """Per-beat dataset: one row per labeled heartbeat."""
    beats: pd.DataFrame          # columns: record, sample_idx, symbol, aami_label
    signals: dict[int, np.ndarray]  # record -> preprocessed signal
    fs: float


def build_beat_dataset(raw_dir: str | Path, records: list[int], fs: float = 360.0) -> BeatDataset:
    """Build a labeled beat dataset using the expert-annotated R-peak positions.

    Annotation sample positions (``ann.sample``) are used directly as R-peak
    locations instead of re-detecting them, since MIT-BIH already provides
    cardiologist-verified beat positions for every record.
    """
    raw_dir = Path(raw_dir)
    rows = []
    signals: dict[int, np.ndarray] = {}

    for record_id in records:
        record_path = str(raw_dir / str(record_id))
        record = wfdb.rdrecord(record_path, physical=True)
        annotation = wfdb.rdann(record_path, 'atr')

        lead_names = list(record.sig_name)
        lead_idx = lead_names.index('MLII') if 'MLII' in lead_names else 0
        raw_signal = record.p_signal[:, lead_idx].astype(float)
        signals[record_id] = preprocess_ecg(raw_signal, fs=fs)

        for sample_idx, symbol in zip(annotation.sample, annotation.symbol):
            aami_label = SYMBOL_TO_AAMI.get(symbol)
            if aami_label is None:
                continue  # not a beat annotation (rhythm/quality markers, etc.)
            rows.append((record_id, int(sample_idx), symbol, aami_label))

    beats = pd.DataFrame(rows, columns=['record', 'sample_idx', 'symbol', 'aami_label'])
    return BeatDataset(beats=beats, signals=signals, fs=fs)


def assert_no_patient_leakage(train_records: list[int], test_records: list[int]) -> None:
    overlap = set(train_records) & set(test_records)
    if overlap:
        raise ValueError(f"Patient leakage detected, records in both splits: {sorted(overlap)}")
