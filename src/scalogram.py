"""Time-frequency scalogram generation for ECG beat windows.

Uses a complex Morlet continuous wavelet transform (PyWavelets) as the
practical Python equivalent of the generalized Morse wavelet used in
MATLAB's ``cwtfilterbank`` (Daydulo et al., 2023). The resulting magnitude
is mapped through a "jet" colormap and resized to a square RGB image
suitable for a torchvision CNN.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pywt
from matplotlib import colormaps
from PIL import Image


def window_to_scalogram(window: np.ndarray, fs: float,
                        n_scales: int = 64,
                        image_size: tuple[int, int] = (224, 224)) -> np.ndarray:
    """Convert a 1D beat window into an RGB scalogram image array (H, W, 3) uint8."""
    window = np.asarray(window, dtype=float)

    scales = np.geomspace(2, n_scales, num=n_scales)
    coefficients, _ = pywt.cwt(window, scales, 'cmor1.5-1.0', sampling_period=1.0 / fs)
    magnitude = np.abs(coefficients)

    span = magnitude.max() - magnitude.min()
    normalized = (magnitude - magnitude.min()) / span if span > 0 else np.zeros_like(magnitude)

    colored = colormaps['jet'](normalized)[:, :, :3]  # drop alpha
    image = Image.fromarray((colored * 255).astype(np.uint8))
    image = image.resize(image_size, Image.BILINEAR)

    return np.array(image)


def build_scalogram_cache(beats, signals, fs: float, out_dir: str | Path,
                          window_fn, max_per_class: int | None = None,
                          rng_seed: int = 42) -> None:
    """Generate and cache scalogram PNGs under out_dir/<aami_label>/<record>_<sample_idx>.png.

    ``beats`` is a DataFrame with columns record, sample_idx, aami_label.
    ``window_fn(signal, sample_idx)`` returns the 1D beat window to convert.
    """
    out_dir = Path(out_dir)

    selected = beats
    if max_per_class is not None:
        parts = [
            group.sample(n=min(len(group), max_per_class), random_state=rng_seed)
            for _, group in beats.groupby('aami_label')
        ]
        selected = pd.concat(parts, ignore_index=True)

    for label in selected['aami_label'].unique():
        (out_dir / label).mkdir(parents=True, exist_ok=True)

    for row in selected.itertuples():
        signal = signals[row.record]
        window = window_fn(signal, row.sample_idx)
        image = window_to_scalogram(window, fs=fs)

        out_path = out_dir / row.aami_label / f"{row.record}_{row.sample_idx}.png"
        Image.fromarray(image).save(out_path)


def compute_rr_features(beats: pd.DataFrame, fs: float) -> pd.DataFrame:
    """Compute 4 normalised RR-interval features per beat.

    Based on de Chazal et al. (2004) and Wang et al. (2021):
      - pre_rr_local  / pre_rr_global  : interval before beat, normalised by
        local (~10-beat window) and global (per-record) mean RR
      - post_rr_local / post_rr_global : interval after beat, same normalisations

    These features are the primary discriminator of supraventricular ectopic
    beats (S class), which appear premature (short pre-RR) followed by a
    compensatory pause (long post-RR) but have near-normal QRS morphology
    that is indistinguishable from N in scalogram images alone.
    """
    rows = []
    eps = 1e-6

    for record_id, group in beats.groupby('record'):
        group = group.sort_values('sample_idx').reset_index(drop=True)
        samples = group['sample_idx'].values.astype(float)
        n = len(samples)

        if n < 2:
            for j in range(n):
                rows.append({
                    'record': record_id,
                    'sample_idx': int(group.loc[j, 'sample_idx']),
                    'pre_rr_local': 1.0, 'pre_rr_global': 1.0,
                    'post_rr_local': 1.0, 'post_rr_global': 1.0,
                })
            continue

        rr = np.diff(samples) / fs  # length n-1, in seconds

        # Pre-RR: interval from previous beat to beat i
        pre_rr = np.empty(n)
        pre_rr[0] = rr[0]   # first beat: mirror next interval
        pre_rr[1:] = rr

        # Post-RR: interval from beat i to next beat
        post_rr = np.empty(n)
        post_rr[:-1] = rr
        post_rr[-1] = rr[-1]  # last beat: mirror previous interval

        global_mean = float(rr.mean())

        # Local mean: sliding window of ~10 surrounding RR intervals
        half_w = 5
        local_mean = np.array([
            rr[max(0, i - half_w): min(len(rr), i + half_w)].mean()
            for i in range(n)
        ])

        pre_rr_local  = pre_rr  / np.maximum(local_mean,  eps)
        pre_rr_global = pre_rr  / max(global_mean, eps)
        post_rr_local  = post_rr / np.maximum(local_mean,  eps)
        post_rr_global = post_rr / max(global_mean, eps)

        for j in range(n):
            rows.append({
                'record': record_id,
                'sample_idx': int(group.loc[j, 'sample_idx']),
                'pre_rr_local':   float(pre_rr_local[j]),
                'pre_rr_global':  float(pre_rr_global[j]),
                'post_rr_local':  float(post_rr_local[j]),
                'post_rr_global': float(post_rr_global[j]),
            })

    return pd.DataFrame(rows)


def save_rr_features(beats: pd.DataFrame, fs: float, out_dir: str | Path) -> None:
    """Compute and write ``rr_features.csv`` alongside an existing scalogram cache.

    Calling this after ``build_scalogram_cache`` adds the RR-interval features
    needed by the dual-input model without having to regenerate the PNG files.
    """
    out_dir = Path(out_dir)
    rr_df = compute_rr_features(beats, fs)
    rr_df.to_csv(out_dir / 'rr_features.csv', index=False)
    print(f"Saved {len(rr_df):,} RR feature rows → {out_dir / 'rr_features.csv'}")
