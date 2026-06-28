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
