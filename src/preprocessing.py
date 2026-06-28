import numpy as np
from scipy.signal import butter, filtfilt, convolve, iirnotch, find_peaks


def remove_dc_component(signal: np.ndarray) -> np.ndarray:
    """Remove the DC offset by subtracting the mean value."""
    return signal - np.mean(signal)


def low_pass_moving_average(signal: np.ndarray, window_size: int = 10) -> np.ndarray:
    """Simple low-pass moving average filter to attenuate high-frequency noise."""
    if window_size < 1:
        raise ValueError("window_size must be at least 1")

    kernel = np.ones(window_size, dtype=float) / window_size
    return convolve(signal, kernel, mode='same')


def high_pass_derivative(signal: np.ndarray, fs: float = 360.0, cutoff: float = 0.5) -> np.ndarray:
    """High-pass filter using a Butterworth design to remove baseline wander."""
    b, a = butter(N=2, Wn=cutoff / (fs / 2.0), btype='high', output='ba')
    return filtfilt(b, a, signal)


def notch_powerline_filter(signal: np.ndarray, fs: float = 360.0, freq: float = 60.0,
                           quality: float = 30.0) -> np.ndarray:
    """Remove power-line interference at the main frequency and its harmonics."""
    b, a = iirnotch(w0=freq, Q=quality, fs=fs)
    return filtfilt(b, a, signal)


def extract_rt_windows(signal: np.ndarray, peak_indices: np.ndarray,
                       samples_after: int = 200,
                       pad_mode: str = 'constant') -> np.ndarray:
    """Extract 200-sample R-T windows after each detected R peak."""
    signal = np.asarray(signal, dtype=float)
    windows = []

    for idx in peak_indices:
        start = int(idx)
        end = min(len(signal), start + samples_after)
        window = signal[start:end].copy()

        if len(window) < samples_after:
            if pad_mode == 'constant':
                window = np.pad(window, (0, samples_after - len(window)), mode='constant')
            else:
                window = np.pad(window, (0, samples_after - len(window)), mode='edge')

        windows.append(window[:samples_after])

    return np.asarray(windows, dtype=float)


def extract_beat_windows(signal: np.ndarray, r_peaks: np.ndarray,
                         samples_before: int = 90, samples_after: int = 160,
                         pad_mode: str = 'edge') -> np.ndarray:
    """Extract fixed-length windows centred on each R peak.

    Default offsets (90 samples before, 160 after at 360Hz) follow the
    standard AAMI/de Chazal beat-window convention, capturing the QRS
    onset in addition to the R-T segment used by extract_rt_windows.
    """
    signal = np.asarray(signal, dtype=float)
    window_len = samples_before + samples_after
    windows = []

    for peak in r_peaks:
        peak = int(peak)
        start = peak - samples_before
        end = peak + samples_after

        pad_left = max(0, -start)
        pad_right = max(0, end - len(signal))
        window = signal[max(0, start):min(len(signal), end)]

        if pad_left or pad_right:
            window = np.pad(window, (pad_left, pad_right), mode=pad_mode)

        windows.append(window[:window_len])

    return np.asarray(windows, dtype=float)


def windows_to_binary_images(windows: np.ndarray,
                             image_size: tuple[int, int] = (256, 256)) -> np.ndarray:
    """Convert each RT window to a 256x256 binary image (white background, black line)."""
    windows = np.asarray(windows, dtype=float)
    height, width = image_size
    images = np.full((len(windows), height, width), 255, dtype=np.uint8)

    for i, window in enumerate(windows):
        if window.size == 0:
            continue

        y_min = np.min(window)
        y_max = np.max(window)
        if np.isclose(y_min, y_max):
            y_min -= 0.5
            y_max += 0.5

        x_coords = np.linspace(0, width - 1, len(window)).astype(int)
        y_coords = np.interp(window, (y_min, y_max), (height - 1, 0)).astype(int)
        images[i, y_coords, x_coords] = 0

    return np.repeat(images[:, :, :, None], 3, axis=3)


def detect_qrs_peaks(signal: np.ndarray, fs: float = 360.0,
                     integration_window: int = None,
                     min_distance: float = 0.15) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simple Pan-Tompkins-inspired QRS detector.

    Steps:
      1) preprocess ECG signal
      2) derivative to accentuate steep slopes
      3) squaring to make all values positive
      4) moving-average integration
      5) peak detection on the integrated signal
    """
    signal = np.asarray(signal, dtype=float)
    filtered = preprocess_ecg(signal, fs=fs)

    derivative = np.gradient(filtered)
    squared = derivative ** 2

    if integration_window is None:
        integration_window = max(1, int(round(0.15 * fs)))

    integrated = low_pass_moving_average(squared, window_size=integration_window)

    threshold = 0.5 * np.max(integrated)
    peak_indices, _ = find_peaks(integrated, height=threshold,
                                 distance=max(1, int(round(min_distance * fs))))

    return peak_indices, integrated, filtered


def preprocess_ecg(signal: np.ndarray, fs: float = 360.0,
                  moving_average_window: int = 10,
                  highpass_cutoff: float = 0.5,
                  notch_freq: float = 60.0,
                  notch_quality: float = 30.0) -> np.ndarray:
    """
    Full ECG preprocessing chain:
      1) mean removal (DC offset)
      2) low-pass moving average
      3) high-pass Butterworth
      4) notch filter for power-line interference
    """
    signal = np.asarray(signal, dtype=float)

    signal = remove_dc_component(signal)
    signal = low_pass_moving_average(signal, window_size=moving_average_window)
    signal = high_pass_derivative(signal, fs=fs, cutoff=highpass_cutoff)
    signal = notch_powerline_filter(signal, fs=fs, freq=notch_freq, quality=notch_quality)

    return signal
