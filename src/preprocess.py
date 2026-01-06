from __future__ import annotations
import numpy as np
from scipy import signal

def read_asc_file(path: str) -> np.ndarray:
    data = np.loadtxt(path, dtype=np.float64)
    if data.ndim == 2:
        data = data[:, 0]
    return np.asarray(data, dtype=np.float32)

def notch_filter(x: np.ndarray, fs: int, f0: float, q: float) -> np.ndarray:
    b, a = signal.iirnotch(w0=f0, Q=q, fs=fs)
    return signal.filtfilt(b, a, x).astype(np.float32, copy=False)

def bandpass_filter(x: np.ndarray, fs: int, low_hz: float, high_hz: float, order: int = 4) -> np.ndarray:
    high_hz = min(high_hz, fs / 2 - 1.0)
    sos = signal.butter(order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, x)
    return y.astype(np.float32, copy=False)

def resample_to_target(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    if fs_in == fs_out:
        return x.astype(np.float32, copy=False)
    gcd = np.gcd(fs_in, fs_out)
    up = fs_out // gcd
    down = fs_in // gcd
    y = signal.resample_poly(x, up=up, down=down)
    return np.asarray(y, dtype=np.float32)

def robust_zscore(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    med = np.median(x)
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    scale = iqr if iqr > eps else (np.std(x) + eps)
    return ((x - med) / (scale + eps)).astype(np.float32, copy=False)

def sliding_windows(x: np.ndarray, fs: int, window_sec: float, overlap: float) -> np.ndarray:
    win = int(round(window_sec * fs))
    hop = int(round(win * (1.0 - overlap)))
    if win <= 0 or hop <= 0:
        raise ValueError("Invalid window/overlap")
    if len(x) < win:
        return np.empty((0, win), dtype=np.float32)
    starts = np.arange(0, len(x) - win + 1, hop, dtype=np.int64)
    w = np.stack([x[s:s+win] for s in starts], axis=0)
    return w.astype(np.float32, copy=False)

def window_rms(w: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.square(w), axis=1) + 1e-12).astype(np.float32)

def preprocess_and_window(
    path: str,
    fs_original: int,
    fs_target: int,
    notch_hz: float,
    notch_q: float,
    bp_low_hz: float,
    bp_high_hz: float,
    window_sec: float,
    overlap: float,
    min_rms: float,
) -> np.ndarray:
    x = read_asc_file(path)
    x = x - np.mean(x, dtype=np.float64)

    x = notch_filter(x, fs_original, f0=notch_hz, q=notch_q)
    x = bandpass_filter(x, fs_original, low_hz=bp_low_hz, high_hz=bp_high_hz)

    x = resample_to_target(x, fs_in=fs_original, fs_out=fs_target)

    w = sliding_windows(x, fs=fs_target, window_sec=window_sec, overlap=overlap)
    if w.shape[0] == 0:
        return w

    w = np.stack([robust_zscore(wi) for wi in w], axis=0)

    keep = window_rms(w) >= float(min_rms)
    w = w[keep]
    return w.astype(np.float32, copy=False)

