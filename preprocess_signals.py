"""
preprocess_signals.py
-----------------------
Cleans raw PPG/NIR signal data: removes baseline drift, filters noise, normalizes,
and segments into fixed-length windows for feature extraction.

Usage:
    python scripts/preprocess_signals.py --input data/raw_signals.csv --output data/clean_signals.csv
"""

import argparse

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, detrend


def bandpass_filter(signal: np.ndarray, fs: float, lowcut: float = 0.5, highcut: float = 8.0,
                     order: int = 4) -> np.ndarray:
    """Bandpass filter to keep physiologically relevant frequencies (e.g., pulse ~0.5-8 Hz)."""
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, signal)


def remove_baseline_drift(signal: np.ndarray) -> np.ndarray:
    """Removes slow-moving baseline drift from the signal."""
    return detrend(signal)


def normalize_signal(signal: np.ndarray) -> np.ndarray:
    """Min-max normalize signal to [0, 1]."""
    s_min, s_max = np.min(signal), np.max(signal)
    if s_max - s_min == 0:
        return signal
    return (signal - s_min) / (s_max - s_min)


def segment_signal(signal: np.ndarray, window_size: int, overlap: float = 0.5):
    """Segments signal into overlapping windows."""
    step = int(window_size * (1 - overlap))
    windows = []
    for start in range(0, len(signal) - window_size + 1, step):
        windows.append(signal[start:start + window_size])
    return windows


def preprocess(raw_signal: np.ndarray, fs: float = 100.0, window_size: int = 500) -> list:
    """Full preprocessing pipeline: filter -> detrend -> normalize -> segment."""
    filtered = bandpass_filter(raw_signal, fs)
    detrended = remove_baseline_drift(filtered)
    normalized = normalize_signal(detrended)
    windows = segment_signal(normalized, window_size)
    return windows


def main():
    parser = argparse.ArgumentParser(description="Preprocess raw PPG/NIR signals.")
    parser.add_argument("--input", required=True, help="Path to raw signal CSV")
    parser.add_argument("--output", required=True, help="Path to save cleaned signal CSV")
    parser.add_argument("--fs", type=float, default=100.0, help="Sampling frequency (Hz)")
    parser.add_argument("--window-size", type=int, default=500, help="Window size in samples")
    parser.add_argument("--signal-col", default="ppg_signal", help="Column name containing signal values")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    if args.signal_col not in df.columns:
        raise ValueError(f"Column '{args.signal_col}' not found in {args.input}")

    raw_signal = df[args.signal_col].to_numpy(dtype=float)
    windows = preprocess(raw_signal, fs=args.fs, window_size=args.window_size)

    out_df = pd.DataFrame(windows)
    out_df.to_csv(args.output, index=False)
    print(f"Saved {len(windows)} cleaned signal windows to {args.output}")


if __name__ == "__main__":
    main()
