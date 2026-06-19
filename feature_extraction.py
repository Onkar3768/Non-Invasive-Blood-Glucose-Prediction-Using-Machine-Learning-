"""
feature_extraction.py
------------------------
Extracts time-domain, frequency-domain, and morphological features from cleaned
PPG/NIR signal windows, to be used as ML model input for glucose prediction.

Usage:
    python scripts/feature_extraction.py --input data/clean_signals.csv --output data/features.csv
"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from scipy.signal import find_peaks


def time_domain_features(window: np.ndarray) -> dict:
    return {
        "mean": np.mean(window),
        "std": np.std(window),
        "var": np.var(window),
        "min": np.min(window),
        "max": np.max(window),
        "range": np.max(window) - np.min(window),
        "skewness": skew(window),
        "kurtosis": kurtosis(window),
        "rms": np.sqrt(np.mean(window ** 2)),
    }


def frequency_domain_features(window: np.ndarray, fs: float = 100.0) -> dict:
    fft_vals = np.abs(np.fft.rfft(window))
    freqs = np.fft.rfftfreq(len(window), d=1 / fs)
    psd = fft_vals ** 2

    dominant_freq = freqs[np.argmax(psd)] if len(psd) > 0 else 0.0
    spectral_energy = np.sum(psd)
    spectral_entropy = -np.sum((psd / (spectral_energy + 1e-12)) *
                                np.log2((psd / (spectral_energy + 1e-12)) + 1e-12))

    return {
        "dominant_freq": dominant_freq,
        "spectral_energy": spectral_energy,
        "spectral_entropy": spectral_entropy,
    }


def morphological_features(window: np.ndarray, fs: float = 100.0) -> dict:
    """Pulse-related features: peak count, average peak interval (proxy for heart rate)."""
    peaks, _ = find_peaks(window, distance=int(fs * 0.3))  # min 0.3s between peaks
    if len(peaks) > 1:
        intervals = np.diff(peaks) / fs  # seconds between peaks
        heart_rate = 60.0 / np.mean(intervals) if np.mean(intervals) > 0 else 0.0
        interval_std = np.std(intervals)
    else:
        heart_rate = 0.0
        interval_std = 0.0

    return {
        "num_peaks": len(peaks),
        "estimated_heart_rate": heart_rate,
        "peak_interval_std": interval_std,
    }


def extract_features(window: np.ndarray, fs: float = 100.0) -> dict:
    features = {}
    features.update(time_domain_features(window))
    features.update(frequency_domain_features(window, fs))
    features.update(morphological_features(window, fs))
    return features


def main():
    parser = argparse.ArgumentParser(description="Extract features from cleaned signal windows.")
    parser.add_argument("--input", required=True, help="Path to cleaned signal CSV (one window per row)")
    parser.add_argument("--output", required=True, help="Path to save extracted features CSV")
    parser.add_argument("--fs", type=float, default=100.0, help="Sampling frequency (Hz)")
    parser.add_argument("--labels", default=None,
                         help="Optional path to CSV with a 'glucose' column to merge as the target")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    feature_rows = []
    for _, row in df.iterrows():
        window = row.dropna().to_numpy(dtype=float)
        feature_rows.append(extract_features(window, fs=args.fs))

    features_df = pd.DataFrame(feature_rows)

    if args.labels:
        labels_df = pd.read_csv(args.labels)
        if "glucose" not in labels_df.columns:
            raise ValueError("Labels file must contain a 'glucose' column.")
        features_df["glucose"] = labels_df["glucose"].values[: len(features_df)]

    features_df.to_csv(args.output, index=False)
    print(f"Saved {len(features_df)} feature rows to {args.output}")


if __name__ == "__main__":
    main()
