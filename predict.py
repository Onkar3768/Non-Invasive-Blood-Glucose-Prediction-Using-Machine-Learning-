"""
predict.py
------------
Run inference on new PPG/NIR signal data using a trained model: preprocess -> extract features
-> predict glucose level.

Usage:
    python scripts/predict.py --signal new_signal.csv --model models/model.pkl --scaler models/scaler.pkl
"""

import argparse

import joblib
import numpy as np
import pandas as pd

from feature_extraction import extract_features
from preprocess_signals import preprocess


def predict_from_raw_signal(raw_signal: np.ndarray, model, scaler, fs: float = 100.0,
                             window_size: int = 500) -> list:
    windows = preprocess(raw_signal, fs=fs, window_size=window_size)
    if not windows:
        raise ValueError("Signal too short to form a single window. Reduce --window-size or provide more data.")

    feature_rows = [extract_features(w, fs=fs) for w in windows]
    features_df = pd.DataFrame(feature_rows)

    X_scaled = scaler.transform(features_df)
    predictions = model.predict(X_scaled)
    return predictions.tolist()


def main():
    parser = argparse.ArgumentParser(description="Predict glucose level from a new PPG/NIR signal.")
    parser.add_argument("--signal", required=True, help="Path to CSV with a single-column raw signal")
    parser.add_argument("--signal-col", default="ppg_signal")
    parser.add_argument("--model", required=True, help="Path to trained model .pkl")
    parser.add_argument("--scaler", required=True, help="Path to fitted scaler .pkl")
    parser.add_argument("--fs", type=float, default=100.0)
    parser.add_argument("--window-size", type=int, default=500)
    args = parser.parse_args()

    df = pd.read_csv(args.signal)
    raw_signal = df[args.signal_col].to_numpy(dtype=float)

    model = joblib.load(args.model)
    scaler = joblib.load(args.scaler)

    predictions = predict_from_raw_signal(
        raw_signal, model, scaler, fs=args.fs, window_size=args.window_size
    )

    print("Predicted glucose levels per window (mg/dL):")
    for i, val in enumerate(predictions):
        print(f"  Window {i + 1}: {val:.1f} mg/dL")
    print(f"\nAverage predicted glucose: {np.mean(predictions):.1f} mg/dL")


if __name__ == "__main__":
    main()
