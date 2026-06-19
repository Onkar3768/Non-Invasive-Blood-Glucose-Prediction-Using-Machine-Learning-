"""
evaluate_model.py
--------------------
Evaluates a trained glucose prediction model using standard regression metrics
(MAE, RMSE, R^2) and the Clarke Error Grid Analysis (clinical accuracy standard
for glucose-monitoring systems).

Usage:
    python scripts/evaluate_model.py --model models/model.pkl --scaler models/scaler.pkl \
        --test models/test_features.csv --target glucose
"""

import argparse

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def clarke_error_grid_zone(ref: float, pred: float) -> str:
    """
    Classifies a single (reference, predicted) glucose pair into a Clarke Error Grid zone
    (A = clinically accurate, B = benign error, C/D/E = increasing clinical risk).
    Simplified zone boundary logic (mg/dL units).
    """
    if ref <= 70 and pred <= 70:
        return "A"
    if abs(pred - ref) <= 0.20 * ref:
        return "A"

    if (ref >= 180 and pred <= 70) or (ref <= 70 and pred >= 180):
        return "E"

    if ((70 < ref < 290) and (pred > 1.2 * ref)) or ((ref > 240) and (70 < pred < 180)):
        return "C"

    if (ref >= 70 and pred >= 70) and (
        (pred > ref and pred < 1.2 * ref) or (pred < ref and pred > 0.8 * ref)
    ):
        return "B"

    if (ref < 70 and pred > 70) or (ref > 180 and pred < 70):
        return "D"

    return "B"


def plot_clarke_error_grid(references: np.ndarray, predictions: np.ndarray, out_path: str):
    zones = [clarke_error_grid_zone(r, p) for r, p in zip(references, predictions)]
    zone_counts = pd.Series(zones).value_counts(normalize=True) * 100

    plt.figure(figsize=(7, 7))
    plt.scatter(references, predictions, c="steelblue", alpha=0.6, edgecolor="k")
    max_val = max(references.max(), predictions.max()) + 20
    plt.plot([0, max_val], [0, max_val], "k--", label="Perfect prediction")
    plt.xlim(0, max_val)
    plt.ylim(0, max_val)
    plt.xlabel("Reference Glucose (mg/dL)")
    plt.ylabel("Predicted Glucose (mg/dL)")
    plt.title("Clarke Error Grid Analysis")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

    print("Clarke Error Grid zone distribution (%):")
    print(zone_counts.round(2).to_string())
    return zone_counts


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained glucose prediction model.")
    parser.add_argument("--model", required=True, help="Path to trained model .pkl")
    parser.add_argument("--scaler", required=True, help="Path to fitted StandardScaler .pkl")
    parser.add_argument("--test", required=True, help="Path to test features CSV")
    parser.add_argument("--target", default="glucose", help="Target column name")
    parser.add_argument("--out-dir", default="evaluation_plots")
    args = parser.parse_args()

    import os
    os.makedirs(args.out_dir, exist_ok=True)

    model = joblib.load(args.model)
    scaler = joblib.load(args.scaler)

    df = pd.read_csv(args.test)
    y_true = df[args.target].to_numpy()
    X = df.drop(columns=[args.target])
    X_scaled = scaler.transform(X)

    y_pred = model.predict(X_scaled)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    print(f"MAE:  {mae:.2f} mg/dL")
    print(f"RMSE: {rmse:.2f} mg/dL")
    print(f"R^2:  {r2:.4f}")

    grid_path = f"{args.out_dir}/clarke_error_grid.png"
    plot_clarke_error_grid(y_true, y_pred, grid_path)
    print(f"Clarke Error Grid plot saved to {grid_path}")


if __name__ == "__main__":
    main()
