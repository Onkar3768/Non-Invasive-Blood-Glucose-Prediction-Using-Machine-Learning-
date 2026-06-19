"""
train_model.py
-----------------
Trains a regression model to predict blood glucose levels from extracted PPG/NIR features.
Supports Linear Regression, Random Forest, SVR, and XGBoost.

Usage:
    python scripts/train_model.py --features data/features.csv --target glucose --model random_forest
"""

import argparse
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


MODEL_REGISTRY = {
    "linear": LinearRegression,
    "random_forest": lambda: RandomForestRegressor(n_estimators=200, random_state=42),
    "svr": lambda: SVR(kernel="rbf", C=10, gamma="scale"),
}

if XGBOOST_AVAILABLE:
    MODEL_REGISTRY["xgboost"] = lambda: XGBRegressor(
        n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42
    )


def build_model(model_name: str):
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_name}'. Available: {list(MODEL_REGISTRY.keys())}")
    constructor = MODEL_REGISTRY[model_name]
    return constructor() if callable(constructor) else constructor


def main():
    parser = argparse.ArgumentParser(description="Train a glucose prediction regression model.")
    parser.add_argument("--features", required=True, help="Path to features CSV")
    parser.add_argument("--target", default="glucose", help="Target column name")
    parser.add_argument("--model", default="random_forest",
                         choices=list(MODEL_REGISTRY.keys()), help="Model type")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--output-dir", default="models")
    args = parser.parse_args()

    df = pd.read_csv(args.features)
    if args.target not in df.columns:
        raise ValueError(f"Target column '{args.target}' not found in {args.features}")

    X = df.drop(columns=[args.target])
    y = df[args.target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = build_model(args.model)
    model.fit(X_train_scaled, y_train)

    train_score = model.score(X_train_scaled, y_train)
    test_score = model.score(X_test_scaled, y_test)
    print(f"Model: {args.model}")
    print(f"Train R^2: {train_score:.4f}")
    print(f"Test R^2:  {test_score:.4f}")

    os.makedirs(args.output_dir, exist_ok=True)
    model_path = os.path.join(args.output_dir, "model.pkl")
    scaler_path = os.path.join(args.output_dir, "scaler.pkl")
    test_set_path = os.path.join(args.output_dir, "test_features.csv")

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)

    test_df = X_test.copy()
    test_df[args.target] = y_test.values
    test_df.to_csv(test_set_path, index=False)

    print(f"Saved model to {model_path}")
    print(f"Saved scaler to {scaler_path}")
    print(f"Saved held-out test set to {test_set_path}")


if __name__ == "__main__":
    main()
