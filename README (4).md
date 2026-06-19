# Non-Invasive Blood Glucose Prediction using Machine Learning

A machine learning system that estimates blood glucose levels without drawing blood — using
physiological signals such as **PPG (Photoplethysmography)** and/or **Near-Infrared (NIR)
spectroscopy** data, combined with regression-based ML models.

## 🎯 Overview

Traditional glucose monitoring requires finger-prick blood sampling, which is invasive, painful,
and inconvenient for frequent testing (especially for diabetic patients). This project explores a
non-invasive alternative by:

1. **Signal Acquisition** — Collecting PPG/NIR signals (e.g., from a pulse oximeter sensor or
   public datasets) along with reference (ground-truth) glucose readings.
2. **Preprocessing** — Filtering noise, removing baseline drift, and segmenting signals into
   usable windows.
3. **Feature Extraction** — Extracting time-domain, frequency-domain, and morphological features
   (heart rate variability, pulse waveform characteristics, signal energy, etc.).
4. **Model Training** — Training regression models (Linear Regression, SVR, Random Forest,
   XGBoost, or a small neural network) to map extracted features to glucose levels (mg/dL).
5. **Evaluation** — Assessing performance using MAE, RMSE, R², and Clarke Error Grid Analysis
   (a clinical standard for glucose-prediction accuracy).

## 🗂️ Repository Structure

```
glucose-prediction/
├── README.md
├── requirements.txt
├── data/
│   └── README.md                 # notes on dataset source/format (add your CSV/raw signals here)
├── scripts/
│   ├── preprocess_signals.py     # filtering, normalization, windowing of PPG/NIR signals
│   ├── feature_extraction.py     # time/frequency-domain feature extraction
│   ├── train_model.py            # trains and saves the regression model
│   ├── evaluate_model.py         # MAE/RMSE/R² + Clarke Error Grid plotting
│   └── predict.py                # run inference on new signal data
└── docs/
    └── methodology.md            # pipeline explanation and clinical evaluation notes
```

## ⚙️ Tech Stack

- **Language:** Python
- **Signal Processing:** NumPy, SciPy, scikit-learn
- **ML Models:** scikit-learn (SVR, Random Forest), XGBoost, optionally PyTorch/TensorFlow for
  deep learning models
- **Evaluation:** Matplotlib, Seaborn (Clarke Error Grid, Bland-Altman plots)

## 🚀 Quick Start

```bash
git clone https://github.com/<your-username>/glucose-prediction.git
cd glucose-prediction
pip install -r requirements.txt

# 1. Preprocess raw signals
python scripts/preprocess_signals.py --input data/raw_signals.csv --output data/clean_signals.csv

# 2. Extract features
python scripts/feature_extraction.py --input data/clean_signals.csv --output data/features.csv

# 3. Train model
python scripts/train_model.py --features data/features.csv --target glucose --model random_forest

# 4. Evaluate
python scripts/evaluate_model.py --model models/model.pkl --test data/test_features.csv
```

## 📊 Evaluation Metrics

| Metric | Purpose |
|---|---|
| MAE (Mean Absolute Error) | Average prediction error in mg/dL |
| RMSE (Root Mean Squared Error) | Penalizes larger errors more heavily |
| R² Score | Goodness of fit |
| Clarke Error Grid (Zone A/B %) | Clinical acceptability of predictions |

> **Note:** A high percentage of predictions in **Zone A** (and combined A+B) of the Clarke Error
> Grid is the clinically accepted benchmark for glucose-prediction systems.

## 📈 Dataset Notes

This repo does not bundle a dataset. Common public sources for PPG-based glucose research include
lab-collected data paired with a reference glucometer reading. Add your dataset under `data/` and
update `data/README.md` with details (sensor used, sampling rate, number of subjects, reference
device, etc.).

## ⚠️ Disclaimer

This project is for **academic/research purposes only** and is **not a certified medical device**.
Predictions should not be used for actual diabetes management or clinical decision-making without
proper validation and regulatory approval.

## 🧩 Future Work

- Larger, more diverse subject dataset (age, skin tone, BMI variation)
- Deep learning models (CNN/LSTM on raw waveforms instead of hand-crafted features)
- Multi-sensor fusion (PPG + NIR + skin temperature)
- On-device/wearable real-time inference
- Calibration per-user for personalized accuracy

## 📄 License

Academic project — add a license of your choice (MIT, Apache-2.0, etc.) before public release.
