# Methodology

## Pipeline Overview

```
Raw PPG/NIR Signal (sensor data)
        │
        ▼
┌─────────────────────────┐
│ Preprocessing            │
│ - Bandpass filtering     │
│ - Baseline drift removal │
│ - Normalization          │
│ - Windowing/segmentation │
└────────────┬──────────────┘
             ▼
┌─────────────────────────┐
│ Feature Extraction       │
│ - Time-domain stats      │
│ - Frequency-domain (FFT) │
│ - Morphological (peaks,  │
│   heart rate proxy)      │
└────────────┬──────────────┘
             ▼
┌─────────────────────────┐
│ ML Regression Model      │
│ - Linear / RF / SVR /    │
│   XGBoost                │
└────────────┬──────────────┘
             ▼
   Predicted Glucose (mg/dL)
             │
             ▼
   Evaluation (MAE, RMSE, R²,
   Clarke Error Grid)
```

## Why Non-Invasive?

Conventional glucose monitoring (finger-prick, CGM sensors) is invasive and can be painful or
inconvenient for frequent testing. Non-invasive approaches using optical signals like PPG (the
same signal used in pulse oximeters / smartwatches) aim to estimate glucose by correlating subtle
changes in blood volume/absorption patterns with glucose concentration.

## Feature Categories

- **Time-domain:** mean, standard deviation, variance, skewness, kurtosis, RMS — capture overall
  signal shape and variability.
- **Frequency-domain:** dominant frequency, spectral energy, spectral entropy — capture
  periodicity and complexity of the pulse waveform.
- **Morphological:** peak count, estimated heart rate, peak interval variability — capture
  pulse-wave shape characteristics that may correlate with blood glucose-related changes in
  vascular tone.

## Clinical Evaluation: Clarke Error Grid

The Clarke Error Grid is the standard way to judge whether a glucose-prediction system is
clinically usable, not just statistically accurate:

- **Zone A:** Clinically accurate — no impact on treatment decisions.
- **Zone B:** Benign errors — would not lead to inappropriate treatment.
- **Zones C, D, E:** Increasing levels of clinical risk; ideally near 0%.

A well-performing non-invasive system should have **>95% of points in Zones A+B**.

## Limitations to Document in Your Report

- Small/limited subject diversity affects generalization.
- Motion artifacts and skin tone/perfusion differences affect PPG signal quality.
- Non-invasive methods generally have higher error margins than CGMs/finger-prick tests and are
  currently considered investigational, not diagnostic-grade.
