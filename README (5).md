# Data Directory

Place your dataset files here. This repo does not include a dataset by default.

## Expected format

A CSV file with raw PPG (or NIR) signal samples and a reference glucose value per recording
session. Example schema:

| subject_id | timestamp | ppg_signal (array/column-wise samples) | reference_glucose_mgdl |
|---|---|---|---|
| 1 | ... | ... | 110 |

## Suggested fields to document here once you add your dataset

- **Sensor used:** (e.g., MAX30100/MAX30102 pulse oximeter, NIR spectrometer model)
- **Sampling rate:** (e.g., 100 Hz)
- **Number of subjects / recordings:**
- **Reference device:** (e.g., Accu-Chek glucometer, lab blood test)
- **Recording protocol:** (fasting/post-meal, duration per session, etc.)
- **Preprocessing already applied (if any):**
