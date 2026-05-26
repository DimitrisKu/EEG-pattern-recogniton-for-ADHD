# EEG-Based ADHD Classification

Automated ADHD detection from EEG signals using Machine Learning and Deep Learning. This project implements and compares five classification models under two different preprocessing pipelines.

## Dataset

[EEG Dataset for ADHD](https://www.kaggle.com/datasets/danizo/eeg-dataset-for-adhd) — 121 children (ADHD & Control), 19-channel EEG recordings at 128 Hz.

## Models

| Model | Type |
|-------|------|
| Random Forest | Classical ML |
| SVM (Linear) | Classical ML |
| XGBoost | Classical ML |
| EEGNet | Deep Learning (CNN) |
| CNN-LSTM | Deep Learning (Hybrid) |

## Preprocessing Pipelines

Two independent preprocessing approaches were implemented and compared:

### 1. Raw Data Pipeline
Uses the raw EEG time-series signal directly. The signal is segmented into 1-second sliding windows (128 samples, 50% overlap), standardized per channel, and fed into the models. Classical ML models receive the flattened representation (2,432 features), while deep learning models receive the 3D tensor.

### 2. Feature Extraction Pipeline
Applies frequency-domain feature extraction (PSD via Welch, band power for delta/theta/alpha/beta/gamma bands, spectral entropy) before windowing and standardization. This transforms the raw signal into domain-specific features.

## Evaluation

- **Subject-wise split** (80/20 stratified) for interpretability analysis
- **Leave-One-Subject-Out (LOSO)** cross-validation for unbiased performance estimation
- **Subject-level aggregation** via majority voting across windows
- Metrics: Accuracy, F1-Score, Precision, Recall, ROC-AUC, Sensitivity, Specificity

## Interpretability

Spatial (channel importance) and temporal analysis for all models:
- **RF / SVM / XGBoost**: Feature importance / coefficient analysis over channels and time
- **EEGNet**: Learned spatial filters (depthwise convolution weights)
- **CNN-LSTM**: Conv1D weight analysis (channel × filter importance)

## Repository Structure

```
├── project_with_raw_data.ipynb              # Full pipeline using raw EEG signals
├── project_with_feature_extraction.ipynb    # Full pipeline using extracted features
├── run_svm_loso.py                          # Standalone SVM LOSO script (raw data)
├── results_with_raw_data/                   # Saved models, plots & LOSO results (raw)
│   ├── rf/                                  #   Random Forest results
│   ├── svm/                                 #   SVM results
│   ├── xgboost/                             #   XGBoost results
│   ├── cnn-lstm/                            #   CNN-LSTM results
│   └── cnn/                                 #   EEGNet results
├── results_with_feature_extraction/         # Saved models, plots & LOSO results (features)
└── README.md
```

## Tech Stack

- Python, NumPy, Pandas, Scikit-learn
- TensorFlow / Keras (EEGNet, CNN-LSTM)
- XGBoost
- SciPy (signal processing)
- Matplotlib, Seaborn (visualization)

## Authors

Ομάδα 13 — Τεχνολογία Ψηφιακής Υγείας, 8ο Εξάμηνο
