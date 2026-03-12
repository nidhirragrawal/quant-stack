# Quant Model Replication Stack

This project gives you a clean benchmark pipeline for predicting future values from time series data with:

- `LSTM` for sequential forecasting and direction prediction
- `Transformer` encoder for sequence modeling
- `XGBoost` for strong tabular performance
- `Logistic Regression` for directional classification baselines
- `Linear Regression` for a simple forecasting baseline

It is designed to work from a generic CSV so you can bring your own dataset and compare model families on the same splits and features.

## What it supports

- Time-aware train/validation/test splits
- Lag, rolling-stat, return, momentum, volatility, RSI, EMA, MACD, volume, and calendar feature generation
- Regression target: future value at a forecast horizon
- Classification target: whether the future value moves up or down
- Train-only feature scaling for sequence models
- Shared metrics across model families
- A single CLI to run all models or only selected ones

## Expected CSV format

Your data should contain:

- one timestamp column
- one numeric target column
- optional numeric exogenous columns

Example:

```csv
timestamp,open,high,low,close,volume,macro_feature,sentiment
2023-01-01,100.2,101.0,99.8,100.7,15000,0.13,0.42
2023-01-02,100.6,102.1,100.1,101.8,14300,0.16,0.39
...
```

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Run

Forecast future values:

```bash
quant-benchmark \
  --data-path data/sample_prices.csv \
  --timestamp-column timestamp \
  --target-column close \
  --task regression \
  --horizon 5 \
  --models linear_regression xgboost lstm transformer
```

Predict direction:

```bash
quant-benchmark \
  --data-path data/sample_prices.csv \
  --timestamp-column timestamp \
  --target-column close \
  --task classification \
  --horizon 5 \
  --models logistic_regression xgboost lstm transformer
```

Run walk-forward backtesting:

```bash
quant-benchmark \
  --data-path data/sample_prices.csv \
  --timestamp-column timestamp \
  --target-column close \
  --task regression \
  --horizon 5 \
  --window-size 32 \
  --walk-forward \
  --n-splits 3 \
  --test-fraction 0.1 \
  --models linear_regression xgboost lstm transformer
```

## Included sample data

`data/sample_prices.csv` is a longer synthetic market series with:

- regime shifts
- volatility clustering
- seasonality
- drawdowns and recoveries
- extra exogenous-style columns such as `macro_feature` and `sentiment`

It is meant for validating the pipeline, not for claiming real trading performance.

## Notes

- `Logistic Regression` is included for direction classification, not raw value forecasting.
- `XGBoost` is used for both regression and classification.
- Neural sequence models consume rolling windows; tabular models consume engineered lag features.
- Sequence inputs are standardized using statistics from the training split only.
- Walk-forward mode uses expanding training windows with a fresh validation slice before each test fold.
- Sequence models are skipped automatically if the dataset is too short for the chosen `--window-size`.
- Classification models are skipped automatically if the training split contains only one class.
- If you want to add ARIMA, LightGBM, CatBoost, Temporal Fusion Transformer, or probabilistic forecasting later, the project structure is ready for it.
