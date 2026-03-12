from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .config import ExperimentConfig


@dataclass(slots=True)
class TabularDataset:
    x_train: pd.DataFrame
    x_val: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    test_timestamps: pd.Series


@dataclass(slots=True)
class SequenceDataset:
    x_train: np.ndarray
    x_val: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    test_timestamps: np.ndarray


def _compute_rsi(series: pd.Series, window: int) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.rolling(window=window, min_periods=window).mean()
    avg_loss = loss.rolling(window=window, min_periods=window).mean()
    relative_strength = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + relative_strength))


def load_dataframe(config: ExperimentConfig) -> pd.DataFrame:
    frame = pd.read_csv(config.data_path)
    frame[config.timestamp_column] = pd.to_datetime(frame[config.timestamp_column])
    frame = frame.sort_values(config.timestamp_column).reset_index(drop=True)
    return frame


def build_supervised_frame(frame: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
    df = frame.copy()
    target = df[config.target_column]
    close_lag_1 = target.shift(1)

    df["price_diff_1"] = target.diff()
    df["return_1"] = target.pct_change()
    df["log_return_1"] = np.log(target / close_lag_1)
    df["momentum_3"] = target.diff(3)
    df["momentum_10"] = target.diff(10)

    for span in (5, 12, 20, 26):
        df[f"ema_{span}"] = target.ewm(span=span, adjust=False).mean()

    df["macd"] = df["ema_12"] - df["ema_26"]
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    df["rsi_14"] = _compute_rsi(target, 14)

    for lag in config.lags:
        df[f"{config.target_column}_lag_{lag}"] = target.shift(lag)

    for window in config.rolling_windows:
        rolled = target.shift(1).rolling(window=window)
        df[f"{config.target_column}_roll_mean_{window}"] = rolled.mean()
        df[f"{config.target_column}_roll_std_{window}"] = rolled.std()
        df[f"{config.target_column}_roll_min_{window}"] = rolled.min()
        df[f"{config.target_column}_roll_max_{window}"] = rolled.max()
        df[f"return_roll_mean_{window}"] = df["return_1"].shift(1).rolling(window=window).mean()
        df[f"return_roll_std_{window}"] = df["return_1"].shift(1).rolling(window=window).std()
        df[f"zscore_{window}"] = (
            (target.shift(1) - df[f"{config.target_column}_roll_mean_{window}"])
            / df[f"{config.target_column}_roll_std_{window}"].replace(0.0, np.nan)
        )

    volume_columns = [column for column in df.columns if "volume" in column.lower()]
    for column in volume_columns:
        shifted = df[column].shift(1)
        df[f"{column}_pct_change_1"] = df[column].pct_change()
        for window in (5, 20):
            df[f"{column}_roll_mean_{window}"] = shifted.rolling(window=window).mean()
            df[f"{column}_roll_std_{window}"] = shifted.rolling(window=window).std()

    timestamp = df[config.timestamp_column]
    df["day_of_week"] = timestamp.dt.dayofweek
    df["day_of_month"] = timestamp.dt.day
    df["month"] = timestamp.dt.month
    df["day_of_week_sin"] = np.sin(2.0 * np.pi * df["day_of_week"] / 7.0)
    df["day_of_week_cos"] = np.cos(2.0 * np.pi * df["day_of_week"] / 7.0)
    df["month_sin"] = np.sin(2.0 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * df["month"] / 12.0)

    future_value = target.shift(-config.horizon)
    df["target_regression"] = future_value
    df["target_classification"] = (future_value > target).astype(int)

    df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    return df


def split_timewise(frame: pd.DataFrame, config: ExperimentConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n_rows = len(frame)
    train_end = int(n_rows * config.train_fraction)
    val_end = int(n_rows * (config.train_fraction + config.val_fraction))
    if train_end <= 0 or val_end <= train_end or val_end >= n_rows:
        raise ValueError(
            "Time split produced empty train, validation, or test segments. "
            "Adjust the dataset size or split fractions."
        )
    train = frame.iloc[:train_end].copy()
    val = frame.iloc[train_end:val_end].copy()
    test = frame.iloc[val_end:].copy()
    return train, val, test


def split_train_val(frame: pd.DataFrame, config: ExperimentConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_rows = len(frame)
    train_end = int(n_rows * (1.0 - config.val_fraction))
    if train_end <= 0 or train_end >= n_rows:
        raise ValueError(
            "Train/validation split produced empty train or validation segments. "
            "Adjust the dataset size or validation fraction."
        )
    train = frame.iloc[:train_end].copy()
    val = frame.iloc[train_end:].copy()
    return train, val


def build_walk_forward_splits(
    frame: pd.DataFrame,
    config: ExperimentConfig,
) -> list[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    n_rows = len(frame)
    test_size = int(n_rows * config.test_fraction)
    if test_size <= 0:
        raise ValueError("Walk-forward test fraction is too small for the dataset.")
    if config.n_splits <= 0:
        raise ValueError("Walk-forward requires at least one split.")
    if test_size * config.n_splits >= n_rows:
        raise ValueError(
            "Walk-forward configuration leaves no room for training data. "
            "Reduce n_splits or test_fraction."
        )

    first_test_start = n_rows - (test_size * config.n_splits)
    splits: list[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = []
    for fold_idx in range(config.n_splits):
        test_start = first_test_start + (fold_idx * test_size)
        test_end = test_start + test_size
        pre_test = frame.iloc[:test_start].copy()
        train, val = split_train_val(pre_test, config)
        test = frame.iloc[test_start:test_end].copy()
        splits.append((train, val, test))
    return splits


def build_tabular_dataset(frame: pd.DataFrame, config: ExperimentConfig) -> TabularDataset:
    supervised = build_supervised_frame(frame, config)
    train, val, test = split_timewise(supervised, config)
    return build_tabular_dataset_from_splits(train, val, test, config)


def build_tabular_dataset_from_splits(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    config: ExperimentConfig,
) -> TabularDataset:
    combined = pd.concat([train, val, test], axis=0)

    excluded = {
        config.timestamp_column,
        "target_regression",
        "target_classification",
    }
    features = [column for column in combined.columns if column not in excluded]

    target_name = "target_regression" if config.task == "regression" else "target_classification"
    return TabularDataset(
        x_train=train[features],
        x_val=val[features],
        x_test=test[features],
        y_train=train[target_name],
        y_val=val[target_name],
        y_test=test[target_name],
        test_timestamps=test[config.timestamp_column].reset_index(drop=True),
    )


def build_sequence_dataset(frame: pd.DataFrame, config: ExperimentConfig) -> SequenceDataset:
    supervised = build_supervised_frame(frame, config)
    train, val, test = split_timewise(supervised, config)
    return build_sequence_dataset_from_splits(train, val, test, config)


def build_sequence_dataset_from_splits(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    config: ExperimentConfig,
) -> SequenceDataset:
    supervised = pd.concat([train, val, test], axis=0).reset_index(drop=True)
    feature_columns = [
        column
        for column in supervised.columns
        if column not in {config.timestamp_column, "target_regression", "target_classification"}
    ]

    values = supervised[feature_columns].to_numpy(dtype=np.float32)
    targets = supervised["target_regression" if config.task == "regression" else "target_classification"].to_numpy()
    if config.task == "classification":
        targets = targets.astype(np.int64)
    else:
        targets = targets.astype(np.float32)

    train_len = len(train)
    val_len = len(val)
    train_boundary = train_len
    val_boundary = train_len + val_len

    x_train_list: list[np.ndarray] = []
    x_val_list: list[np.ndarray] = []
    x_test_list: list[np.ndarray] = []
    y_train_list: list[np.ndarray | float | int] = []
    y_val_list: list[np.ndarray | float | int] = []
    y_test_list: list[np.ndarray | float | int] = []

    for idx in range(config.window_size - 1, len(supervised)):
        start = idx - config.window_size + 1
        sample = values[start : idx + 1]
        target_value = targets[idx]
        if idx < train_boundary:
            x_train_list.append(sample)
            y_train_list.append(target_value)
        elif idx < val_boundary:
            x_val_list.append(sample)
            y_val_list.append(target_value)
        else:
            x_test_list.append(sample)
            y_test_list.append(target_value)

    if not x_train_list or not x_val_list or not x_test_list:
        feature_count = len(feature_columns)
        empty_x = np.empty((0, config.window_size, feature_count), dtype=np.float32)
        empty_y = np.empty((0,), dtype=targets.dtype)
        return SequenceDataset(
            x_train=empty_x,
            x_val=empty_x.copy(),
            x_test=empty_x.copy(),
            y_train=empty_y,
            y_val=empty_y.copy(),
            y_test=empty_y.copy(),
            feature_names=feature_columns,
            test_timestamps=np.asarray([], dtype="datetime64[ns]"),
        )

    x_train = np.asarray(x_train_list, dtype=np.float32)
    x_val = np.asarray(x_val_list, dtype=np.float32)
    x_test = np.asarray(x_test_list, dtype=np.float32)
    y_train = np.asarray(y_train_list)
    y_val = np.asarray(y_val_list)
    y_test = np.asarray(y_test_list)
    test_timestamps = test[config.timestamp_column].to_numpy()
    sequence_test_timestamps = test_timestamps[config.window_size - 1 :]

    scaler = StandardScaler()
    x_train_2d = x_train.reshape(-1, x_train.shape[-1])
    scaler.fit(x_train_2d)

    def _scale(array: np.ndarray) -> np.ndarray:
        original_shape = array.shape
        scaled = scaler.transform(array.reshape(-1, original_shape[-1]))
        return scaled.reshape(original_shape).astype(np.float32)

    return SequenceDataset(
        x_train=_scale(x_train),
        x_val=_scale(x_val),
        x_test=_scale(x_test),
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        feature_names=feature_columns,
        test_timestamps=sequence_test_timestamps,
    )
