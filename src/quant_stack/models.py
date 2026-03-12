from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from xgboost import XGBClassifier, XGBRegressor
except ImportError:  # pragma: no cover
    XGBClassifier = None
    XGBRegressor = None

from .config import ExperimentConfig
from .metrics import classification_metrics, regression_metrics


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass(slots=True)
class FitResult:
    name: str
    metrics: dict[str, float]
    y_true: np.ndarray
    y_pred: np.ndarray
    y_score: np.ndarray | None = None


class TabularModelWrapper:
    def __init__(self, name: str, estimator) -> None:
        self.name = name
        self.estimator = estimator

    def fit_and_evaluate(self, train_x, train_y, test_x, test_y, task: str) -> FitResult:
        self.estimator.fit(train_x, train_y)
        predictions = self.estimator.predict(test_x)
        y_true = np.asarray(test_y)
        if task == "regression":
            predictions_array = np.asarray(predictions)
            metrics = regression_metrics(y_true, predictions_array)
            return FitResult(name=self.name, metrics=metrics, y_true=y_true, y_pred=predictions_array)
        else:
            score = None
            if hasattr(self.estimator, "predict_proba"):
                score = self.estimator.predict_proba(test_x)[:, 1]
            predictions_array = np.asarray(predictions)
            metrics = classification_metrics(y_true, predictions_array, score)
            return FitResult(
                name=self.name,
                metrics=metrics,
                y_true=y_true,
                y_pred=predictions_array,
                y_score=None if score is None else np.asarray(score),
            )


class LSTMNetwork(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, output_dim: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_dim, output_dim)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        sequence, _ = self.lstm(inputs)
        return self.head(sequence[:, -1, :])


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        positions = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        encoding = torch.zeros(max_len, d_model)
        encoding[:, 0::2] = torch.sin(positions * div_term)
        encoding[:, 1::2] = torch.cos(positions * div_term)
        self.register_buffer("encoding", encoding.unsqueeze(0))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.encoding[:, : inputs.size(1), :]


class TransformerNetwork(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_heads: int,
        num_layers: int,
        output_dim: int,
    ) -> None:
        super().__init__()
        self.projection = nn.Linear(input_dim, hidden_dim)
        self.position = PositionalEncoding(hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Linear(hidden_dim, output_dim)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        encoded = self.projection(inputs)
        encoded = self.position(encoded)
        transformed = self.encoder(encoded)
        return self.head(transformed[:, -1, :])


class SequenceModelWrapper:
    def __init__(self, name: str, model: nn.Module, config: ExperimentConfig) -> None:
        self.name = name
        self.model = model.to(_device())
        self.config = config

    def fit_and_evaluate(self, train_x, train_y, val_x, val_y, test_x, test_y, task: str) -> FitResult:
        if task == "regression":
            loss_fn = nn.MSELoss()
            output_dim = 1
            target_mean = float(np.mean(train_y))
            target_std = float(np.std(train_y))
            if target_std == 0.0:
                target_std = 1.0
            train_y = ((train_y - target_mean) / target_std).astype(np.float32)
            val_y = ((val_y - target_mean) / target_std).astype(np.float32)
        else:
            loss_fn = nn.BCEWithLogitsLoss()
            output_dim = 1
            target_mean = None
            target_std = None

        if getattr(self.model.head, "out_features", output_dim) != output_dim:
            raise ValueError("Sequence model output dimension mismatch.")

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate)

        train_loader = _sequence_loader(train_x, train_y, self.config.batch_size, task, shuffle=True)
        val_loader = _sequence_loader(val_x, val_y, self.config.batch_size, task, shuffle=False)
        best_state = None
        best_loss = float("inf")

        for _ in range(self.config.epochs):
            self.model.train()
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                predictions = self.model(batch_x)
                loss = loss_fn(predictions, batch_y)
                loss.backward()
                optimizer.step()

            val_loss = _evaluate_sequence_loss(self.model, val_loader, loss_fn)
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = {key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()}

        if best_state is not None:
            self.model.load_state_dict(best_state)

        predictions, probabilities = _predict_sequence(self.model, test_x, task)
        if task == "regression":
            predictions = (predictions * target_std) + target_mean
            metrics = regression_metrics(test_y, predictions)
            return FitResult(
                name=self.name,
                metrics=metrics,
                y_true=np.asarray(test_y),
                y_pred=np.asarray(predictions),
            )
        else:
            metrics = classification_metrics(test_y, predictions, probabilities)
            return FitResult(
                name=self.name,
                metrics=metrics,
                y_true=np.asarray(test_y),
                y_pred=np.asarray(predictions),
                y_score=None if probabilities is None else np.asarray(probabilities),
            )


def _sequence_loader(x, y, batch_size: int, task: str, shuffle: bool) -> DataLoader:
    x_tensor = torch.tensor(x, dtype=torch.float32)
    if task == "regression":
        y_tensor = torch.tensor(y, dtype=torch.float32).view(-1, 1)
    else:
        y_tensor = torch.tensor(y, dtype=torch.float32).view(-1, 1)
    dataset = TensorDataset(x_tensor.to(_device()), y_tensor.to(_device()))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _evaluate_sequence_loss(model: nn.Module, loader: DataLoader, loss_fn: nn.Module) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            predictions = model(batch_x)
            losses.append(loss_fn(predictions, batch_y).item())
    return float(np.mean(losses)) if losses else float("inf")


def _predict_sequence(model: nn.Module, test_x: np.ndarray, task: str) -> tuple[np.ndarray, np.ndarray | None]:
    model.eval()
    inputs = torch.tensor(test_x, dtype=torch.float32).to(_device())
    with torch.no_grad():
        outputs = model(inputs).squeeze(-1).detach().cpu().numpy()
    if task == "regression":
        return outputs, None
    probabilities = 1.0 / (1.0 + np.exp(-outputs))
    predictions = (probabilities >= 0.5).astype(int)
    return predictions, probabilities


def build_tabular_models(config: ExperimentConfig) -> list[TabularModelWrapper]:
    models: list[TabularModelWrapper] = []
    if "linear_regression" in config.models and config.task == "regression":
        models.append(
            TabularModelWrapper(
                "linear_regression",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("model", LinearRegression()),
                    ]
                ),
            )
        )
    if "logistic_regression" in config.models and config.task == "classification":
        models.append(
            TabularModelWrapper(
                "logistic_regression",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("model", LogisticRegression(max_iter=1000, random_state=config.random_state)),
                    ]
                ),
            )
        )
    if "xgboost" in config.models:
        if XGBClassifier is None or XGBRegressor is None:
            raise ImportError("xgboost is not installed. Install project dependencies before running xgboost.")
        if config.task == "regression":
            estimator = XGBRegressor(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=config.random_state,
            )
        else:
            estimator = XGBClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="logloss",
                random_state=config.random_state,
            )
        models.append(TabularModelWrapper("xgboost", estimator))
    return models


def build_sequence_models(input_dim: int, config: ExperimentConfig) -> list[SequenceModelWrapper]:
    models: list[SequenceModelWrapper] = []
    if "lstm" in config.models:
        models.append(
            SequenceModelWrapper(
                "lstm",
                LSTMNetwork(input_dim, config.hidden_dim, config.num_layers, 1),
                config,
            )
        )
    if "transformer" in config.models:
        hidden_dim = config.hidden_dim
        if hidden_dim % config.num_heads != 0:
            hidden_dim = ((hidden_dim // config.num_heads) + 1) * config.num_heads
        models.append(
            SequenceModelWrapper(
                "transformer",
                TransformerNetwork(input_dim, hidden_dim, config.num_heads, config.num_layers, 1),
                config,
            )
        )
    return models
