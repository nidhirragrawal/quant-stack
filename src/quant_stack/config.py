from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class ExperimentConfig:
    data_path: str
    timestamp_column: str
    target_column: str
    task: str = "regression"
    horizon: int = 1
    window_size: int = 32
    train_fraction: float = 0.7
    val_fraction: float = 0.15
    walk_forward: bool = False
    n_splits: int = 3
    test_fraction: float = 0.1
    save_plots: bool = True
    output_dir: str = "artifacts"
    lags: tuple[int, ...] = (1, 2, 3, 5, 10, 20)
    rolling_windows: tuple[int, ...] = (5, 10, 20)
    models: tuple[str, ...] = field(
        default_factory=lambda: (
            "linear_regression",
            "logistic_regression",
            "xgboost",
            "lstm",
            "transformer",
        )
    )
    epochs: int = 20
    batch_size: int = 64
    learning_rate: float = 1e-3
    hidden_dim: int = 64
    num_heads: int = 4
    num_layers: int = 2
    random_state: int = 42
