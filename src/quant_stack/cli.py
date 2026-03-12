from __future__ import annotations

import argparse

from .config import ExperimentConfig
from .runner import format_results, run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark quantitative forecasting models.")
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--timestamp-column", required=True)
    parser.add_argument("--target-column", required=True)
    parser.add_argument("--task", choices=("regression", "classification"), default="regression")
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--window-size", type=int, default=32)
    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--walk-forward", action="store_true")
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--save-plots", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["linear_regression", "logistic_regression", "xgboost", "lstm", "transformer"],
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = ExperimentConfig(
        data_path=args.data_path,
        timestamp_column=args.timestamp_column,
        target_column=args.target_column,
        task=args.task,
        horizon=args.horizon,
        window_size=args.window_size,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
        walk_forward=args.walk_forward,
        n_splits=args.n_splits,
        test_fraction=args.test_fraction,
        save_plots=args.save_plots,
        output_dir=args.output_dir,
        models=tuple(args.models),
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
    )
    results = run_experiment(config)
    print(format_results(results))


if __name__ == "__main__":
    main()
