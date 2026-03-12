from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import mean

from .config import ExperimentConfig
from .data import (
    build_sequence_dataset,
    build_sequence_dataset_from_splits,
    build_supervised_frame,
    build_tabular_dataset,
    build_tabular_dataset_from_splits,
    build_walk_forward_splits,
    load_dataframe,
)
from .models import build_sequence_models, build_tabular_models
from .visualization import save_classification_plots, save_classification_summary_plot


def run_experiment(config: ExperimentConfig) -> list[dict[str, object]]:
    frame = load_dataframe(config)
    if config.walk_forward:
        return run_walk_forward_experiment(frame, config)

    tabular = build_tabular_dataset(frame, config)
    sequence = build_sequence_dataset(frame, config)
    return run_single_split(config, tabular, sequence)


def run_single_split(config: ExperimentConfig, tabular, sequence) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    plot_payloads: list[tuple[str, np.ndarray, np.ndarray, np.ndarray | None, object]] = []
    for model in build_tabular_models(config):
        if config.task == "classification":
            train_classes = Counter(tabular.y_train.tolist())
            if len(train_classes) < 2:
                results.append(
                    {
                        "model": model.name,
                        "skipped": True,
                        "reason": (
                            "training split contains only one class "
                            f"({dict(train_classes)})"
                        ),
                    }
                )
                continue
        fit_result = model.fit_and_evaluate(
            tabular.x_train,
            tabular.y_train,
            tabular.x_test,
            tabular.y_test,
            config.task,
        )
        results.append({"model": fit_result.name, "metrics": fit_result.metrics})
        if config.task == "classification":
            plot_payloads.append(
                (
                    fit_result.name,
                    fit_result.y_true,
                    fit_result.y_pred,
                    fit_result.y_score,
                    tabular.test_timestamps.to_numpy(),
                )
            )
    if len(sequence.x_train) and len(sequence.x_val) and len(sequence.x_test):
        input_dim = sequence.x_train.shape[-1]
        for model in build_sequence_models(input_dim, config):
            if config.task == "classification":
                train_classes = Counter(sequence.y_train.tolist())
                if len(train_classes) < 2:
                    results.append(
                        {
                            "model": model.name,
                            "skipped": True,
                            "reason": (
                                "training split contains only one class "
                                f"({dict(train_classes)})"
                            ),
                        }
                    )
                    continue
            fit_result = model.fit_and_evaluate(
                sequence.x_train,
                sequence.y_train,
                sequence.x_val,
                sequence.y_val,
                sequence.x_test,
                sequence.y_test,
                config.task,
            )
            results.append({"model": fit_result.name, "metrics": fit_result.metrics})
            if config.task == "classification":
                plot_payloads.append(
                    (
                        fit_result.name,
                        fit_result.y_true,
                        fit_result.y_pred,
                        fit_result.y_score,
                        sequence.test_timestamps,
                    )
                )
    if config.task == "classification" and config.save_plots:
        _save_split_classification_plots(config, "single_split", results, plot_payloads)
    return results


def run_walk_forward_experiment(frame, config: ExperimentConfig) -> list[dict[str, object]]:
    supervised = build_supervised_frame(frame, config)
    folds: list[dict[str, object]] = []
    for fold_number, (train, val, test) in enumerate(build_walk_forward_splits(supervised, config), start=1):
        tabular = build_tabular_dataset_from_splits(train, val, test, config)
        sequence = build_sequence_dataset_from_splits(train, val, test, config)
        folds.append(
            {
                "fold": fold_number,
                "train_rows": len(train),
                "val_rows": len(val),
                "test_rows": len(test),
                "results": run_single_split_for_fold(config, tabular, sequence, fold_number),
            }
        )
    return [{"walk_forward": {"folds": folds, "summary": summarize_walk_forward_results(folds)}}]


def run_single_split_for_fold(config: ExperimentConfig, tabular, sequence, fold_number: int) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    plot_payloads: list[tuple[str, np.ndarray, np.ndarray, np.ndarray | None, object]] = []
    for model in build_tabular_models(config):
        if config.task == "classification":
            train_classes = Counter(tabular.y_train.tolist())
            if len(train_classes) < 2:
                results.append(
                    {
                        "model": model.name,
                        "skipped": True,
                        "reason": (
                            "training split contains only one class "
                            f"({dict(train_classes)})"
                        ),
                    }
                )
                continue
        fit_result = model.fit_and_evaluate(
            tabular.x_train,
            tabular.y_train,
            tabular.x_test,
            tabular.y_test,
            config.task,
        )
        results.append({"model": fit_result.name, "metrics": fit_result.metrics})
        if config.task == "classification":
            plot_payloads.append(
                (
                    fit_result.name,
                    fit_result.y_true,
                    fit_result.y_pred,
                    fit_result.y_score,
                    tabular.test_timestamps.to_numpy(),
                )
            )

    if len(sequence.x_train) and len(sequence.x_val) and len(sequence.x_test):
        input_dim = sequence.x_train.shape[-1]
        for model in build_sequence_models(input_dim, config):
            if config.task == "classification":
                train_classes = Counter(sequence.y_train.tolist())
                if len(train_classes) < 2:
                    results.append(
                        {
                            "model": model.name,
                            "skipped": True,
                            "reason": (
                                "training split contains only one class "
                                f"({dict(train_classes)})"
                            ),
                        }
                    )
                    continue
            fit_result = model.fit_and_evaluate(
                sequence.x_train,
                sequence.y_train,
                sequence.x_val,
                sequence.y_val,
                sequence.x_test,
                sequence.y_test,
                config.task,
            )
            results.append({"model": fit_result.name, "metrics": fit_result.metrics})
            if config.task == "classification":
                plot_payloads.append(
                    (
                        fit_result.name,
                        fit_result.y_true,
                        fit_result.y_pred,
                        fit_result.y_score,
                        sequence.test_timestamps,
                    )
                )
    if config.task == "classification" and config.save_plots:
        _save_split_classification_plots(config, f"walk_forward/fold_{fold_number}", results, plot_payloads)
    return results


def summarize_walk_forward_results(folds: list[dict[str, object]]) -> list[dict[str, object]]:
    by_model: dict[str, list[dict[str, float]]] = {}
    for fold in folds:
        for result in fold["results"]:
            if result.get("skipped"):
                continue
            by_model.setdefault(result["model"], []).append(result["metrics"])

    summary: list[dict[str, object]] = []
    for model_name, metrics_list in by_model.items():
        metric_names = metrics_list[0].keys()
        summary.append(
            {
                "model": model_name,
                "folds_ran": len(metrics_list),
                "average_metrics": {
                    metric_name: mean(metrics[metric_name] for metrics in metrics_list)
                    for metric_name in metric_names
                },
            }
        )
    return summary


def _save_split_classification_plots(
    config: ExperimentConfig,
    split_name: str,
    results: list[dict[str, object]],
    plot_payloads: list[tuple[str, object, object, object, object]],
) -> None:
    output_root = Path(config.output_dir)
    for model_name, y_true, y_pred, y_score, timestamps in plot_payloads:
        paths = save_classification_plots(
            output_dir=str(output_root),
            split_name=split_name,
            model_name=model_name,
            y_true=y_true,
            y_pred=y_pred,
            y_score=y_score,
            timestamps=timestamps,
        )
        for result in results:
            if result.get("model") == model_name and not result.get("skipped"):
                result["plot_paths"] = paths
                break
    summary_path = save_classification_summary_plot(str(output_root), split_name, results)
    if summary_path is not None:
        results.append({"artifact": "classification_summary_plot", "path": summary_path})


def format_results(results: list[dict[str, object]]) -> str:
    return json.dumps(results, indent=2)
