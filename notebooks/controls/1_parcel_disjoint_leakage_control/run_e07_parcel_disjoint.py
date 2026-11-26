from __future__ import annotations

import json
import os
import runpy
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

_CLONE_DIR = Path(__file__).resolve().parent
for _extra in (_CLONE_DIR, _CLONE_DIR.parents[2] / "scripts"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from parcel_disjoint_protocol import grouped_meta_split_indices

from e07_dynamic_ensembler import (
    RouterConfig,
    build_router_features,
    classification_metrics,
    expected_calibration_error,
    fit_fixed_epochs,
    mix_probabilities,
    oracle_complementarity,
    predict_model,
    probability_diagnostics,
    routing_accuracy,
    train_model,
)


matplotlib.use("Agg")
sns.set_theme(style="whitegrid", context="talk")


SCENARIOS = {
    "S1_Regional": "Escenario_1_Regional",
    "S2_Spatial": "Escenario_2_Spatial",
    "S3_Temporal": "Escenario_3_Temporal",
}
SCENARIO_KEYS_ORDERED = list(SCENARIOS)
CLASS_NAMES = [f"Class {index}" for index in range(10)]
CLASS_NAMES_PLOT = CLASS_NAMES
COLORS = {
    "Sentinel expert": "#2563EB",
    "AlphaEarth expert": "#F28E2B",
    "Global late fusion": "#2CA25F",
    "E05 selected meta-learner": "#6B7280",
    "Dynamic router: probabilities": "#A78BFA",
    "Regularized router: probabilities": "#8B5CF6",
    "Dynamic router: context": "#7C3AED",
    "Regularized router: context": "#5B21B6",
    "Direct neural stacking control": "#DB2777",
}
TRAINING_CURVE_LABELS = {
    "direct_context": "Direct neural stacking",
    "dynamic_context": "Dynamic router (context)",
    "dynamic_probs": "Dynamic router (probs)",
    "regularized_probs": "Regularized router (probs)",
    "regularized_context": "Regularized router (selected)",
}


def _load_crop_name_lookup(workspace_root: Path) -> dict[int, str]:
    encoding_path = workspace_root / "data" / "encodings_en (1).py"
    if not encoding_path.exists():
        return {}
    try:
        crop_encoding = runpy.run_path(str(encoding_path))["CROP_ENCODING"]
    except Exception:
        return {}
    return {int(value): str(name) for name, value in crop_encoding.items()}


def _infer_class_names(
    context_frame: pd.DataFrame,
    y: np.ndarray,
    n_classes: int,
    workspace_root: Path,
) -> list[str]:
    if (
        "label_original_meta_sent" not in context_frame.columns
        or len(context_frame) != len(y)
    ):
        return CLASS_NAMES[:n_classes]
    lookup = _load_crop_name_lookup(workspace_root)
    tmp = pd.DataFrame(
        {
            "true_label": y.astype(int),
            "label_original_meta_sent": context_frame[
                "label_original_meta_sent"
            ].astype(int),
        }
    )
    names = []
    for class_index in range(n_classes):
        labels = tmp.loc[
            tmp["true_label"] == class_index, "label_original_meta_sent"
        ]
        if labels.empty:
            names.append(f"Class {class_index}")
            continue
        original_code = int(labels.mode().iloc[0])
        names.append(lookup.get(original_code, f"{original_code}"))
    return names


@dataclass
class E07Config:
    experiment_name: str = "E07_regularized_dynamic_ensembler"
    e05_experiment_name: str = "E05_contextual_meta_learner_benchmark"
    meta_select_size: float = 0.30
    seed: int = 42
    batch_size: int = 8192
    max_epochs: int = 80
    patience: int = 12
    hidden_dims: tuple[int, ...] = (128, 64)
    network_dropout: float = 0.15
    regularized_dropout_values: tuple[float, ...] = (0.10, 0.25, 0.40)
    regularized_penalty_values: tuple[float, ...] = (0.0, 0.01, 0.03)
    high_confidence_threshold: float = 0.90
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_meta_fit_rows: int = 0
    max_meta_select_rows: int = 0
    max_test_rows: int = 0
    bootstrap_iterations: int = 500
    save_full_predictions: bool = True
    device: str = "cuda"


def config_from_environment() -> E07Config:
    def tuple_of_floats(name: str, default: str) -> tuple[float, ...]:
        return tuple(
            float(value.strip())
            for value in os.environ.get(name, default).split(",")
            if value.strip()
        )

    device = os.environ.get(
        "E07_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"
    )
    return E07Config(
        experiment_name=os.environ.get(
            "E07_EXPERIMENT_NAME",
            "E07_regularized_dynamic_ensembler",
        ),
        e05_experiment_name=os.environ.get(
            "E07_E05_EXPERIMENT_NAME",
            "E05_contextual_meta_learner_benchmark",
        ),
        meta_select_size=float(os.environ.get("E07_META_SELECT_SIZE", "0.30")),
        seed=int(os.environ.get("E07_SEED", "42")),
        batch_size=int(os.environ.get("E07_BATCH_SIZE", "8192")),
        max_epochs=int(os.environ.get("E07_MAX_EPOCHS", "80")),
        patience=int(os.environ.get("E07_PATIENCE", "12")),
        network_dropout=float(
            os.environ.get("E07_NETWORK_DROPOUT", "0.15")
        ),
        regularized_dropout_values=tuple_of_floats(
            "E07_EXPERT_DROPOUTS", "0.10,0.25,0.40"
        ),
        regularized_penalty_values=tuple_of_floats(
            "E07_CONFIDENCE_PENALTIES", "0.0,0.01,0.03"
        ),
        high_confidence_threshold=float(
            os.environ.get("E07_HIGH_CONFIDENCE_THRESHOLD", "0.90")
        ),
        learning_rate=float(os.environ.get("E07_LEARNING_RATE", "0.001")),
        weight_decay=float(os.environ.get("E07_WEIGHT_DECAY", "0.0001")),
        max_meta_fit_rows=int(os.environ.get("E07_MAX_META_FIT_ROWS", "0")),
        max_meta_select_rows=int(
            os.environ.get("E07_MAX_META_SELECT_ROWS", "0")
        ),
        max_test_rows=int(os.environ.get("E07_MAX_TEST_ROWS", "0")),
        bootstrap_iterations=int(
            os.environ.get("E07_BOOTSTRAP_ITERATIONS", "500")
        ),
        save_full_predictions=bool(
            int(os.environ.get("E07_SAVE_FULL_PREDICTIONS", "1"))
        ),
        device=device,
    )


def _probability_matrix(frame: pd.DataFrame, prefix: str) -> np.ndarray:
    columns = sorted(
        [column for column in frame.columns if column.startswith(prefix)],
        key=lambda column: int(column.rsplit("_", 1)[-1]),
    )
    if not columns:
        raise KeyError(f"No probability columns with prefix {prefix}")
    return frame[columns].to_numpy(dtype=np.float32)


def _stratified_cap(
    indices: np.ndarray,
    labels: np.ndarray,
    cap: int,
    seed: int,
) -> np.ndarray:
    if cap <= 0 or len(indices) <= cap:
        return indices
    selected, _ = train_test_split(
        indices,
        train_size=cap,
        random_state=seed,
        stratify=labels[indices],
    )
    return np.sort(selected)


def _load_inputs(
    workspace_root: Path,
    scenario_key: str,
    e05_experiment_name: str,
) -> dict[str, object]:
    e05_root = (
        workspace_root
        / "output"
        / "experiments"
        / e05_experiment_name
        / scenario_key
    )
    pred_dir = e05_root / "predictions"
    diag_dir = e05_root / "diagnostics"
    report_dir = e05_root / "reports"
    required = [
        pred_dir / "preds_sentinel_val.csv",
        pred_dir / "preds_alpha_val.csv",
        pred_dir / "preds_sentinel_test.csv",
        pred_dir / "preds_alpha_test.csv",
        pred_dir / "meta_test_probabilities_all_candidates.npz",
        diag_dir / "e05_val_meta_context.csv.gz",
        diag_dir / "e05_test_meta_context.csv.gz",
        report_dir / "benchmark_summary_test.csv",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "E07 requires completed E05 artifacts:\n" + "\n".join(missing)
        )
    sent_val_frame = pd.read_csv(required[0])
    alpha_val_frame = pd.read_csv(required[1])
    sent_test_frame = pd.read_csv(required[2])
    alpha_test_frame = pd.read_csv(required[3])
    context_columns = [
        "parcel_id",
        "year",
        "label_original_meta_sent",
        "total_pixels_reconstructed_meta_recon",
        "total_pixels_parcel_meta_sent",
        "pixels_count_meta_sent",
        "dominant_pixels_meta_recon",
        "dominant_pixel_share_meta_recon",
        "is_reconstructed_meta_recon",
        "sent_std_mean_all",
        "sent_std_max_all",
        "alph_std_mean_all",
        "alph_std_max_all",
        "true_label",
        "sent_conf",
        "sent_margin",
        "sent_entropy",
        "alpha_conf",
        "alpha_margin",
        "alpha_entropy",
    ]
    val_header = pd.read_csv(required[5], nrows=0).columns
    test_header = pd.read_csv(required[6], nrows=0).columns
    val_context = pd.read_csv(
        required[5],
        usecols=[column for column in context_columns if column in val_header],
    )
    test_context = pd.read_csv(
        required[6],
        usecols=[column for column in context_columns if column in test_header],
    )
    y_val = sent_val_frame["true_label"].to_numpy(dtype=np.int64)
    y_test = sent_test_frame["true_label"].to_numpy(dtype=np.int64)
    if not np.array_equal(
        y_val, alpha_val_frame["true_label"].to_numpy(dtype=np.int64)
    ):
        raise AssertionError("Sentinel and AlphaEarth validation rows differ")
    if not np.array_equal(
        y_test, alpha_test_frame["true_label"].to_numpy(dtype=np.int64)
    ):
        raise AssertionError("Sentinel and AlphaEarth test rows differ")
    if not np.array_equal(y_val, val_context["true_label"].to_numpy()):
        raise AssertionError("Validation context order differs from predictions")
    if not np.array_equal(y_test, test_context["true_label"].to_numpy()):
        raise AssertionError("Test context order differs from predictions")

    e05_benchmark = pd.read_csv(required[7])
    e05_selected_row = e05_benchmark[
        e05_benchmark["selected_by_val"].fillna(False).astype(bool)
    ]
    if e05_selected_row.empty:
        raise AssertionError("E05 selected model was not recorded")
    e05_selected_candidate = str(
        e05_selected_row.iloc[0]["model"]
    ).replace("MetaLearner_", "")
    e05_probabilities = np.load(required[4])
    if e05_selected_candidate not in e05_probabilities.files:
        raise KeyError(
            f"E05 probability archive lacks {e05_selected_candidate}"
        )
    return {
        "sentinel_val": _probability_matrix(
            sent_val_frame, "prob_sentinel_class_"
        ),
        "alpha_val": _probability_matrix(
            alpha_val_frame, "prob_alpha_class_"
        ),
        "sentinel_test": _probability_matrix(
            sent_test_frame, "prob_sentinel_class_"
        ),
        "alpha_test": _probability_matrix(
            alpha_test_frame, "prob_alpha_class_"
        ),
        "y_val": y_val,
        "y_test": y_test,
        "context_val": val_context,
        "context_test": test_context,
        "e05_selected_candidate": e05_selected_candidate,
        "e05_selected_test_probs": e05_probabilities[
            e05_selected_candidate
        ].astype(np.float32),
        "class_names": _infer_class_names(
            test_context,
            y_test,
            _probability_matrix(sent_test_frame, "prob_sentinel_class_").shape[1],
            workspace_root,
        ),
    }


def _candidate_config(
    config: E07Config,
    name: str,
    *,
    model_type: str = "router",
    expert_dropout: float = 0.0,
    confidence_penalty: float = 0.0,
    seed_offset: int = 0,
) -> RouterConfig:
    return RouterConfig(
        name=name,
        model_type=model_type,
        hidden_dims=config.hidden_dims,
        network_dropout=config.network_dropout,
        expert_dropout=expert_dropout,
        high_confidence_penalty=confidence_penalty,
        high_confidence_threshold=config.high_confidence_threshold,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        batch_size=config.batch_size,
        max_epochs=config.max_epochs,
        patience=config.patience,
        seed=config.seed + seed_offset,
    )


def _best_global_weight(
    sentinel_probs: np.ndarray,
    alpha_probs: np.ndarray,
    y_true: np.ndarray,
) -> tuple[float, float]:
    weights = np.linspace(0.0, 1.0, 101)
    scores = [
        f1_score(
            y_true,
            mix_probabilities(
                sentinel_probs,
                alpha_probs,
                np.full(len(y_true), 1.0 - sentinel_weight),
            ).argmax(axis=1),
            average="macro",
        )
        for sentinel_weight in weights
    ]
    best = int(np.argmax(scores))
    return float(weights[best]), float(scores[best])


def _save_model(path: Path, result) -> None:
    state = {
        key: value.detach().cpu()
        for key, value in result.state_dict.items()
    }
    torch.save(
        {
            "config": asdict(result.config),
            "state_dict": state,
            "scaler_mean": result.scaler_mean,
            "scaler_scale": result.scaler_scale,
            "input_columns": result.input_columns,
            "best_epoch": result.best_epoch,
            "best_macro_f1": result.best_macro_f1,
        },
        path,
    )


def _bin_summary(
    values: pd.Series,
    bins: int,
    labels: list[str],
    y_true: np.ndarray,
    sentinel_probs: np.ndarray,
    alpha_probs: np.ndarray,
    selected_probs: np.ndarray,
    gate: np.ndarray,
    variable: str,
) -> pd.DataFrame:
    numeric_values = pd.to_numeric(values, errors="coerce")
    categories = pd.qcut(
        numeric_values,
        q=bins,
        duplicates="drop",
    )
    rows = []
    for order, interval in enumerate(categories.cat.categories, start=1):
        mask = categories.eq(interval).to_numpy()
        if not mask.any():
            continue
        sent_f1 = f1_score(
            y_true[mask],
            sentinel_probs[mask].argmax(axis=1),
            average="macro",
        )
        selected_f1 = f1_score(
            y_true[mask],
            selected_probs[mask].argmax(axis=1),
            average="macro",
        )
        label = labels[order - 1]
        rows.append(
            {
                "variable": variable,
                "bin_order": order,
                "bin": label,
                "interval": str(interval),
                "lower_bound": float(interval.left),
                "upper_bound": float(interval.right),
                "n": int(mask.sum()),
                "mean_alpha_gate": float(np.nanmean(gate[mask])),
                "sentinel_macro_f1": float(sent_f1),
                "selected_macro_f1": float(selected_f1),
                "delta_macro_f1": float(selected_f1 - sent_f1),
                "sentinel_accuracy": float(
                    (
                        sentinel_probs[mask].argmax(axis=1)
                        == y_true[mask]
                    ).mean()
                ),
                "alpha_accuracy": float(
                    (
                        alpha_probs[mask].argmax(axis=1)
                        == y_true[mask]
                    ).mean()
                ),
                "selected_accuracy": float(
                    (
                        selected_probs[mask].argmax(axis=1)
                        == y_true[mask]
                    ).mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def _context_reports(
    scenario_key: str,
    context: pd.DataFrame,
    y_true: np.ndarray,
    sentinel_probs: np.ndarray,
    alpha_probs: np.ndarray,
    selected_probs: np.ndarray,
    gate: np.ndarray,
) -> dict[str, pd.DataFrame]:
    sent_conf = probability_diagnostics(sentinel_probs)["confidence"]
    parcel_source = next(
        (
            column
            for column in [
                "total_pixels_reconstructed_meta_recon",
                "total_pixels_parcel_meta_sent",
                "pixels_count_meta_sent",
                "dominant_pixels_meta_recon",
            ]
            if column in context.columns
        ),
        None,
    )
    parcel_pixels = (
        context[parcel_source]
        if parcel_source
        else pd.Series(np.ones(len(context)))
    )
    reports = {
        "confidence": _bin_summary(
            pd.Series(sent_conf),
            10,
            [f"D{i}" for i in range(1, 11)],
            y_true,
            sentinel_probs,
            alpha_probs,
            selected_probs,
            gate,
            "sentinel_confidence",
        ),
        "parcel": _bin_summary(
            parcel_pixels,
            5,
            [f"Q{i}" for i in range(1, 6)],
            y_true,
            sentinel_probs,
            alpha_probs,
            selected_probs,
            gate,
            "parcel_pixels",
        ),
        "sentinel_std": _bin_summary(
            context.get("sent_std_mean_all", pd.Series(np.zeros(len(context)))),
            5,
            [f"Q{i}" for i in range(1, 6)],
            y_true,
            sentinel_probs,
            alpha_probs,
            selected_probs,
            gate,
            "sentinel_std",
        ),
    }
    crop_rows = []
    sentinel_pred = sentinel_probs.argmax(axis=1)
    selected_pred = selected_probs.argmax(axis=1)
    for class_index, crop in enumerate(CLASS_NAMES):
        mask = y_true == class_index
        crop_rows.append(
            {
                "scenario_key": scenario_key,
                "class_index": class_index,
                "crop": crop,
                "n": int(mask.sum()),
                "mean_alpha_gate": float(np.nanmean(gate[mask])),
                "sentinel_f1": float(
                    f1_score(
                        y_true == class_index,
                        sentinel_pred == class_index,
                    )
                ),
                "selected_f1": float(
                    f1_score(
                        y_true == class_index,
                        selected_pred == class_index,
                    )
                ),
            }
        )
    crop = pd.DataFrame(crop_rows)
    crop["delta_f1"] = crop["selected_f1"] - crop["sentinel_f1"]
    reports["crop"] = crop
    for frame in reports.values():
        frame["scenario_key"] = scenario_key
    return reports


def _bootstrap_e07_audit(
    scenario_key: str,
    report_dir: Path,
    y_true: np.ndarray,
    probability_by_candidate: dict[str, np.ndarray],
    selected_router: str,
    *,
    iterations: int,
    seed: int,
) -> None:
    """Bootstrap final test metrics without changing model selection.

    The resampling unit is the reconstructed parcel-year row. This is a
    post-hoc uncertainty audit over the fixed test predictions, not a new
    model-selection step.
    """
    if iterations <= 0:
        return
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    n = len(y_true)
    predictions = {
        name: probs.argmax(axis=1)
        for name, probs in probability_by_candidate.items()
    }
    macro_rows = []
    rescue_rows = []
    recall_rows = []
    sentinel_pred = predictions["sentinel_expert"]
    selected_pred = predictions[selected_router]
    class_indices = np.arange(len(CLASS_NAMES))
    for boot_index in range(iterations):
        indices = rng.integers(0, n, size=n)
        boot_y = y_true[indices]
        for name, pred in predictions.items():
            boot_pred = pred[indices]
            macro_rows.append(
                {
                    "scenario_key": scenario_key,
                    "bootstrap": boot_index,
                    "candidate": name,
                    "macro_f1": f1_score(
                        boot_y, boot_pred, average="macro"
                    ),
                }
            )
        boot_sentinel = sentinel_pred[indices]
        boot_selected = selected_pred[indices]
        rescued = (boot_sentinel != boot_y) & (boot_selected == boot_y)
        harmed = (boot_sentinel == boot_y) & (boot_selected != boot_y)
        rescue_rows.append(
            {
                "scenario_key": scenario_key,
                "bootstrap": boot_index,
                "candidate": selected_router,
                "rescued_rate": float(rescued.mean()),
                "harmed_rate": float(harmed.mean()),
                "net_rescue_rate": float(rescued.mean() - harmed.mean()),
                "rescued_count": int(rescued.sum()),
                "harmed_count": int(harmed.sum()),
            }
        )
        for class_index, crop in enumerate(CLASS_NAMES):
            mask = boot_y == class_index
            if not mask.any():
                continue
            sent_recall = float((boot_sentinel[mask] == class_index).mean())
            router_recall = float((boot_selected[mask] == class_index).mean())
            recall_rows.append(
                {
                    "scenario_key": scenario_key,
                    "bootstrap": boot_index,
                    "class_index": int(class_index),
                    "crop": crop,
                    "sentinel_recall": sent_recall,
                    "selected_router_recall": router_recall,
                    "delta_recall": router_recall - sent_recall,
                }
            )

    macro = pd.DataFrame(macro_rows)
    macro_summary = (
        macro.groupby(["scenario_key", "candidate"], as_index=False)
        .agg(
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_ci95_low=("macro_f1", lambda x: np.quantile(x, 0.025)),
            macro_f1_ci95_high=("macro_f1", lambda x: np.quantile(x, 0.975)),
        )
        .sort_values("macro_f1_mean", ascending=False)
    )
    macro.to_csv(
        report_dir / "e07_bootstrap_macro_f1_samples.csv", index=False
    )
    macro_summary.to_csv(
        report_dir / "e07_bootstrap_macro_f1_summary.csv", index=False
    )

    rescue = pd.DataFrame(rescue_rows)
    rescue_summary = (
        rescue.groupby(["scenario_key", "candidate"], as_index=False)
        .agg(
            rescued_rate_mean=("rescued_rate", "mean"),
            rescued_rate_ci95_low=(
                "rescued_rate",
                lambda x: np.quantile(x, 0.025),
            ),
            rescued_rate_ci95_high=(
                "rescued_rate",
                lambda x: np.quantile(x, 0.975),
            ),
            harmed_rate_mean=("harmed_rate", "mean"),
            harmed_rate_ci95_low=(
                "harmed_rate",
                lambda x: np.quantile(x, 0.025),
            ),
            harmed_rate_ci95_high=(
                "harmed_rate",
                lambda x: np.quantile(x, 0.975),
            ),
            net_rescue_rate_mean=("net_rescue_rate", "mean"),
            net_rescue_rate_ci95_low=(
                "net_rescue_rate",
                lambda x: np.quantile(x, 0.025),
            ),
            net_rescue_rate_ci95_high=(
                "net_rescue_rate",
                lambda x: np.quantile(x, 0.975),
            ),
        )
    )
    rescue.to_csv(
        report_dir / "e07_bootstrap_rescue_harm_samples.csv", index=False
    )
    rescue_summary.to_csv(
        report_dir / "e07_bootstrap_rescue_harm_summary.csv", index=False
    )

    recall = pd.DataFrame(recall_rows)
    recall_summary = (
        recall.groupby(["scenario_key", "class_index", "crop"], as_index=False)
        .agg(
            sentinel_recall_mean=("sentinel_recall", "mean"),
            selected_router_recall_mean=("selected_router_recall", "mean"),
            delta_recall_mean=("delta_recall", "mean"),
            delta_recall_ci95_low=(
                "delta_recall",
                lambda x: np.quantile(x, 0.025),
            ),
            delta_recall_ci95_high=(
                "delta_recall",
                lambda x: np.quantile(x, 0.975),
            ),
        )
        .sort_values("delta_recall_mean", ascending=False)
    )
    recall.to_csv(
        report_dir / "e07_bootstrap_class_recall_samples.csv", index=False
    )
    recall_summary.to_csv(
        report_dir / "e07_bootstrap_class_recall_summary.csv", index=False
    )


def _plot_scenario(
    scenario_key: str,
    figure_dir: Path,
    metrics: pd.DataFrame,
    histories: pd.DataFrame,
    complementarity: pd.DataFrame,
    routing: pd.DataFrame,
    context_reports: dict[str, pd.DataFrame],
    y_test: np.ndarray,
    sentinel_probs: np.ndarray,
    selected_probs: np.ndarray,
    calibration: dict[str, pd.DataFrame],
    best_regularized_name: str,
) -> None:
    display_names = {
        "sentinel_expert": "Sentinel expert",
        "alphaearth_expert": "AlphaEarth expert",
        "global_late_fusion": "Global late fusion",
        "e05_selected_meta_learner": "E05 selected meta-learner",
        "dynamic_probs": "Dynamic router: probabilities",
        "regularized_probs": "Regularized router: probabilities",
        "dynamic_context": "Dynamic router: context",
        "regularized_context": "Regularized router: context",
        "direct_context": "Direct neural stacking control",
    }
    plot_metrics = metrics.copy()
    plot_metrics["display"] = plot_metrics["candidate"].map(display_names)
    plot_metrics = plot_metrics.sort_values("macro_f1")
    figure, axis = plt.subplots(figsize=(13, 8))
    bars = axis.barh(
        plot_metrics["display"],
        plot_metrics["macro_f1"],
        color=[
            COLORS.get(name, "#64748B") for name in plot_metrics["display"]
        ],
    )
    lower = max(0.5, float(plot_metrics["macro_f1"].min() - 0.03))
    axis.set_xlim(lower, 1.0)
    axis.set_xlabel("Macro-F1 on test")
    axis.set_title(
        f"E07 dynamic neural ensembling - {scenario_key}\n"
        "Router hyperparameters selected only on meta_select"
    )
    for bar, score, selected in zip(
        bars,
        plot_metrics["macro_f1"],
        plot_metrics["selected_by_validation"],
    ):
        axis.text(
            score + 0.002,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.4f}" + (" [VAL]" if selected else ""),
            va="center",
            fontsize=10,
            fontweight="bold" if selected else "normal",
        )
        if selected:
            bar.set_edgecolor("#111827")
            bar.set_linewidth(2)
    sns.despine()
    figure.tight_layout()
    figure.savefig(
        figure_dir / "e07_models_test_macro_f1.png",
        dpi=340,
        bbox_inches="tight",
    )
    plt.close(figure)

    training_plot = histories.copy()
    selected_curve_names = {
        "direct_context",
        "dynamic_context",
        "dynamic_probs",
        "regularized_probs",
        best_regularized_name,
    }
    training_plot = training_plot[training_plot["candidate"].isin(selected_curve_names)].copy()
    training_plot["candidate_label"] = training_plot["candidate"].map(
        {
            **TRAINING_CURVE_LABELS,
            best_regularized_name: TRAINING_CURVE_LABELS["regularized_context"],
        }
    ).fillna(training_plot["candidate"])

    figure, axes = plt.subplots(1, 2, figsize=(18, 7))
    for candidate, frame in training_plot.groupby("candidate_label"):
        axes[0].plot(
            frame["epoch"],
            frame["val_macro_f1"],
            label=candidate,
            alpha=0.90,
            linewidth=2.2,
        )
        axes[1].plot(
            frame["epoch"],
            frame["train_loss"],
            label=candidate,
            alpha=0.90,
            linewidth=2.2,
        )
    axes[0].set_title("Validation Macro-F1")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Macro-F1")
    axes[1].set_title("Training loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("NLL / cross-entropy")
    axes[1].legend(
        bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9
    )
    figure.suptitle(f"E07 training dynamics - {scenario_key}")
    sns.despine()
    figure.tight_layout()
    figure.savefig(
        figure_dir / "e07_training_curves.png",
        dpi=330,
        bbox_inches="tight",
    )
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    comp = complementarity.set_index("group")["percentage"]
    axes[0].bar(
        comp.index,
        comp.values,
        color=["#16A34A", "#2563EB", "#F28E2B", "#64748B"],
    )
    axes[0].set_ylabel("Test samples (%)")
    axes[0].set_title("Oracle complementarity of the two experts")
    axes[0].tick_params(axis="x", rotation=20)
    route = routing.sort_values("routing_accuracy")
    axes[1].barh(
        route["candidate"],
        route["routing_accuracy"],
        color="#7C3AED",
    )
    axes[1].set_xlim(0, 1)
    axes[1].set_xlabel("Correct expert selected when exactly one is correct")
    axes[1].set_title("Routing accuracy")
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.3f", padding=3)
    figure.suptitle(f"E07 oracle headroom and routing quality - {scenario_key}")
    sns.despine()
    figure.tight_layout()
    figure.savefig(
        figure_dir / "e07_oracle_and_routing.png",
        dpi=330,
        bbox_inches="tight",
    )
    plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(18, 13))
    for axis, key, title in [
        (
            axes[0, 0],
            "confidence",
            "Sentinel-confidence decile\nD1 = lowest Sentinel confidence",
        ),
        (
            axes[0, 1],
            "parcel",
            "Reconstructed parcel-size quintile\nQ1 = smallest parcels",
        ),
        (
            axes[1, 0],
            "sentinel_std",
            "Sentinel STD quintile\nQ5 = highest temporal/spatial dispersion",
        ),
    ]:
        frame = context_reports[key]
        bars = axis.bar(
            frame["bin"],
            frame["mean_alpha_gate"],
            color="#F28E2B",
            alpha=0.85,
            label="Mean AlphaEarth gate",
        )
        second = axis.twinx()
        second.plot(
            frame["bin"],
            frame["delta_macro_f1"],
            color="#2563EB",
            marker="o",
            linewidth=2,
            label="Macro-F1 gain over Sentinel",
        )
        axis.set_title(title)
        axis.set_ylabel("Mean AlphaEarth gate")
        second.set_ylabel("Macro-F1 gain")
        handles = [bars, second.lines[0]]
        axis.legend(
            handles,
            ["Mean AlphaEarth gate", "Macro-F1 gain over Sentinel"],
            loc="best",
            fontsize=9,
        )
    crop = context_reports["crop"].sort_values("mean_alpha_gate")
    scatter = axes[1, 1].scatter(
        crop["mean_alpha_gate"],
        crop["crop"],
        c=crop["delta_f1"],
        s=np.clip(crop["n"] / crop["n"].max() * 500, 60, 500),
        cmap="RdYlGn",
        edgecolor="#111827",
    )
    axes[1, 1].set_xlabel("Mean AlphaEarth gate")
    axes[1, 1].set_title("Crop-specific routing; color = F1 gain")
    figure.colorbar(scatter, ax=axes[1, 1], label="F1 gain over Sentinel")
    figure.suptitle(f"E07 learned gate diagnostics - {scenario_key}")
    figure.tight_layout()
    figure.savefig(
        figure_dir / "e07_gate_context_dashboard.png",
        dpi=340,
        bbox_inches="tight",
    )
    plt.close(figure)

    labels = np.arange(len(CLASS_NAMES))
    sent_cm = confusion_matrix(
        y_test,
        sentinel_probs.argmax(axis=1),
        labels=labels,
        normalize="true",
    )
    selected_cm = confusion_matrix(
        y_test,
        selected_probs.argmax(axis=1),
        labels=labels,
        normalize="true",
    )
    delta = (selected_cm - sent_cm) * 100.0
    limit = max(1.0, float(np.abs(delta).max()))
    figure, axes = plt.subplots(1, 3, figsize=(27, 9.2))
    sns.heatmap(
        sent_cm,
        annot=True,
        fmt=".1%",
        annot_kws={"fontsize": 9},
        cmap="Blues",
        vmin=0,
        vmax=1,
        xticklabels=CLASS_NAMES_PLOT,
        yticklabels=CLASS_NAMES_PLOT,
        ax=axes[0],
        cbar=False,
        square=True,
    )
    sns.heatmap(
        selected_cm,
        annot=True,
        fmt=".1%",
        annot_kws={"fontsize": 9},
        cmap="Purples",
        vmin=0,
        vmax=1,
        xticklabels=CLASS_NAMES_PLOT,
        yticklabels=CLASS_NAMES_PLOT,
        ax=axes[1],
        cbar=False,
        square=True,
    )
    sns.heatmap(
        delta,
        annot=True,
        fmt="+.2f",
        annot_kws={"fontsize": 8.5},
        cmap="RdYlGn",
        center=0,
        vmin=-limit,
        vmax=limit,
        xticklabels=CLASS_NAMES_PLOT,
        yticklabels=CLASS_NAMES_PLOT,
        ax=axes[2],
        cbar_kws={"label": "E07 regularized router - Sentinel (pp)"},
        square=True,
    )
    for axis, title in zip(
        axes,
        [
            "Sentinel",
            "E07 regularized router",
            "Difference (row-normalized, percentage points)",
        ],
    ):
        axis.set_title(title)
        axis.set_xlabel("Predicted crop")
        axis.set_ylabel("True crop")
        axis.tick_params(axis="x", rotation=45, labelsize=8.0)
        axis.tick_params(axis="y", rotation=0, labelsize=8.0)
    figure.suptitle(f"E07 confusion audit - {scenario_key}")
    figure.tight_layout(rect=[0.065, 0.0, 0.985, 0.96], w_pad=3.2)
    figure.savefig(
        figure_dir / "e07_confusion_selected_vs_sentinel.png",
        dpi=350,
        bbox_inches="tight",
    )
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 7))
    for name, frame in calibration.items():
        axis.plot(
            frame["confidence"],
            frame["accuracy"],
            marker="o",
            label=name,
        )
    axis.plot([0, 1], [0, 1], "--", color="#111827")
    axis.set_xlabel("Mean predicted confidence")
    axis.set_ylabel("Observed accuracy")
    axis.set_title(f"E07 reliability diagram - {scenario_key}")
    axis.legend()
    sns.despine()
    figure.tight_layout()
    figure.savefig(
        figure_dir / "e07_calibration_selected.png",
        dpi=330,
        bbox_inches="tight",
    )
    plt.close(figure)


def run_scenario(
    workspace_root: str | Path,
    scenario_key: str,
    config: E07Config | None = None,
) -> dict[str, object]:
    if scenario_key not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario_key}")
    workspace_root = Path(workspace_root).resolve()
    config = config or config_from_environment()
    output_root = (
        workspace_root
        / "output"
        / "experiments"
        / config.experiment_name
        / scenario_key
    )
    directories = {
        name: output_root / name
        for name in ["models", "predictions", "reports", "figures"]
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    print("=" * 90)
    print(f"E07 regularized dynamic neural ensembler: {scenario_key}")
    print("Device:", config.device)
    print("Output:", output_root)
    print("=" * 90)

    inputs = _load_inputs(
        workspace_root,
        scenario_key,
        config.e05_experiment_name,
    )
    sentinel_val = inputs["sentinel_val"]
    alpha_val = inputs["alpha_val"]
    sentinel_test = inputs["sentinel_test"]
    alpha_test = inputs["alpha_test"]
    y_val = inputs["y_val"]
    y_test = inputs["y_test"]
    context_val = inputs["context_val"]
    context_test = inputs["context_test"]
    global CLASS_NAMES, CLASS_NAMES_PLOT
    CLASS_NAMES = list(inputs.get("class_names", CLASS_NAMES))
    CLASS_NAMES_PLOT = CLASS_NAMES
    pd.DataFrame(
        {
            "class_index": np.arange(len(CLASS_NAMES)),
            "crop_name": CLASS_NAMES,
        }
    ).to_csv(
        directories["reports"] / "e07_class_names.csv",
        index=False,
    )

    if config.max_test_rows > 0 and len(y_test) > config.max_test_rows:
        test_indices = _stratified_cap(
            np.arange(len(y_test)),
            y_test,
            config.max_test_rows,
            config.seed + 900,
        )
        sentinel_test = sentinel_test[test_indices]
        alpha_test = alpha_test[test_indices]
        y_test = y_test[test_indices]
        context_test = context_test.iloc[test_indices].reset_index(drop=True)
        inputs["e05_selected_test_probs"] = inputs[
            "e05_selected_test_probs"
        ][test_indices]

    features_val_probs = build_router_features(
        sentinel_val, alpha_val, include_context=False
    )
    features_test_probs = build_router_features(
        sentinel_test, alpha_test, include_context=False
    )
    features_val_context = build_router_features(
        sentinel_val, alpha_val, context_val, include_context=True
    )
    features_test_context = build_router_features(
        sentinel_test, alpha_test, context_test, include_context=True
    )
    pd.DataFrame(
        {
            "feature": features_val_context.columns,
            "feature_space": [
                "probabilities"
                if column in features_val_probs.columns
                else "explicit_context"
                for column in features_val_context.columns
            ],
        }
    ).to_csv(
        directories["reports"] / "e07_feature_dictionary.csv",
        index=False,
    )

    meta_fit, meta_select = grouped_meta_split_indices(
        context_val,
        y_val,
        select_size=config.meta_select_size,
        seed=config.seed,
    )
    fit_parcels = set(context_val.iloc[meta_fit]["parcel_id"].astype(str))
    select_parcels = set(context_val.iloc[meta_select]["parcel_id"].astype(str))
    if fit_parcels & select_parcels:
        raise AssertionError("P1 E07 meta_fit/meta_select parcel overlap")
    meta_fit = _stratified_cap(
        np.sort(meta_fit),
        y_val,
        config.max_meta_fit_rows,
        config.seed + 1,
    )
    meta_select = _stratified_cap(
        np.sort(meta_select),
        y_val,
        config.max_meta_select_rows,
        config.seed + 2,
    )
    pd.DataFrame(
        [
            {"split": "meta_fit", "n": len(meta_fit)},
            {"split": "meta_select", "n": len(meta_select)},
            {"split": "test", "n": len(y_test)},
        ]
    ).to_csv(
        directories["reports"] / "e07_meta_split_summary.csv",
        index=False,
    )

    fixed_candidates = [
        (
            _candidate_config(config, "dynamic_probs", seed_offset=10),
            features_val_probs,
            features_test_probs,
        ),
        (
            _candidate_config(
                config,
                "regularized_probs",
                expert_dropout=0.25,
                confidence_penalty=0.01,
                seed_offset=20,
            ),
            features_val_probs,
            features_test_probs,
        ),
        (
            _candidate_config(config, "dynamic_context", seed_offset=30),
            features_val_context,
            features_test_context,
        ),
        (
            _candidate_config(
                config,
                "direct_context",
                model_type="direct",
                seed_offset=40,
            ),
            features_val_context,
            features_test_context,
        ),
    ]
    regularized_grid = []
    offset = 100
    for dropout in config.regularized_dropout_values:
        for penalty in config.regularized_penalty_values:
            name = (
                f"regularized_context_drop{dropout:.2f}"
                f"_pen{penalty:.3f}"
            )
            regularized_grid.append(
                (
                    _candidate_config(
                        config,
                        name,
                        expert_dropout=dropout,
                        confidence_penalty=penalty,
                        seed_offset=offset,
                    ),
                    features_val_context,
                    features_test_context,
                )
            )
            offset += 1

    selection_results = {}
    histories = []
    selection_rows = []
    for candidate_config, feature_frame, _ in [
        *fixed_candidates,
        *regularized_grid,
    ]:
        print(
            f"\nTraining {candidate_config.name}: "
            f"dropout={candidate_config.expert_dropout}, "
            f"penalty={candidate_config.high_confidence_penalty}"
        )
        result = train_model(
            candidate_config,
            feature_frame.iloc[meta_fit],
            sentinel_val[meta_fit],
            alpha_val[meta_fit],
            y_val[meta_fit],
            feature_frame.iloc[meta_select],
            sentinel_val[meta_select],
            alpha_val[meta_select],
            y_val[meta_select],
            config.device,
        )
        selection_results[candidate_config.name] = result
        history = result.history.copy()
        history["phase"] = "meta_fit_meta_select"
        histories.append(history)
        selection_rows.append(
            {
                **result.metadata(),
                "scenario_key": scenario_key,
                "feature_count": feature_frame.shape[1],
            }
        )
        print(
            f"  best epoch={result.best_epoch}, "
            f"meta_select Macro-F1={result.best_macro_f1:.6f}"
        )

    selection_frame = pd.DataFrame(selection_rows).sort_values(
        "best_macro_f1", ascending=False
    )
    selection_frame.to_csv(
        directories["reports"] / "e07_candidate_validation_scores.csv",
        index=False,
    )
    all_histories = pd.concat(histories, ignore_index=True)
    all_histories.to_csv(
        directories["reports"] / "e07_training_history.csv",
        index=False,
    )
    best_regularized_name = (
        selection_frame[
            selection_frame["name"].str.startswith("regularized_context_")
        ]
        .iloc[0]["name"]
    )
    family_names = [
        "dynamic_probs",
        "regularized_probs",
        "dynamic_context",
        best_regularized_name,
        "direct_context",
    ]
    family_alias = {
        best_regularized_name: "regularized_context",
    }
    overall_selected_raw = (
        selection_frame[
            selection_frame["name"].isin(family_names)
        ]
        .iloc[0]["name"]
    )
    selected_overall = family_alias.get(
        overall_selected_raw, overall_selected_raw
    )
    router_selection = selection_frame[
        selection_frame["name"].isin(
            [name for name in family_names if name != "direct_context"]
        )
    ].iloc[0]["name"]
    selected_router = family_alias.get(router_selection, router_selection)

    final_results = {}
    test_probabilities = {}
    test_gates = {}
    final_history_rows = []
    feature_lookup = {
        "dynamic_probs": (features_val_probs, features_test_probs),
        "regularized_probs": (features_val_probs, features_test_probs),
        "dynamic_context": (features_val_context, features_test_context),
        best_regularized_name: (
            features_val_context,
            features_test_context,
        ),
        "direct_context": (features_val_context, features_test_context),
    }
    for raw_name in family_names:
        alias = family_alias.get(raw_name, raw_name)
        selected_result = selection_results[raw_name]
        full_config = RouterConfig(
            **{
                **asdict(selected_result.config),
                "name": alias,
                "seed": selected_result.config.seed + 1000,
            }
        )
        val_features, test_features = feature_lookup[raw_name]
        print(
            f"Refitting {alias} on full validation for "
            f"{selected_result.best_epoch} epochs"
        )
        final_result = fit_fixed_epochs(
            full_config,
            val_features,
            sentinel_val,
            alpha_val,
            y_val,
            selected_result.best_epoch,
            config.device,
        )
        probabilities, gates = predict_model(
            final_result,
            test_features,
            sentinel_test,
            alpha_test,
            config.device,
        )
        final_results[alias] = final_result
        test_probabilities[alias] = probabilities
        test_gates[alias] = gates
        history = final_result.history.copy()
        history["phase"] = "full_validation_refit"
        final_history_rows.append(history)
        _save_model(
            directories["models"] / f"e07_{alias}.pt", final_result
        )
    pd.concat(final_history_rows, ignore_index=True).to_csv(
        directories["reports"] / "e07_final_refit_history.csv",
        index=False,
    )

    sentinel_weight, _ = _best_global_weight(
        sentinel_val, alpha_val, y_val
    )
    late_probs = mix_probabilities(
        sentinel_test,
        alpha_test,
        np.full(len(y_test), 1.0 - sentinel_weight),
    )
    base_probabilities = {
        "sentinel_expert": sentinel_test,
        "alphaearth_expert": alpha_test,
        "global_late_fusion": late_probs,
        "e05_selected_meta_learner": inputs["e05_selected_test_probs"],
    }
    metric_rows = []
    for candidate, probabilities in {
        **base_probabilities,
        **test_probabilities,
    }.items():
        metric_rows.append(
            {
                "scenario_key": scenario_key,
                "candidate": candidate,
                "selected_by_validation": candidate == selected_overall,
                "selected_router_by_validation": candidate == selected_router,
                **classification_metrics(y_test, probabilities),
            }
        )
    metrics = pd.DataFrame(metric_rows).sort_values(
        "macro_f1", ascending=False
    )
    metrics.to_csv(
        directories["reports"] / "e07_candidate_test_metrics.csv",
        index=False,
    )

    complementarity_counts = oracle_complementarity(
        y_test,
        sentinel_test.argmax(axis=1),
        alpha_test.argmax(axis=1),
    )
    complementarity = pd.DataFrame(
        [
            {
                "scenario_key": scenario_key,
                "group": group,
                "n": count,
                "percentage": 100.0 * count / len(y_test),
            }
            for group, count in complementarity_counts.items()
        ]
    )
    complementarity.to_csv(
        directories["reports"] / "e07_oracle_complementarity.csv",
        index=False,
    )
    routing_rows = []
    sentinel_pred = sentinel_test.argmax(axis=1)
    alpha_pred = alpha_test.argmax(axis=1)
    for candidate, gate in test_gates.items():
        if np.isnan(gate).all():
            continue
        probabilities = test_probabilities[candidate]
        selected_pred = probabilities.argmax(axis=1)
        routing_row = routing_accuracy(
            y_test, sentinel_pred, alpha_pred, gate
        )
        routing_rows.append(
            {
                "scenario_key": scenario_key,
                "candidate": candidate,
                **routing_row,
                "mean_alpha_gate": float(np.mean(gate)),
                "rescued_from_sentinel": int(
                    ((sentinel_pred != y_test) & (selected_pred == y_test)).sum()
                ),
                "harmed_vs_sentinel": int(
                    ((sentinel_pred == y_test) & (selected_pred != y_test)).sum()
                ),
            }
        )
    routing = pd.DataFrame(routing_rows).sort_values(
        "routing_accuracy", ascending=False
    )
    routing.to_csv(
        directories["reports"] / "e07_routing_audit.csv",
        index=False,
    )

    selected_router_probs = test_probabilities[selected_router]
    selected_router_gate = test_gates[selected_router]
    context_reports = _context_reports(
        scenario_key,
        context_test,
        y_test,
        sentinel_test,
        alpha_test,
        selected_router_probs,
        selected_router_gate,
    )
    context_reports["confidence"].to_csv(
        directories["reports"] / "e07_gate_by_confidence_decile.csv",
        index=False,
    )
    context_reports["parcel"].to_csv(
        directories["reports"] / "e07_gate_by_parcel_size_quintile.csv",
        index=False,
    )
    context_reports["sentinel_std"].to_csv(
        directories["reports"] / "e07_gate_by_sentinel_std_quintile.csv",
        index=False,
    )
    context_reports["crop"].to_csv(
        directories["reports"] / "e07_gate_by_crop.csv",
        index=False,
    )

    _bootstrap_e07_audit(
        scenario_key,
        directories["reports"],
        y_test,
        {**base_probabilities, **test_probabilities},
        selected_router,
        iterations=config.bootstrap_iterations,
        seed=config.seed + 7000,
    )

    calibration = {}
    for name, probabilities in {
        "Sentinel": sentinel_test,
        "Global late fusion": late_probs,
        "E07 regularized router": selected_router_probs,
        "E05 selected": inputs["e05_selected_test_probs"],
    }.items():
        _, bins = expected_calibration_error(y_test, probabilities)
        calibration[name] = bins
        bins.to_csv(
            directories["reports"]
            / f"e07_calibration_{name.lower().replace(' ', '_')}.csv",
            index=False,
        )

    _plot_scenario(
        scenario_key,
        directories["figures"],
        metrics,
        all_histories,
        complementarity,
        routing,
        context_reports,
        y_test,
        sentinel_test,
        selected_router_probs,
        calibration,
        best_regularized_name,
    )

    selected_predictions = pd.DataFrame(
        {
            "true_label": y_test,
            "sentinel_prediction": sentinel_pred,
            "alpha_prediction": alpha_pred,
            "selected_router_prediction": selected_router_probs.argmax(axis=1),
            "alpha_gate": selected_router_gate,
        }
    )
    if "parcel_id" in context_test.columns:
        selected_predictions.insert(
            0, "parcel_id", context_test["parcel_id"].to_numpy()
        )
    if "year" in context_test.columns:
        selected_predictions.insert(
            1, "year", context_test["year"].to_numpy()
        )
    selected_predictions.to_csv(
        directories["predictions"] / "e07_selected_test_routing.csv.gz",
        index=False,
        compression="gzip",
    )
    if config.save_full_predictions:
        np.savez_compressed(
            directories["predictions"] / "e07_selected_test_probabilities.npz",
            y_true=y_test,
            sentinel=sentinel_test.astype(np.float32),
            alphaearth=alpha_test.astype(np.float32),
            selected_router=selected_router_probs.astype(np.float32),
            alpha_gate=selected_router_gate.astype(np.float32),
        )
    summary = {
        "scenario_key": scenario_key,
        "selected_overall": selected_overall,
        "selected_router": selected_router,
        "best_regularized_grid_candidate": best_regularized_name,
        "global_late_fusion_sentinel_weight": sentinel_weight,
        "config": asdict(config),
    }
    (
        directories["reports"] / "e07_run_summary.json"
    ).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nFinal E07 metrics")
    print(
        metrics[
            [
                "candidate",
                "macro_f1",
                "nll",
                "brier",
                "ece",
                "selected_by_validation",
            ]
        ].to_string(index=False)
    )
    return summary


def aggregate_scenarios(
    workspace_root: str | Path,
    config: E07Config | None = None,
) -> Path:
    workspace_root = Path(workspace_root).resolve()
    config = config or config_from_environment()
    experiment_root = (
        workspace_root
        / "output"
        / "experiments"
        / config.experiment_name
    )
    aggregate_root = experiment_root / "_all_scenarios"
    figure_dir = aggregate_root / "figures"
    report_dir = aggregate_root / "reports"
    figure_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    metrics_frames = []
    routing_frames = []
    confidence_frames = []
    parcel_frames = []
    crop_frames = []
    summaries = []
    for scenario_key in SCENARIO_KEYS_ORDERED:
        scenario_reports = experiment_root / scenario_key / "reports"
        metrics_frames.append(
            pd.read_csv(
                scenario_reports / "e07_candidate_test_metrics.csv"
            )
        )
        routing_frames.append(
            pd.read_csv(scenario_reports / "e07_routing_audit.csv")
        )
        confidence_frames.append(
            pd.read_csv(
                scenario_reports / "e07_gate_by_confidence_decile.csv"
            )
        )
        parcel_frames.append(
            pd.read_csv(
                scenario_reports / "e07_gate_by_parcel_size_quintile.csv"
            )
        )
        crop_frames.append(
            pd.read_csv(scenario_reports / "e07_gate_by_crop.csv")
        )
        summaries.append(
            json.loads(
                (
                    scenario_reports / "e07_run_summary.json"
                ).read_text(encoding="utf-8")
            )
        )
    metrics = pd.concat(metrics_frames, ignore_index=True)
    routing = pd.concat(routing_frames, ignore_index=True)
    confidence = pd.concat(confidence_frames, ignore_index=True)
    parcel = pd.concat(parcel_frames, ignore_index=True)
    crop = pd.concat(crop_frames, ignore_index=True)
    metrics.to_csv(
        report_dir / "e07_all_scenarios_test_metrics.csv", index=False
    )
    routing.to_csv(
        report_dir / "e07_all_scenarios_routing_audit.csv", index=False
    )
    confidence.to_csv(
        report_dir / "e07_all_scenarios_gate_by_confidence.csv",
        index=False,
    )
    parcel.to_csv(
        report_dir / "e07_all_scenarios_gate_by_parcel_size.csv",
        index=False,
    )
    crop.to_csv(
        report_dir / "e07_all_scenarios_gate_by_crop.csv", index=False
    )
    pd.DataFrame(
        [
            {
                key: value
                for key, value in summary.items()
                if key != "config"
            }
            for summary in summaries
        ]
    ).to_csv(
        report_dir / "e07_all_scenarios_selected_configs.csv",
        index=False,
    )

    display_names = {
        "sentinel_expert": "Sentinel expert",
        "alphaearth_expert": "AlphaEarth expert",
        "global_late_fusion": "Global late fusion",
        "e05_selected_meta_learner": "E05 selected meta-learner",
        "dynamic_probs": "Dynamic router: probabilities",
        "regularized_probs": "Regularized router: probabilities",
        "dynamic_context": "Dynamic router: context",
        "regularized_context": "Regularized router: context",
        "direct_context": "Direct neural stacking control",
    }
    figure, axes = plt.subplots(1, 3, figsize=(30, 11), sharex=True)
    for axis, scenario_key in zip(axes, SCENARIO_KEYS_ORDERED):
        frame = metrics[metrics["scenario_key"].eq(scenario_key)].copy()
        frame["display"] = frame["candidate"].map(display_names)
        frame = frame.sort_values("macro_f1")
        bars = axis.barh(
            frame["display"],
            frame["macro_f1"],
            color=[COLORS.get(name, "#64748B") for name in frame["display"]],
        )
        axis.set_xlim(max(0.5, frame["macro_f1"].min() - 0.03), 1.0)
        axis.set_title(scenario_key)
        axis.set_xlabel("Macro-F1 on test")
        for bar, score, selected in zip(
            bars,
            frame["macro_f1"],
            frame["selected_by_validation"],
        ):
            axis.text(
                score + 0.002,
                bar.get_y() + bar.get_height() / 2,
                f"{score:.4f}" + (" [VAL]" if selected else ""),
                va="center",
                fontsize=9,
                fontweight="bold" if selected else "normal",
            )
    figure.suptitle(
        "E07 dynamic neural ensembling across all scenarios",
        fontsize=24,
        fontweight="bold",
    )
    figure.tight_layout()
    figure.savefig(
        figure_dir / "e07_all_scenarios_test_macro_f1.png",
        dpi=350,
        bbox_inches="tight",
    )
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(22, 6.5), sharey=True)
    for axis, scenario_key in zip(axes, SCENARIO_KEYS_ORDERED):
        frame = confidence[
            confidence["scenario_key"].eq(scenario_key)
        ]
        axis.plot(
            frame["bin_order"],
            frame["mean_alpha_gate"],
            marker="o",
            color="#F28E2B",
            linewidth=3,
        )
        axis.set_xticks(frame["bin_order"], frame["bin"])
        axis.set_title(scenario_key)
        axis.set_xlabel("Sentinel confidence decile")
        axis.set_ylim(0, 1)
    axes[0].set_ylabel("Mean AlphaEarth gate")
    figure.suptitle(
        "E07 learned AlphaEarth gate by Sentinel confidence"
    )
    figure.tight_layout()
    figure.savefig(
        figure_dir / "e07_all_scenarios_gate_by_confidence.png",
        dpi=340,
        bbox_inches="tight",
    )
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(22, 6.5), sharey=True)
    for axis, scenario_key in zip(axes, SCENARIO_KEYS_ORDERED):
        frame = parcel[parcel["scenario_key"].eq(scenario_key)]
        axis.plot(
            frame["bin_order"],
            frame["mean_alpha_gate"],
            marker="o",
            color="#F28E2B",
            linewidth=3,
        )
        axis.set_xticks(frame["bin_order"], frame["bin"])
        axis.set_title(scenario_key)
        axis.set_xlabel("Parcel-size quintile")
        axis.set_ylim(0, 1)
    axes[0].set_ylabel("Mean AlphaEarth gate")
    figure.suptitle(
        "E07 learned AlphaEarth gate by reconstructed parcel size"
    )
    figure.tight_layout()
    figure.savefig(
        figure_dir / "e07_all_scenarios_gate_by_parcel_size.png",
        dpi=340,
        bbox_inches="tight",
    )
    plt.close(figure)

    gate_pivot = crop.pivot(
        index="crop",
        columns="scenario_key",
        values="mean_alpha_gate",
    ).reindex(columns=SCENARIO_KEYS_ORDERED)
    delta_pivot = crop.pivot(
        index="crop",
        columns="scenario_key",
        values="delta_f1",
    ).reindex(columns=SCENARIO_KEYS_ORDERED)
    annotations = gate_pivot.copy().astype(str)
    for row in gate_pivot.index:
        for column in gate_pivot.columns:
            annotations.loc[row, column] = (
                f"gate {gate_pivot.loc[row, column]:.2f}\n"
                f"ΔF1 {delta_pivot.loc[row, column]:+.3f}"
            )
    figure, axis = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        gate_pivot,
        annot=annotations,
        fmt="",
        cmap="YlOrBr",
        vmin=0,
        vmax=1,
        linewidths=0.5,
        ax=axis,
        cbar_kws={"label": "Mean AlphaEarth gate"},
    )
    axis.set_title(
        "E07 crop-specific routing policy\n"
        "Cell text reports mean gate and F1 gain over Sentinel"
    )
    axis.set_xlabel("")
    axis.set_ylabel("")
    figure.tight_layout()
    figure.savefig(
        figure_dir / "e07_all_scenarios_gate_by_crop.png",
        dpi=360,
        bbox_inches="tight",
    )
    plt.close(figure)
    print("E07 aggregate outputs:", aggregate_root)
    return aggregate_root
