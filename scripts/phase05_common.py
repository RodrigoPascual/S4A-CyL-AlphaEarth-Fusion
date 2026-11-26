from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split


matplotlib.use("Agg")
sns.set_theme(style="whitegrid", context="talk")

SCENARIO_KEYS_ORDERED = ["S1_Regional", "S2_Spatial", "S3_Temporal"]
SCENARIO_LABELS = {
    "S1_Regional": "S1 Regional",
    "S2_Spatial": "S2 Spatial",
    "S3_Temporal": "S3 Temporal",
}
MODEL_COLORS = {
    "Sentinel": "#2563EB",
    "AlphaEarth": "#F28E2B",
    "Late fusion": "#2CA25F",
    "E05 selected meta-learner": "#7C3AED",
    "E07 regularized router": "#6D28D9",
    "Router replay": "#A78BFA",
}


def workspace_from_cwd(cwd: Path) -> Path:
    return cwd.parent if cwd.name == "notebooks" else cwd


def ensure_dirs(root: Path) -> dict[str, Path]:
    out = {
        "root": root,
        "reports": root / "reports",
        "figures": root / "figures",
        "diagnostics": root / "diagnostics",
    }
    for path in out.values():
        path.mkdir(parents=True, exist_ok=True)
    return out


def load_class_names(e07_root: Path, scenario_key: str, n_classes: int = 10) -> list[str]:
    path = e07_root / scenario_key / "reports" / "e07_class_names.csv"
    if path.exists():
        frame = pd.read_csv(path)
        for col in ["crop_name", "class_name", "crop"]:
            if col in frame.columns:
                names = frame[col].astype(str).tolist()
                if len(names) >= n_classes:
                    return names[:n_classes]
    return [f"Class {i}" for i in range(n_classes)]


def load_e07_probabilities(workspace_root: Path, e07_experiment_name: str, scenario_key: str) -> dict[str, np.ndarray]:
    path = (
        workspace_root
        / "output"
        / "experiments"
        / e07_experiment_name
        / scenario_key
        / "predictions"
        / "e07_selected_test_probabilities.npz"
    )
    if not path.exists():
        raise FileNotFoundError(
            f"Missing E07 probability archive: {path}. Run/copy E07 clean-taxonomy outputs first."
        )
    with np.load(path) as archive:
        out = {key: archive[key].copy() for key in archive.files}
    out["class_names"] = np.array(
        load_class_names(path.parents[2], scenario_key, out["sentinel"].shape[1]),
        dtype=object,
    )
    return out


def probability_columns(frame: pd.DataFrame) -> list[str]:
    cols = [c for c in frame.columns if c.startswith("prob_")]
    if not cols:
        raise ValueError("No probability columns found.")
    return sorted(cols, key=lambda c: int(c.rsplit("_", 1)[-1]))


def read_probability_csv(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    frame = pd.read_csv(path)
    probs = frame[probability_columns(frame)].to_numpy(dtype=np.float32)
    y = None
    for col in ["true_label", "y_true", "label", "target"]:
        if col in frame.columns:
            y = frame[col].to_numpy(dtype=np.int64)
            break
    return probs, y


def load_e05_optional_models(
    workspace_root: Path,
    e05_experiment_name: str,
    scenario_key: str,
    y_true: np.ndarray,
) -> dict[str, np.ndarray]:
    pred_dir = (
        workspace_root
        / "output"
        / "experiments"
        / e05_experiment_name
        / scenario_key
        / "predictions"
    )
    models: dict[str, np.ndarray] = {}
    candidates = {
        "Late fusion": "preds_late_fusion_test.csv",
        "E05 selected meta-learner": "preds_meta_fusion_test.csv",
    }
    for label, filename in candidates.items():
        path = pred_dir / filename
        if not path.exists():
            continue
        try:
            probs, y = read_probability_csv(path)
        except ValueError as exc:
            print(f"Skipping optional E05 prediction file without usable probabilities: {path} ({exc})")
            continue
        if len(probs) != len(y_true):
            print(
                f"Skipping optional E05 prediction file with incompatible row count: "
                f"{path} ({len(probs)} != {len(y_true)})"
            )
            continue
        if y is not None and len(y) == len(y_true) and not np.array_equal(y, y_true):
            print(f"Skipping optional E05 prediction file with incompatible labels: {path}")
            continue
        models[label] = probs
    return models


def normalize_rows(probs: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float64)
    probs = np.clip(probs, 1e-12, 1.0)
    return probs / probs.sum(axis=1, keepdims=True)


def multiclass_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    n = len(y_true)
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(n), y_true.astype(int)] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> tuple[float, pd.DataFrame]:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    ece = 0.0
    for idx in range(n_bins):
        lo, hi = edges[idx], edges[idx + 1]
        mask = (conf >= lo) & (conf < hi if idx < n_bins - 1 else conf <= hi)
        if not np.any(mask):
            rows.append({"bin": idx + 1, "lo": lo, "hi": hi, "n": 0, "confidence": np.nan, "accuracy": np.nan})
            continue
        bin_conf = float(conf[mask].mean())
        bin_acc = float(correct[mask].mean())
        weight = float(mask.mean())
        ece += weight * abs(bin_acc - bin_conf)
        rows.append({"bin": idx + 1, "lo": lo, "hi": hi, "n": int(mask.sum()), "confidence": bin_conf, "accuracy": bin_acc})
    return float(ece), pd.DataFrame(rows)


def base_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    probs = normalize_rows(probs)
    pred = probs.argmax(axis=1)
    ece, _ = expected_calibration_error(y_true, probs)
    return {
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, pred, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "nll": float(log_loss(y_true, probs, labels=list(range(probs.shape[1])))),
        "brier": multiclass_brier(y_true, probs),
        "ece": ece,
    }


def classwise_metrics(y_true: np.ndarray, probs: np.ndarray, class_names: list[str], model_name: str) -> pd.DataFrame:
    pred = probs.argmax(axis=1)
    rows = []
    f1 = f1_score(y_true, pred, labels=np.arange(len(class_names)), average=None, zero_division=0)
    rec = recall_score(y_true, pred, labels=np.arange(len(class_names)), average=None, zero_division=0)
    prec = precision_score(y_true, pred, labels=np.arange(len(class_names)), average=None, zero_division=0)
    for idx, crop in enumerate(class_names):
        rows.append(
            {
                "model": model_name,
                "class_index": idx,
                "crop": crop,
                "n": int(np.sum(y_true == idx)),
                "f1": float(f1[idx]),
                "recall": float(rec[idx]),
                "precision": float(prec[idx]),
            }
        )
    return pd.DataFrame(rows)


def stratified_audit_split(y_true: np.ndarray, seed: int, audit_size: float = 0.50) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(len(y_true))
    cal_idx, audit_idx = train_test_split(
        indices,
        test_size=audit_size,
        random_state=seed,
        stratify=y_true,
    )
    return np.sort(cal_idx), np.sort(audit_idx)


def aps_scores(y_true: np.ndarray, probs: np.ndarray) -> np.ndarray:
    probs = normalize_rows(probs)
    order = np.argsort(-probs, axis=1)
    sorted_probs = np.take_along_axis(probs, order, axis=1)
    cumsum = np.cumsum(sorted_probs, axis=1)
    ranks = np.argmax(order == y_true[:, None], axis=1)
    return cumsum[np.arange(len(y_true)), ranks]


def lac_scores(y_true: np.ndarray, probs: np.ndarray) -> np.ndarray:
    probs = normalize_rows(probs)
    return 1.0 - probs[np.arange(len(y_true)), y_true.astype(int)]


def conformal_threshold(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    q_level = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, q_level, method="higher"))


def aps_set_sizes(probs: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    probs = normalize_rows(probs)
    order = np.argsort(-probs, axis=1)
    sorted_probs = np.take_along_axis(probs, order, axis=1)
    cumsum = np.cumsum(sorted_probs, axis=1)
    sizes = (cumsum < threshold).sum(axis=1) + 1
    sizes = np.clip(sizes, 1, probs.shape[1])
    included = np.zeros_like(probs, dtype=bool)
    for row, size in enumerate(sizes):
        included[row, order[row, :size]] = True
    return sizes.astype(int), included


def lac_set_sizes(probs: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    probs = normalize_rows(probs)
    included = (1.0 - probs) <= threshold
    sizes = included.sum(axis=1)
    empty = sizes == 0
    if np.any(empty):
        top = probs[empty].argmax(axis=1)
        rows = np.flatnonzero(empty)
        included[rows, top] = True
        sizes[empty] = 1
    return sizes.astype(int), included


def conformal_summary(
    y_true: np.ndarray,
    probs: np.ndarray,
    cal_idx: np.ndarray,
    audit_idx: np.ndarray,
    alpha: float,
    method: str,
) -> dict[str, float]:
    if method == "APS":
        cal_scores = aps_scores(y_true[cal_idx], probs[cal_idx])
        q = conformal_threshold(cal_scores, alpha)
        sizes, included = aps_set_sizes(probs[audit_idx], q)
    elif method == "LAC":
        cal_scores = lac_scores(y_true[cal_idx], probs[cal_idx])
        q = conformal_threshold(cal_scores, alpha)
        sizes, included = lac_set_sizes(probs[audit_idx], q)
    else:
        raise ValueError(method)
    y_audit = y_true[audit_idx].astype(int)
    covered = included[np.arange(len(audit_idx)), y_audit]
    return {
        "alpha": alpha,
        "method": method,
        "threshold": float(q),
        "coverage": float(covered.mean()),
        "avg_set_size": float(sizes.mean()),
        "median_set_size": float(np.median(sizes)),
        "singleton_rate": float(np.mean(sizes == 1)),
        "n_calibration": int(len(cal_idx)),
        "n_audit": int(len(audit_idx)),
    }


def risk_coverage_curve(y_true: np.ndarray, probs: np.ndarray, model_name: str) -> pd.DataFrame:
    probs = normalize_rows(probs)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = pred == y_true
    qs = np.linspace(0.0, 0.95, 20)
    rows = []
    for q in qs:
        thr = float(np.quantile(conf, q))
        keep = conf >= thr
        rows.append(
            {
                "model": model_name,
                "coverage": float(keep.mean()),
                "risk": float(1.0 - correct[keep].mean()) if np.any(keep) else np.nan,
                "threshold": thr,
            }
        )
    return pd.DataFrame(rows)


def save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def add_value_labels(ax, fmt: str = "{:.3f}", fontsize: int = 9, pad: float = 0.004) -> None:
    for patch in ax.patches:
        width = patch.get_width()
        ax.text(
            width + pad,
            patch.get_y() + patch.get_height() / 2,
            fmt.format(width),
            va="center",
            ha="left",
            fontsize=fontsize,
            fontweight="bold",
        )
