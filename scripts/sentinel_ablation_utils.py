from __future__ import annotations

import gc
import json
import math
import os
import random
import runpy
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset


SCENARIO_KEYS_ORDERED = ["S1_Regional", "S2_Spatial", "S3_Temporal"]
SCENARIO_TO_DIR = {
    "S1_Regional": "Escenario_1_Regional",
    "S2_Spatial": "Escenario_2_Spatial",
    "S3_Temporal": "Escenario_3_Temporal",
}


@dataclass
class SentinelAblationConfig:
    workspace_root: Path
    data_root: Path
    experiment_name: str
    scenario_key: str = "S3_Temporal"
    target_col: str = "label_original_meta_sent"
    top_k: int = 10
    max_epochs: int = 160
    patience: int = 25
    batch_size: int = 8192
    eval_batch_size: int = 32768
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    random_seed: int = 42
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def load_crop_name_lookup(workspace_root: Path) -> dict[int, str]:
    enc_path = workspace_root / "data" / "encodings_en (1).py"
    if not enc_path.exists():
        return {}
    ns = runpy.run_path(str(enc_path))
    crop_encoding = ns.get("CROP_ENCODING")
    if isinstance(crop_encoding, dict):
        return {int(value): str(name) for name, value in crop_encoding.items()}
    for key in ["id_to_name_en", "id_to_name", "crop_id_to_name", "ID_TO_NAME"]:
        value = ns.get(key)
        if isinstance(value, dict):
            return {int(k): str(v) for k, v in value.items()}
    return {}


def discover_sentinel_columns(path: Path, include_ndvi: bool = True) -> list[str]:
    cols = pl.scan_csv(path, n_rows=1).collect().columns
    sent_cols = [c for c in cols if "_vec_sent" in c and ("_mean_" in c or "_std_" in c)]
    parsed: list[tuple[str, int, str, str]] = []
    for col in sent_cols:
        parts = col.split("_")
        if len(parts) < 4:
            continue
        band, month, stat = parts[0], parts[1], parts[2]
        if not month.isdigit():
            continue
        if (not include_ndvi) and band.upper() == "NDVI":
            continue
        parsed.append((band, int(month), stat, col))

    bands = sorted({x[0] for x in parsed})
    months = sorted({x[1] for x in parsed})
    ordered: list[str] = []
    for band in bands:
        for stat in ["mean", "std"]:
            for month in months:
                match = [col for b, m, s, col in parsed if b == band and m == month and s == stat]
                if match:
                    ordered.append(match[0])
    return ordered


def load_split(
    data_root: Path,
    scenario_key: str,
    split: str,
    feature_cols: list[str],
    target_col: str,
) -> pl.DataFrame:
    path = data_root / SCENARIO_TO_DIR[scenario_key] / f"{split}_fused_clean.csv.gz"
    lf = pl.scan_csv(path)
    cols = lf.collect_schema().names()
    meta_cols = [c for c in [target_col, "parcel_id", "year", "pixel_count", "is_reconstructed"] if c in cols]
    missing = [c for c in feature_cols if c not in cols]
    if missing:
        raise ValueError(f"Missing Sentinel columns in {path}: {missing[:5]}")
    return lf.select(meta_cols + feature_cols).collect(engine="streaming")


def top_classes(train_df: pl.DataFrame, target_col: str, top_k: int) -> list[int]:
    return (
        train_df.group_by(target_col)
        .len()
        .sort("len", descending=True)
        .head(top_k)[target_col]
        .to_list()
    )


def filter_and_encode(df: pl.DataFrame, target_col: str, classes: list[int]) -> pl.DataFrame:
    mapping = {int(c): i for i, c in enumerate(classes)}
    return (
        df.filter(pl.col(target_col).is_in(classes))
        .with_columns(pl.col(target_col).replace(mapping).cast(pl.Int64).alias("_y"))
    )


def frame_to_tensor(
    df: pl.DataFrame,
    feature_cols: list[str],
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = df.select(feature_cols).to_numpy().astype(np.float32, copy=False)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if mean is None:
        mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    if std is None:
        std = x.std(axis=0, dtype=np.float64).astype(np.float32)
        std[std < 1e-6] = 1.0
    x = (x - mean) / std
    n_features = len(feature_cols)
    months = sorted({int(c.split("_")[1]) for c in feature_cols if c.split("_")[1].isdigit()})
    t = len(months)
    if n_features % t != 0:
        raise ValueError(f"Feature count {n_features} is not divisible by temporal length {t}")
    x = x.reshape(len(df), n_features // t, t)
    y = df["_y"].to_numpy().astype(np.int64, copy=False)
    return x, y, mean, std


class FocalLoss(nn.Module):
    def __init__(self, alpha: torch.Tensor | None = None, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, target, reduction="none", weight=self.alpha)
        pt = torch.exp(-ce)
        return (((1 - pt) ** self.gamma) * ce).mean()


class SentinelStdGatedCNN(nn.Module):
    def __init__(self, input_channels: int, num_classes: int):
        super().__init__()
        if input_channels % 2:
            raise ValueError(f"Expected mean/std paired channels, got {input_channels}")
        half = input_channels // 2
        self.mean_stem = nn.Sequential(
            nn.Conv1d(half, 96, kernel_size=3, padding=1),
            nn.BatchNorm1d(96),
            nn.SiLU(),
        )
        self.std_gate = nn.Sequential(
            nn.Conv1d(half, 96, kernel_size=3, padding=1),
            nn.BatchNorm1d(96),
            nn.Sigmoid(),
        )
        self.layer1 = self._block(96, 128, 3)
        self.layer2 = self._block(128, 160, 5)
        self.layer3 = self._block(160, 192, 3)
        self.layer4 = self._block(192, 192, 3)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(192, 128),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(128, num_classes),
        )

    @staticmethod
    def _block(cin: int, cout: int, kernel: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv1d(cin, cout, kernel_size=kernel, padding=kernel // 2),
            nn.BatchNorm1d(cout),
            nn.SiLU(),
            nn.Conv1d(cout, cout, kernel_size=kernel, padding=kernel // 2),
            nn.BatchNorm1d(cout),
            nn.SiLU(),
            nn.Dropout(0.10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_mean = x[:, 0::2, :]
        x_std = x[:, 1::2, :]
        h = self.mean_stem(x_mean) * self.std_gate(x_std)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        h = self.global_pool(h).squeeze(-1)
        return self.classifier(h)


def make_loss(strategy: str, y_train: np.ndarray, device: str) -> nn.Module:
    classes = np.unique(y_train)
    raw_weights = compute_class_weight("balanced", classes=classes, y=y_train)
    weights = np.ones(int(classes.max()) + 1, dtype=np.float32)
    weights[classes] = raw_weights.astype(np.float32)
    weights_smoothed = np.power(weights, 1 / 3).astype(np.float32)
    if strategy == "cross_entropy_unweighted":
        return nn.CrossEntropyLoss()
    if strategy == "cross_entropy_weighted":
        return nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    if strategy == "focal_unweighted":
        return FocalLoss(alpha=None, gamma=2.0)
    if strategy == "focal_smoothed_weighted":
        return FocalLoss(alpha=torch.tensor(weights_smoothed, dtype=torch.float32, device=device), gamma=2.0)
    raise ValueError(f"Unknown loss strategy: {strategy}")


def balanced_subset_indices(y: np.ndarray, seed: int, max_per_class: int | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    indices_by_class = [np.flatnonzero(y == c) for c in sorted(np.unique(y))]
    min_count = min(len(idx) for idx in indices_by_class)
    if max_per_class is not None:
        min_count = min(min_count, max_per_class)
    sampled = [rng.choice(idx, size=min_count, replace=False) for idx in indices_by_class]
    out = np.concatenate(sampled)
    rng.shuffle(out)
    return out


@torch.no_grad()
def predict_logits(model: nn.Module, x: torch.Tensor, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, preds = [], []
    for start in range(0, len(x), batch_size):
        out = model(x[start:start + batch_size])
        p = torch.softmax(out, dim=1)
        probs.append(p.detach().cpu().numpy())
        preds.append(p.argmax(1).detach().cpu().numpy())
    return np.vstack(probs), np.concatenate(preds)


def fit_variant(
    cfg: SentinelAblationConfig,
    variant_name: str,
    feature_cols: list[str],
    loss_strategy: str = "focal_smoothed_weighted",
    balanced_training: bool = False,
    max_balanced_per_class: int | None = None,
    train_indices: np.ndarray | None = None,
) -> dict:
    set_seed(cfg.random_seed)
    print(f"\n=== {cfg.experiment_name} | {cfg.scenario_key} | {variant_name} ===")
    train_raw = load_split(cfg.data_root, cfg.scenario_key, "train", feature_cols, cfg.target_col)
    classes = top_classes(train_raw, cfg.target_col, cfg.top_k)
    class_names_lookup = load_crop_name_lookup(cfg.workspace_root)
    class_names = [class_names_lookup.get(int(c), str(c)) for c in classes]
    train_df = filter_and_encode(train_raw, cfg.target_col, classes)
    val_df = filter_and_encode(load_split(cfg.data_root, cfg.scenario_key, "val", feature_cols, cfg.target_col), cfg.target_col, classes)
    test_df = filter_and_encode(load_split(cfg.data_root, cfg.scenario_key, "test", feature_cols, cfg.target_col), cfg.target_col, classes)
    del train_raw
    gc.collect()

    x_train, y_train, mean, std = frame_to_tensor(train_df, feature_cols)
    x_val, y_val, _, _ = frame_to_tensor(val_df, feature_cols, mean, std)
    x_test, y_test, _, _ = frame_to_tensor(test_df, feature_cols, mean, std)
    if train_indices is not None:
        train_indices = np.asarray(train_indices, dtype=np.int64)
        x_fit, y_fit = x_train[train_indices], y_train[train_indices]
    elif balanced_training:
        idx = balanced_subset_indices(y_train, cfg.random_seed, max_balanced_per_class)
        x_fit, y_fit = x_train[idx], y_train[idx]
    else:
        x_fit, y_fit = x_train, y_train

    device = torch.device(cfg.device)
    x_fit_t = torch.tensor(x_fit, dtype=torch.float32, device=device)
    y_fit_t = torch.tensor(y_fit, dtype=torch.long, device=device)
    x_val_t = torch.tensor(x_val, dtype=torch.float32, device=device)
    x_test_t = torch.tensor(x_test, dtype=torch.float32, device=device)

    train_loader = DataLoader(TensorDataset(x_fit_t, y_fit_t), batch_size=cfg.batch_size, shuffle=True)
    model = SentinelStdGatedCNN(input_channels=x_fit_t.shape[1], num_classes=cfg.top_k).to(device)
    criterion = make_loss(loss_strategy, y_fit, str(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=8)

    best_f1 = -math.inf
    best_state = None
    stale = 0
    history = []
    for epoch in range(1, cfg.max_epochs + 1):
        t0 = time.time()
        model.train()
        losses = []
        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        _, val_pred = predict_logits(model, x_val_t, cfg.eval_batch_size)
        val_f1 = f1_score(y_val, val_pred, average="macro", zero_division=0)
        val_acc = accuracy_score(y_val, val_pred)
        scheduler.step(val_f1)
        lr = optimizer.param_groups[0]["lr"]
        improved = val_f1 > best_f1 + 1e-5
        if improved:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        history.append({
            "variant": variant_name,
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "val_macro_f1": float(val_f1),
            "val_accuracy": float(val_acc),
            "learning_rate": float(lr),
            "epoch_seconds": float(time.time() - t0),
            "is_best": bool(improved),
        })
        if epoch == 1 or epoch % 5 == 0 or improved:
            mark = " *" if improved else ""
            print(f"{variant_name} ep {epoch:03d} | loss={history[-1]['train_loss']:.4f} | valF1={val_f1:.4f} | acc={val_acc:.4f}{mark}")
        if stale >= cfg.patience:
            print(f"{variant_name}: early stopping after {cfg.patience} stale epochs")
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    val_probs, val_pred = predict_logits(model, x_val_t, cfg.eval_batch_size)
    test_probs, test_pred = predict_logits(model, x_test_t, cfg.eval_batch_size)
    metrics = {
        "experiment": cfg.experiment_name,
        "scenario_key": cfg.scenario_key,
        "variant": variant_name,
        "feature_count": len(feature_cols),
        "input_channels": int(x_fit_t.shape[1]),
        "time_steps": int(x_fit_t.shape[2]),
        "loss_strategy": loss_strategy,
        "balanced_training": bool(balanced_training),
        "train_rows_raw_top10": int(len(y_train)),
        "train_rows_fit": int(len(y_fit)),
        "val_rows": int(len(y_val)),
        "test_rows": int(len(y_test)),
        "best_val_macro_f1": float(best_f1),
        "macro_f1_val": float(f1_score(y_val, val_pred, average="macro", zero_division=0)),
        "macro_f1_test": float(f1_score(y_test, test_pred, average="macro", zero_division=0)),
        "weighted_f1_test": float(f1_score(y_test, test_pred, average="weighted", zero_division=0)),
        "accuracy_test": float(accuracy_score(y_test, test_pred)),
        "kappa_test": float(cohen_kappa_score(y_test, test_pred)),
        "class_codes": "|".join(map(str, classes)),
        "class_names": "|".join(class_names),
    }

    del x_fit_t, y_fit_t, x_val_t, x_test_t, model, optimizer, scheduler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return {
        "metrics": metrics,
        "history": pd.DataFrame(history),
        "class_names": class_names,
        "classes": classes,
        "y_val": y_val,
        "y_test": y_test,
        "val_probs": val_probs,
        "test_probs": test_probs,
    }


def plot_variant_summary(metrics: pd.DataFrame, fig_dir: Path, title: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    order = metrics.sort_values("macro_f1_test", ascending=True)
    colors = sns.color_palette("viridis", len(order))
    fig, ax = plt.subplots(figsize=(11, max(4.5, 0.55 * len(order))))
    bars = ax.barh(order["variant"], order["macro_f1_test"], color=colors)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Macro-F1 on test")
    ax.set_title(title, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    for bar, value in zip(bars, order["macro_f1_test"]):
        ax.text(value + 0.004, bar.get_y() + bar.get_height() / 2, f"{value:.4f}", va="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "variant_macro_f1_test.png", dpi=300)
    plt.close(fig)


def plot_training_curves(histories: pd.DataFrame, fig_dir: Path, title: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    sns.lineplot(data=histories, x="epoch", y="val_macro_f1", hue="variant", ax=axes[0])
    axes[0].set_title("Validation Macro-F1")
    axes[0].set_ylabel("Macro-F1")
    axes[0].grid(alpha=0.25)
    sns.lineplot(data=histories, x="epoch", y="train_loss", hue="variant", ax=axes[1], legend=False)
    axes[1].set_title("Training loss")
    axes[1].grid(alpha=0.25)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "training_curves.png", dpi=300)
    plt.close(fig)


def aggregate_experiment(output_root: Path, scenario_keys: list[str]) -> None:
    rows = []
    histories = []
    for sk in scenario_keys:
        report = output_root / sk / "reports" / "variant_metrics.csv"
        hist = output_root / sk / "reports" / "training_history.csv"
        if report.exists():
            rows.append(pd.read_csv(report))
        if hist.exists():
            h = pd.read_csv(hist)
            h["scenario_key"] = sk
            histories.append(h)
    agg_dir = output_root / "_all_scenarios"
    (agg_dir / "reports").mkdir(parents=True, exist_ok=True)
    (agg_dir / "figures").mkdir(parents=True, exist_ok=True)
    if rows:
        metrics = pd.concat(rows, ignore_index=True)
        metrics.to_csv(agg_dir / "reports" / "all_scenarios_variant_metrics.csv", index=False)
        fig, ax = plt.subplots(figsize=(13, 6))
        sns.barplot(data=metrics, x="scenario_key", y="macro_f1_test", hue="variant", ax=ax)
        ax.set_ylim(0.5, 1.0)
        ax.set_xlabel("Scenario")
        ax.set_ylabel("Macro-F1 on test")
        ax.set_title("Sentinel ablation summary across scenarios", fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(title="Variant", bbox_to_anchor=(1.02, 1), loc="upper left")
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
        fig.tight_layout()
        fig.savefig(agg_dir / "figures" / "all_scenarios_macro_f1_test.png", dpi=300)
        plt.close(fig)
    if histories:
        pd.concat(histories, ignore_index=True).to_csv(agg_dir / "reports" / "all_scenarios_training_history.csv", index=False)
