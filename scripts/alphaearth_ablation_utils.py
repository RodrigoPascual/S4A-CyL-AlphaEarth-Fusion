from __future__ import annotations

import gc
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from sentinel_ablation_utils import (
    SCENARIO_KEYS_ORDERED,
    SCENARIO_TO_DIR,
    balanced_subset_indices,
    filter_and_encode,
    load_crop_name_lookup,
    make_loss,
    set_seed,
    top_classes,
)


@dataclass
class AlphaEarthAblationConfig:
    workspace_root: Path
    data_root: Path
    experiment_name: str
    scenario_key: str = "S3_Temporal"
    target_col: str = "label_original_meta_sent"
    top_k: int = 10
    include_std: bool = True
    max_epochs: int = 160
    patience: int = 25
    batch_size: int = 16384
    eval_batch_size: int = 65536
    learning_rate: float = 2.5e-3
    weight_decay: float = 1e-4
    hidden_dim: int = 384
    n_blocks: int = 5
    dropout: float = 0.18
    random_seed: int = 42
    save_predictions: bool = True
    save_models: bool = True
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")


def discover_alphaearth_columns(path: Path, include_std: bool = True) -> list[str]:
    cols = pl.scan_csv(path).collect_schema().names()
    pattern = re.compile(r"^A(\d+)_(mean|std)_vec_alph$")
    parsed: list[tuple[int, str, str]] = []
    for col in cols:
        match = pattern.match(col)
        if not match:
            continue
        dim = int(match.group(1))
        stat = match.group(2)
        if stat == "std" and not include_std:
            continue
        parsed.append((dim, stat, col))

    ordered: list[str] = []
    stats = ["mean", "std"] if include_std else ["mean"]
    for dim in sorted({x[0] for x in parsed}):
        for stat in stats:
            match = [col for d, s, col in parsed if d == dim and s == stat]
            if match:
                ordered.append(match[0])
    if not ordered:
        raise ValueError(f"No AlphaEarth feature columns found in {path}")
    return ordered


def load_alpha_split(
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
        raise ValueError(f"Missing AlphaEarth columns in {path}: {missing[:8]}")
    return lf.select(meta_cols + feature_cols).collect(engine="streaming")


def frame_to_alpha_tensor(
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
    y = df["_y"].to_numpy().astype(np.int64, copy=False)
    return x, y, mean, std


class AlphaResBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class AlphaEarthTabResNet(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int, n_blocks: int, dropout: float):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.Sequential(*[AlphaResBlock(hidden_dim, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.blocks(h)
        return self.head(h)


@torch.no_grad()
def predict_probs(model: nn.Module, x: torch.Tensor, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, preds = [], []
    for start in range(0, len(x), batch_size):
        logits = model(x[start:start + batch_size])
        p = torch.softmax(logits, dim=1)
        probs.append(p.detach().cpu().numpy())
        preds.append(p.argmax(1).detach().cpu().numpy())
    return np.vstack(probs), np.concatenate(preds)


def save_probability_csv(path: Path, y_true: np.ndarray, probs: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({
        "true_label": y_true.astype(int),
        "pred_label": probs.argmax(axis=1).astype(int),
    })
    for idx in range(probs.shape[1]):
        frame[f"prob_{idx}"] = probs[:, idx].astype(np.float32)
    frame.to_csv(path, index=False)


def fit_alpha_variant(
    cfg: AlphaEarthAblationConfig,
    variant_name: str,
    feature_cols: list[str],
    loss_strategy: str,
    balanced_training: bool = False,
    max_balanced_per_class: int | None = None,
    train_indices: np.ndarray | None = None,
) -> dict:
    set_seed(cfg.random_seed)
    print(f"\n=== {cfg.experiment_name} | {cfg.scenario_key} | {variant_name} ===")

    output_root = cfg.workspace_root / "output" / "experiments" / cfg.experiment_name / cfg.scenario_key
    report_dir = output_root / "reports"
    pred_dir = output_root / "predictions"
    model_dir = output_root / "models"
    for path in [report_dir, pred_dir, model_dir]:
        path.mkdir(parents=True, exist_ok=True)

    train_raw = load_alpha_split(cfg.data_root, cfg.scenario_key, "train", feature_cols, cfg.target_col)
    classes = top_classes(train_raw, cfg.target_col, cfg.top_k)
    class_names_lookup = load_crop_name_lookup(cfg.workspace_root)
    class_names = [class_names_lookup.get(int(c), str(c)) for c in classes]

    train_df = filter_and_encode(train_raw, cfg.target_col, classes)
    val_df = filter_and_encode(load_alpha_split(cfg.data_root, cfg.scenario_key, "val", feature_cols, cfg.target_col), cfg.target_col, classes)
    test_df = filter_and_encode(load_alpha_split(cfg.data_root, cfg.scenario_key, "test", feature_cols, cfg.target_col), cfg.target_col, classes)
    del train_raw
    gc.collect()

    x_train, y_train, mean, std = frame_to_alpha_tensor(train_df, feature_cols)
    x_val, y_val, _, _ = frame_to_alpha_tensor(val_df, feature_cols, mean, std)
    x_test, y_test, _, _ = frame_to_alpha_tensor(test_df, feature_cols, mean, std)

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

    model = AlphaEarthTabResNet(
        input_dim=x_fit_t.shape[1],
        num_classes=cfg.top_k,
        hidden_dim=cfg.hidden_dim,
        n_blocks=cfg.n_blocks,
        dropout=cfg.dropout,
    ).to(device)
    criterion = make_loss(loss_strategy, y_fit, str(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=8)
    train_loader = DataLoader(TensorDataset(x_fit_t, y_fit_t), batch_size=cfg.batch_size, shuffle=True)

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

        _, val_pred = predict_probs(model, x_val_t, cfg.eval_batch_size)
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
    if cfg.save_models:
        torch.save(
            {
                "state_dict": best_state,
                "feature_cols": feature_cols,
                "classes": classes,
                "class_names": class_names,
                "mean": mean,
                "std": std,
                "variant": variant_name,
            },
            model_dir / f"alphaearth_{variant_name}.pth",
        )

    val_probs, val_pred = predict_probs(model, x_val_t, cfg.eval_batch_size)
    test_probs, test_pred = predict_probs(model, x_test_t, cfg.eval_batch_size)
    if cfg.save_predictions:
        save_probability_csv(pred_dir / f"preds_alpha_{variant_name}_val.csv", y_val, val_probs)
        save_probability_csv(pred_dir / f"preds_alpha_{variant_name}_test.csv", y_test, test_probs)

    metrics = {
        "experiment": cfg.experiment_name,
        "scenario_key": cfg.scenario_key,
        "variant": variant_name,
        "feature_count": len(feature_cols),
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
