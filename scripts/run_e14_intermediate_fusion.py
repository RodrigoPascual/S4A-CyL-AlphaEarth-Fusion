from __future__ import annotations

import gc
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, TensorDataset

from alphaearth_ablation_utils import discover_alphaearth_columns
from sentinel_ablation_utils import (
    SCENARIO_KEYS_ORDERED,
    SCENARIO_TO_DIR,
    filter_and_encode,
    load_crop_name_lookup,
    make_loss,
    set_seed,
    top_classes,
)


matplotlib.use("Agg")
matplotlib.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})
sns.set_theme(style="whitegrid", context="talk")


@dataclass
class E14Config:
    workspace_root: Path
    data_root: Path
    experiment_name: str = "E14_intermediate_fusion_clean_taxonomy"
    scenario_key: str = "S3_Temporal"
    target_col: str = "label_original_meta_sent"
    top_k: int = 10
    include_ndvi: bool = True
    include_alpha_std: bool = True
    max_epochs: int = 140
    patience: int = 22
    batch_size: int = 8192
    eval_batch_size: int = 32768
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    sentinel_latent_dim: int = 192
    alpha_hidden_dim: int = 192
    dropout: float = 0.18
    random_seed: int = 42
    save_predictions: bool = False
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")


def config_from_environment(workspace_root: Path) -> E14Config:
    return E14Config(
        workspace_root=workspace_root,
        data_root=Path(os.environ.get("E14_DATA_ROOT", workspace_root / "data" / "02_processed_v3_clean_taxonomy")),
        experiment_name=os.environ.get("E14_EXPERIMENT_NAME", "E14_intermediate_fusion_clean_taxonomy"),
        scenario_key=os.environ.get("E14_SCENARIO_KEY", "S3_Temporal"),
        top_k=int(os.environ.get("E14_TOP_K", "10")),
        include_ndvi=os.environ.get("E14_INCLUDE_NDVI", "1") != "0",
        include_alpha_std=os.environ.get("E14_INCLUDE_ALPHA_STD", "1") != "0",
        max_epochs=int(os.environ.get("E14_MAX_EPOCHS", "140")),
        patience=int(os.environ.get("E14_PATIENCE", "22")),
        batch_size=int(os.environ.get("E14_BATCH_SIZE", "8192")),
        eval_batch_size=int(os.environ.get("E14_EVAL_BATCH_SIZE", "32768")),
        learning_rate=float(os.environ.get("E14_LR", "0.001")),
        weight_decay=float(os.environ.get("E14_WEIGHT_DECAY", "0.0001")),
        sentinel_latent_dim=int(os.environ.get("E14_SENTINEL_LATENT_DIM", "192")),
        alpha_hidden_dim=int(os.environ.get("E14_ALPHA_HIDDEN_DIM", "192")),
        dropout=float(os.environ.get("E14_DROPOUT", "0.18")),
        random_seed=int(os.environ.get("E14_SEED", "42")),
        save_predictions=os.environ.get("E14_SAVE_PREDICTIONS", "0") == "1",
    )


def save_figure(fig: plt.Figure, path: Path, dpi: int = 420) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", metadata={"Creator": "S4A Fusion Analysis"})
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")


def scenario_path(cfg: E14Config, split: str) -> Path:
    return cfg.data_root / SCENARIO_TO_DIR[cfg.scenario_key] / f"{split}_fused_clean.csv.gz"


def discover_sentinel_columns_ordered(path: Path, include_ndvi: bool) -> list[str]:
    cols = pl.scan_csv(path, n_rows=1).collect().columns
    sent_cols = [c for c in cols if "_vec_sent" in c and ("_mean_" in c or "_std_" in c)]
    parsed: list[tuple[str, int, str, str]] = []
    for col in sent_cols:
        parts = col.split("_")
        if len(parts) < 4 or not parts[1].isdigit():
            continue
        band, month, stat = parts[0], int(parts[1]), parts[2]
        if not include_ndvi and band.upper() == "NDVI":
            continue
        parsed.append((band, month, stat, col))
    ordered = []
    for band in sorted({b for b, _, _, _ in parsed}):
        for stat in ["mean", "std"]:
            for month in sorted({m for _, m, _, _ in parsed}):
                match = [c for b, m, s, c in parsed if b == band and m == month and s == stat]
                if match:
                    ordered.append(match[0])
    if not ordered:
        raise ValueError(f"No Sentinel mean/std columns found in {path}")
    return ordered


def load_split(cfg: E14Config, split: str, sent_cols: list[str], alpha_cols: list[str]) -> pl.DataFrame:
    path = scenario_path(cfg, split)
    cols = pl.scan_csv(path, n_rows=1).collect().columns
    meta_candidates = [
        cfg.target_col,
        "parcel_id",
        "year",
        "pixels_count_meta_sent",
        "dominant_fragment_pixel_share_meta_recon",
        "is_reconstructed_meta_recon",
    ]
    meta_cols = [c for c in meta_candidates if c in cols]
    missing = [c for c in sent_cols + alpha_cols if c not in cols]
    if missing:
        raise ValueError(f"Missing feature columns in {path}: {missing[:10]}")
    return pl.scan_csv(path).select(meta_cols + sent_cols + alpha_cols).collect(engine="streaming")


def standardize_matrix(x: np.ndarray, mean: np.ndarray | None = None, std: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.nan_to_num(x.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    if mean is None:
        mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    if std is None:
        std = x.std(axis=0, dtype=np.float64).astype(np.float32)
        std[std < 1e-6] = 1.0
    return ((x - mean) / std).astype(np.float32, copy=False), mean, std


def sentinel_tensor(df: pl.DataFrame, feature_cols: list[str], mean=None, std=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = df.select(feature_cols).to_numpy()
    x, mean, std = standardize_matrix(x, mean, std)
    months = sorted({int(c.split("_")[1]) for c in feature_cols if c.split("_")[1].isdigit()})
    t = len(months)
    if x.shape[1] % t != 0:
        raise ValueError(f"Sentinel feature count {x.shape[1]} is not divisible by temporal length {t}")
    return x.reshape(len(df), x.shape[1] // t, t), mean, std


def alpha_tensor(df: pl.DataFrame, feature_cols: list[str], mean=None, std=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = df.select(feature_cols).to_numpy()
    return standardize_matrix(x, mean, std)


class SentinelEncoder(nn.Module):
    def __init__(self, input_channels: int, latent_dim: int, dropout: float):
        super().__init__()
        if input_channels % 2:
            raise ValueError(f"Expected Sentinel mean/std channel pairs, got {input_channels}")
        half = input_channels // 2
        self.mean_stem = nn.Sequential(nn.Conv1d(half, 96, 3, padding=1), nn.BatchNorm1d(96), nn.SiLU())
        self.std_gate = nn.Sequential(nn.Conv1d(half, 96, 3, padding=1), nn.BatchNorm1d(96), nn.Sigmoid())
        self.blocks = nn.Sequential(
            self._block(96, 128, 3, dropout),
            self._block(128, 160, 5, dropout),
            self._block(160, latent_dim, 3, dropout),
            self._block(latent_dim, latent_dim, 3, dropout),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)

    @staticmethod
    def _block(cin: int, cout: int, kernel: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv1d(cin, cout, kernel, padding=kernel // 2),
            nn.BatchNorm1d(cout),
            nn.SiLU(),
            nn.Conv1d(cout, cout, kernel, padding=kernel // 2),
            nn.BatchNorm1d(cout),
            nn.SiLU(),
            nn.Dropout(dropout * 0.55),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_mean = x[:, 0::2, :]
        x_std = x[:, 1::2, :]
        h = self.mean_stem(x_mean) * self.std_gate(x_std)
        h = self.blocks(h)
        return self.pool(h).squeeze(-1)


class AlphaEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class IntermediateFusionNet(nn.Module):
    def __init__(
        self,
        variant: str,
        sent_channels: int,
        alpha_dim: int,
        num_classes: int,
        sent_latent: int,
        alpha_hidden: int,
        dropout: float,
    ):
        super().__init__()
        self.variant = variant
        self.sentinel = SentinelEncoder(sent_channels, sent_latent, dropout)
        self.alpha = AlphaEncoder(alpha_dim, alpha_hidden, dropout)
        if variant == "sentinel_only":
            self.head = nn.Sequential(
                nn.LayerNorm(sent_latent),
                nn.Dropout(dropout),
                nn.Linear(sent_latent, sent_latent // 2),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(sent_latent // 2, num_classes),
            )
        elif variant == "concat_intermediate":
            self.head = nn.Sequential(
                nn.LayerNorm(sent_latent + alpha_hidden),
                nn.Dropout(dropout),
                nn.Linear(sent_latent + alpha_hidden, sent_latent),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(sent_latent, num_classes),
            )
        elif variant == "film_gated_intermediate":
            self.to_gamma = nn.Linear(alpha_hidden, sent_latent)
            self.to_beta = nn.Linear(alpha_hidden, sent_latent)
            self.to_gate = nn.Linear(alpha_hidden, sent_latent)
            self.head = nn.Sequential(
                nn.LayerNorm(sent_latent),
                nn.Dropout(dropout),
                nn.Linear(sent_latent, sent_latent // 2),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(sent_latent // 2, num_classes),
            )
        else:
            raise ValueError(f"Unknown E14 variant: {variant}")

    def forward(self, xs: torch.Tensor, xa: torch.Tensor) -> torch.Tensor:
        hs = self.sentinel(xs)
        if self.variant == "sentinel_only":
            return self.head(hs)
        ha = self.alpha(xa)
        if self.variant == "concat_intermediate":
            return self.head(torch.cat([hs, ha], dim=1))
        gamma = torch.tanh(self.to_gamma(ha))
        beta = self.to_beta(ha)
        gate = torch.sigmoid(self.to_gate(ha))
        fused = hs + gate * (gamma * hs + beta)
        return self.head(fused)


@torch.no_grad()
def predict_probs(model: nn.Module, xs: torch.Tensor, xa: torch.Tensor, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, preds = [], []
    for start in range(0, len(xs), batch_size):
        logits = model(xs[start:start + batch_size], xa[start:start + batch_size])
        p = torch.softmax(logits, dim=1)
        probs.append(p.detach().cpu().numpy())
        preds.append(p.argmax(1).detach().cpu().numpy())
    return np.vstack(probs), np.concatenate(preds)


def fit_variant(
    cfg: E14Config,
    variant: str,
    sent_train: np.ndarray,
    alpha_train: np.ndarray,
    y_train: np.ndarray,
    sent_val: np.ndarray,
    alpha_val: np.ndarray,
    y_val: np.ndarray,
    sent_test: np.ndarray,
    alpha_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    set_seed(cfg.random_seed)
    device = torch.device(cfg.device)
    xs_train = torch.tensor(sent_train, dtype=torch.float32, device=device)
    xa_train = torch.tensor(alpha_train, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(y_train, dtype=torch.long, device=device)
    xs_val = torch.tensor(sent_val, dtype=torch.float32, device=device)
    xa_val = torch.tensor(alpha_val, dtype=torch.float32, device=device)
    xs_test = torch.tensor(sent_test, dtype=torch.float32, device=device)
    xa_test = torch.tensor(alpha_test, dtype=torch.float32, device=device)

    loader = DataLoader(TensorDataset(xs_train, xa_train, y_train_t), batch_size=cfg.batch_size, shuffle=True)
    model = IntermediateFusionNet(
        variant=variant,
        sent_channels=sent_train.shape[1],
        alpha_dim=alpha_train.shape[1],
        num_classes=cfg.top_k,
        sent_latent=cfg.sentinel_latent_dim,
        alpha_hidden=cfg.alpha_hidden_dim,
        dropout=cfg.dropout,
    ).to(device)
    criterion = make_loss("focal_smoothed_weighted", y_train, str(device))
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
        for xb_s, xb_a, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb_s, xb_a), yb)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        _, val_pred = predict_probs(model, xs_val, xa_val, cfg.eval_batch_size)
        val_f1 = f1_score(y_val, val_pred, average="macro", zero_division=0)
        val_acc = accuracy_score(y_val, val_pred)
        scheduler.step(val_f1)
        improved = val_f1 > best_f1 + 1e-5
        if improved:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        history.append(
            {
                "variant": variant,
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "val_macro_f1": float(val_f1),
                "val_accuracy": float(val_acc),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "epoch_seconds": float(time.time() - t0),
                "is_best": bool(improved),
            }
        )
        if epoch == 1 or epoch % 5 == 0 or improved:
            mark = " *" if improved else ""
            print(f"E14 {variant} ep {epoch:03d}/{cfg.max_epochs} | loss={history[-1]['train_loss']:.4f} | val Macro-F1={val_f1:.4f}{mark}")
        if stale >= cfg.patience:
            print(f"E14 {variant}: early stopping after {cfg.patience} stale epochs")
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    probs_test, pred_test = predict_probs(model, xs_test, xa_test, cfg.eval_batch_size)
    probs_val, pred_val = predict_probs(model, xs_val, xa_val, cfg.eval_batch_size)
    metrics = {
        "variant": variant,
        "best_val_macro_f1": float(best_f1),
        "macro_f1_val": float(f1_score(y_val, pred_val, average="macro", zero_division=0)),
        "macro_f1_test": float(f1_score(y_test, pred_test, average="macro", zero_division=0)),
        "weighted_f1_test": float(f1_score(y_test, pred_test, average="weighted", zero_division=0)),
        "accuracy_test": float(accuracy_score(y_test, pred_test)),
        "kappa_test": float(cohen_kappa_score(y_test, pred_test)),
        "train_rows": int(len(y_train)),
        "val_rows": int(len(y_val)),
        "test_rows": int(len(y_test)),
    }
    del xs_train, xa_train, y_train_t, xs_val, xa_val, xs_test, xa_test, loader, model, optimizer, scheduler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return {"metrics": metrics, "history": pd.DataFrame(history), "test_probs": probs_test}


def classwise_delta(y_true: np.ndarray, base_probs: np.ndarray, new_probs: np.ndarray, class_names: list[str]) -> pd.DataFrame:
    labels = np.arange(len(class_names))
    base_pred = base_probs.argmax(axis=1)
    new_pred = new_probs.argmax(axis=1)
    return pd.DataFrame(
        {
            "class_index": labels,
            "crop": class_names,
            "n": [int(np.sum(y_true == i)) for i in labels],
            "delta_f1_pp": (f1_score(y_true, new_pred, labels=labels, average=None, zero_division=0) - f1_score(y_true, base_pred, labels=labels, average=None, zero_division=0)) * 100,
            "delta_recall_pp": (recall_score(y_true, new_pred, labels=labels, average=None, zero_division=0) - recall_score(y_true, base_pred, labels=labels, average=None, zero_division=0)) * 100,
            "delta_precision_pp": (precision_score(y_true, new_pred, labels=labels, average=None, zero_division=0) - precision_score(y_true, base_pred, labels=labels, average=None, zero_division=0)) * 100,
        }
    )


def plot_outputs(
    cfg: E14Config,
    fig_dir: Path,
    metrics: pd.DataFrame,
    history: pd.DataFrame,
    y_test: np.ndarray,
    probs_by_variant: dict[str, np.ndarray],
    class_names: list[str],
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    order = metrics.sort_values("macro_f1_test", ascending=True)
    colors = {"sentinel_only": "#2563EB", "concat_intermediate": "#7C3AED", "film_gated_intermediate": "#059669"}
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    bars = ax.barh(order["variant"], order["macro_f1_test"], color=[colors.get(v, "#64748B") for v in order["variant"]])
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Macro-F1 on test")
    ax.set_title(f"E14 intermediate fusion - {cfg.scenario_key}", fontweight="bold", pad=12)
    ax.grid(axis="x", alpha=0.25)
    for bar, value in zip(bars, order["macro_f1_test"]):
        ax.text(min(value + 0.004, 0.99), bar.get_y() + bar.get_height() / 2, f"{value:.4f}", va="center", fontsize=10)
    fig.tight_layout()
    save_figure(fig, fig_dir / "e14_variant_macro_f1_test")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(17, 5.8))
    sns.lineplot(data=history, x="epoch", y="val_macro_f1", hue="variant", ax=axes[0], linewidth=2.3)
    axes[0].set_title("Validation Macro-F1")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Macro-F1")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, title="Variant", fontsize=9, title_fontsize=10, loc="lower right")
    sns.lineplot(data=history, x="epoch", y="train_loss", hue="variant", ax=axes[1], linewidth=2.3, legend=False)
    axes[1].set_title("Training loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-entropy / focal loss")
    axes[1].grid(alpha=0.25)
    fig.suptitle(f"E14 training dynamics - {cfg.scenario_key}", fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_figure(fig, fig_dir / "e14_training_curves")
    plt.close(fig)

    best = metrics.sort_values("best_val_macro_f1", ascending=False).iloc[0]["variant"]
    base = "sentinel_only"
    if best != base:
        delta = classwise_delta(y_test, probs_by_variant[base], probs_by_variant[best], class_names).sort_values("delta_f1_pp")
        fig, ax = plt.subplots(figsize=(11.8, 6.5))
        palette = ["#DC2626" if v < 0 else "#059669" for v in delta["delta_f1_pp"]]
        bars = ax.barh(delta["crop"], delta["delta_f1_pp"], color=palette)
        ax.axvline(0, color="#111827", linewidth=1)
        ax.set_xlabel(f"Class F1 gain of {best} over Sentinel-only (pp)")
        ax.set_title(f"E14 class-wise effect - {cfg.scenario_key}", fontweight="bold", pad=12)
        ax.grid(axis="x", alpha=0.25)
        for bar, value in zip(bars, delta["delta_f1_pp"]):
            ax.text(value + (0.15 if value >= 0 else -0.15), bar.get_y() + bar.get_height() / 2, f"{value:+.1f}", va="center", ha="left" if value >= 0 else "right", fontsize=9)
        fig.tight_layout()
        save_figure(fig, fig_dir / "e14_per_class_f1_delta_best_fusion_vs_sentinel")
        plt.close(fig)

        labels = np.arange(len(class_names))
        cm_base = confusion_matrix(y_test, probs_by_variant[base].argmax(axis=1), labels=labels, normalize="true")
        cm_best = confusion_matrix(y_test, probs_by_variant[best].argmax(axis=1), labels=labels, normalize="true")
        diff = (cm_best - cm_base) * 100.0
        fig, axes = plt.subplots(1, 3, figsize=(25, 8.5), gridspec_kw={"width_ratios": [1, 1, 1.08]})
        common_heatmap = dict(
            vmin=0,
            vmax=1,
            annot=True,
            fmt=".1%",
            cbar=False,
            xticklabels=class_names,
            yticklabels=class_names,
            square=True,
            linewidths=0.35,
            linecolor="white",
            annot_kws={"fontsize": 7.4},
        )
        sns.heatmap(cm_base, ax=axes[0], cmap="Blues", **common_heatmap)
        axes[0].set_title("Sentinel-only")
        sns.heatmap(cm_best, ax=axes[1], cmap="Purples", **common_heatmap)
        axes[1].set_title(best)
        vmax = max(2.0, float(np.nanmax(np.abs(diff))))
        sns.heatmap(
            diff,
            ax=axes[2],
            cmap="RdYlGn",
            center=0,
            vmin=-vmax,
            vmax=vmax,
            annot=True,
            fmt="+.2f",
            cbar_kws={"label": f"{best} - Sentinel-only (pp)"},
            xticklabels=class_names,
            yticklabels=class_names,
            square=True,
            linewidths=0.35,
            linecolor="white",
            annot_kws={"fontsize": 7.4},
        )
        axes[2].set_title("Difference (row-normalized, pp)")
        for ax in axes:
            ax.set_xlabel("Predicted crop")
            ax.set_ylabel("True crop")
            ax.tick_params(axis="x", rotation=45, labelsize=8)
            ax.tick_params(axis="y", rotation=0, labelsize=8)
            for label in ax.get_xticklabels():
                label.set_ha("right")
        fig.suptitle(f"E14 confusion audit - {cfg.scenario_key}", fontweight="bold", y=1.02)
        fig.tight_layout(rect=[0, 0, 1, 0.96], w_pad=2.6)
        save_figure(fig, fig_dir / "e14_confusion_best_fusion_vs_sentinel")
        plt.close(fig)


def run_scenario(cfg: E14Config) -> pd.DataFrame:
    set_seed(cfg.random_seed)
    output_root = cfg.workspace_root / "output" / "experiments" / cfg.experiment_name / cfg.scenario_key
    report_dir = output_root / "reports"
    fig_dir = output_root / "figures"
    pred_dir = output_root / "predictions"
    for p in [report_dir, fig_dir, pred_dir]:
        p.mkdir(parents=True, exist_ok=True)

    train_path = scenario_path(cfg, "train")
    sent_cols = discover_sentinel_columns_ordered(train_path, cfg.include_ndvi)
    alpha_cols = discover_alphaearth_columns(train_path, cfg.include_alpha_std)
    pd.DataFrame(
        [
            {"block": "sentinel", "feature_count": len(sent_cols), "features": "|".join(sent_cols)},
            {"block": "alphaearth", "feature_count": len(alpha_cols), "features": "|".join(alpha_cols)},
        ]
    ).to_csv(report_dir / "e14_feature_manifest.csv", index=False)

    train_raw = load_split(cfg, "train", sent_cols, alpha_cols)
    classes = top_classes(train_raw, cfg.target_col, cfg.top_k)
    name_lookup = load_crop_name_lookup(cfg.workspace_root)
    class_names = [name_lookup.get(int(c), str(c)) for c in classes]
    class_map = pd.DataFrame({"class_index": range(len(classes)), "crop_code": classes, "crop_name": class_names})
    class_map.to_csv(report_dir / "e14_class_index_mapping.csv", index=False)
    # Hard guard against accidentally using old ambiguous classes.
    forbidden = {790, 911}
    accidental = forbidden.intersection(set(map(int, classes)))
    if accidental:
        raise AssertionError(f"E14 received ambiguous clean-taxonomy classes: {sorted(accidental)}")

    train_df = filter_and_encode(train_raw, cfg.target_col, classes)
    val_df = filter_and_encode(load_split(cfg, "val", sent_cols, alpha_cols), cfg.target_col, classes)
    test_df = filter_and_encode(load_split(cfg, "test", sent_cols, alpha_cols), cfg.target_col, classes)
    del train_raw
    gc.collect()

    xs_train, sent_mean, sent_std = sentinel_tensor(train_df, sent_cols)
    xs_val, _, _ = sentinel_tensor(val_df, sent_cols, sent_mean, sent_std)
    xs_test, _, _ = sentinel_tensor(test_df, sent_cols, sent_mean, sent_std)
    xa_train, alpha_mean, alpha_std = alpha_tensor(train_df, alpha_cols)
    xa_val, _, _ = alpha_tensor(val_df, alpha_cols, alpha_mean, alpha_std)
    xa_test, _, _ = alpha_tensor(test_df, alpha_cols, alpha_mean, alpha_std)
    y_train = train_df["_y"].to_numpy().astype(np.int64)
    y_val = val_df["_y"].to_numpy().astype(np.int64)
    y_test = test_df["_y"].to_numpy().astype(np.int64)

    variants = ["sentinel_only", "concat_intermediate", "film_gated_intermediate"]
    rows = []
    histories = []
    probs_by_variant = {}
    for variant in variants:
        result = fit_variant(cfg, variant, xs_train, xa_train, y_train, xs_val, xa_val, y_val, xs_test, xa_test, y_test)
        rows.append(result["metrics"])
        histories.append(result["history"])
        probs_by_variant[variant] = result["test_probs"]
        if cfg.save_predictions:
            frame = pd.DataFrame({"true_label": y_test, "pred_label": result["test_probs"].argmax(axis=1)})
            for i in range(result["test_probs"].shape[1]):
                frame[f"prob_{i}"] = result["test_probs"][:, i].astype(np.float32)
            frame.to_csv(pred_dir / f"preds_{variant}_test.csv", index=False)

    metrics = pd.DataFrame(rows).sort_values("macro_f1_test", ascending=False)
    history = pd.concat(histories, ignore_index=True)
    metrics.insert(0, "scenario_key", cfg.scenario_key)
    metrics.insert(0, "experiment", cfg.experiment_name)
    metrics.to_csv(report_dir / "e14_variant_metrics.csv", index=False)
    history.to_csv(report_dir / "e14_training_history.csv", index=False)
    best = metrics.sort_values("best_val_macro_f1", ascending=False).iloc[0]
    pd.DataFrame([best]).to_csv(report_dir / "e14_selected_by_validation.csv", index=False)
    plot_outputs(cfg, fig_dir, metrics, history, y_test, probs_by_variant, class_names)
    print(metrics[["variant", "best_val_macro_f1", "macro_f1_test", "accuracy_test"]])
    return metrics


def aggregate_scenarios(workspace_root: Path, experiment_name: str) -> None:
    output_root = workspace_root / "output" / "experiments" / experiment_name
    agg_dir = output_root / "_all_scenarios"
    report_dir = agg_dir / "reports"
    fig_dir = agg_dir / "figures"
    report_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    histories = []
    for sk in SCENARIO_KEYS_ORDERED:
        m = output_root / sk / "reports" / "e14_variant_metrics.csv"
        h = output_root / sk / "reports" / "e14_training_history.csv"
        if m.exists():
            rows.append(pd.read_csv(m))
        if h.exists():
            hh = pd.read_csv(h)
            hh["scenario_key"] = sk
            histories.append(hh)
    if not rows:
        print("No E14 scenario outputs to aggregate.")
        return
    metrics = pd.concat(rows, ignore_index=True)
    metrics.to_csv(report_dir / "e14_all_scenarios_variant_metrics.csv", index=False)
    if histories:
        pd.concat(histories, ignore_index=True).to_csv(report_dir / "e14_all_scenarios_training_history.csv", index=False)
    fig, ax = plt.subplots(figsize=(13.8, 6.2))
    sns.barplot(data=metrics, x="scenario_key", y="macro_f1_test", hue="variant", ax=ax, palette=["#2563EB", "#7C3AED", "#059669"])
    ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("Scenario")
    ax.set_ylabel("Macro-F1 on test")
    ax.set_title("E14 intermediate fusion across scenarios", fontweight="bold", pad=12)
    ax.grid(axis="y", alpha=0.25)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.4f", fontsize=8, padding=2)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, title=None)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    save_figure(fig, fig_dir / "e14_all_scenarios_macro_f1_test")
    plt.close(fig)

    selected = metrics.sort_values("best_val_macro_f1", ascending=False).groupby("scenario_key", as_index=False).head(1)
    selected.to_csv(report_dir / "e14_selected_by_validation_all_scenarios.csv", index=False)


def run_from_environment() -> None:
    workspace_root = Path.cwd()
    if workspace_root.name == "notebooks":
        workspace_root = workspace_root.parent
    cfg = config_from_environment(workspace_root)
    if cfg.scenario_key.lower() == "all":
        for sk in SCENARIO_KEYS_ORDERED:
            child = config_from_environment(workspace_root)
            child.scenario_key = sk
            run_scenario(child)
        aggregate_scenarios(workspace_root, cfg.experiment_name)
    else:
        run_scenario(cfg)


if __name__ == "__main__":
    run_from_environment()
