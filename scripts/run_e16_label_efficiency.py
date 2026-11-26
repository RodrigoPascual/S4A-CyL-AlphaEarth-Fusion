from __future__ import annotations

import gc
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from alphaearth_ablation_utils import (
    AlphaEarthAblationConfig,
    discover_alphaearth_columns,
    fit_alpha_variant,
)
from e07_dynamic_ensembler import (
    RouterConfig,
    build_router_features,
    classification_metrics,
    mix_probabilities,
    predict_model,
    train_model,
)
from sentinel_ablation_utils import (
    SCENARIO_KEYS_ORDERED,
    SCENARIO_TO_DIR,
    SentinelAblationConfig,
    discover_sentinel_columns,
    filter_and_encode,
    top_classes,
    fit_variant,
)
from run_e07_experiment import _best_global_weight


matplotlib.use("Agg")
matplotlib.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 140,
        "savefig.dpi": 420,
    }
)
import matplotlib.pyplot as plt


sns.set_theme(style="whitegrid", context="talk")


@dataclass
class E16Config:
    workspace_root: Path
    data_root: Path
    experiment_name: str = "E16_label_efficiency_clean_taxonomy"
    scenario_key: str = "S3_Temporal"
    target_col: str = "label_original_meta_sent"
    top_k: int = 10
    train_fractions: tuple[float, ...] = (0.001, 0.003, 0.01, 0.03, 0.10, 0.30, 1.0)
    seeds: tuple[int, ...] = (42, 43, 44)
    min_per_class: int = 25
    include_ndvi: bool = True
    include_alpha_std: bool = True
    max_epochs: int = 120
    patience: int = 18
    sentinel_batch_size: int = 8192
    alpha_batch_size: int = 16384
    eval_batch_size: int = 65536
    router_meta_select_size: float = 0.30
    router_dropout: float = 0.25
    router_penalty: float = 0.03
    router_high_conf_threshold: float = 0.90
    router_max_epochs: int = 80
    router_patience: int = 12
    router_batch_size: int = 8192
    skip_existing: bool = True
    clean_stale_outputs: bool = False
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")


def _tuple_floats(name: str, default: str) -> tuple[float, ...]:
    return tuple(float(x.strip()) for x in os.environ.get(name, default).split(",") if x.strip())


def _tuple_ints(name: str, default: str) -> tuple[int, ...]:
    return tuple(int(x.strip()) for x in os.environ.get(name, default).split(",") if x.strip())


def config_from_environment(workspace_root: Path) -> E16Config:
    return E16Config(
        workspace_root=workspace_root,
        data_root=Path(
            os.environ.get(
                "E16_DATA_ROOT",
                str(workspace_root / "data" / "02_processed_v3_clean_taxonomy"),
            )
        ),
        experiment_name=os.environ.get("E16_EXPERIMENT_NAME", "E16_label_efficiency_clean_taxonomy"),
        scenario_key=os.environ.get("E16_SCENARIO_KEY", "S3_Temporal"),
        train_fractions=_tuple_floats(
            "E16_TRAIN_FRACTIONS",
            "0.001,0.003,0.01,0.03,0.10,0.30,1.0",
        ),
        seeds=_tuple_ints("E16_SEEDS", "42,43,44"),
        min_per_class=int(os.environ.get("E16_MIN_PER_CLASS", "25")),
        include_ndvi=bool(int(os.environ.get("E16_INCLUDE_NDVI", "1"))),
        include_alpha_std=bool(int(os.environ.get("E16_INCLUDE_ALPHA_STD", "1"))),
        max_epochs=int(os.environ.get("E16_MAX_EPOCHS", "120")),
        patience=int(os.environ.get("E16_PATIENCE", "18")),
        sentinel_batch_size=int(os.environ.get("E16_SENTINEL_BATCH_SIZE", "8192")),
        alpha_batch_size=int(os.environ.get("E16_ALPHA_BATCH_SIZE", "16384")),
        eval_batch_size=int(os.environ.get("E16_EVAL_BATCH_SIZE", "65536")),
        router_meta_select_size=float(os.environ.get("E16_ROUTER_META_SELECT_SIZE", "0.30")),
        router_dropout=float(os.environ.get("E16_ROUTER_DROPOUT", "0.25")),
        router_penalty=float(os.environ.get("E16_ROUTER_PENALTY", "0.03")),
        router_high_conf_threshold=float(os.environ.get("E16_ROUTER_HIGH_CONF_THRESHOLD", "0.90")),
        router_max_epochs=int(os.environ.get("E16_ROUTER_MAX_EPOCHS", "80")),
        router_patience=int(os.environ.get("E16_ROUTER_PATIENCE", "12")),
        router_batch_size=int(os.environ.get("E16_ROUTER_BATCH_SIZE", "8192")),
        skip_existing=bool(int(os.environ.get("E16_SKIP_EXISTING", "1"))),
        clean_stale_outputs=bool(int(os.environ.get("E16_CLEAN_STALE_OUTPUTS", "0"))),
        device=os.environ.get("E16_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"),
    )


def _scenario_root(cfg: E16Config, scenario_key: str) -> Path:
    return cfg.workspace_root / "output" / "experiments" / cfg.experiment_name / scenario_key


def _save_figure(fig: plt.Figure, path_without_suffix: Path) -> None:
    path_without_suffix.parent.mkdir(parents=True, exist_ok=True)
    for suffix in [".png", ".pdf", ".svg"]:
        fig.savefig(path_without_suffix.with_suffix(suffix), bbox_inches="tight")
    plt.close(fig)


def _load_train_labels(cfg: E16Config, scenario_key: str) -> tuple[np.ndarray, list[int]]:
    path = cfg.data_root / SCENARIO_TO_DIR[scenario_key] / "train_fused_clean.csv.gz"
    train_targets = pl.scan_csv(path).select(cfg.target_col).collect(engine="streaming")
    classes = top_classes(train_targets, cfg.target_col, cfg.top_k)
    encoded = filter_and_encode(train_targets, cfg.target_col, classes)
    return encoded["_y"].to_numpy().astype(np.int64), [int(c) for c in classes]


def _stratified_fraction_indices(
    y: np.ndarray,
    fraction: float,
    seed: int,
    min_per_class: int,
) -> np.ndarray:
    if fraction >= 0.999999:
        return np.arange(len(y), dtype=np.int64)
    rng = np.random.default_rng(seed)
    selected: list[np.ndarray] = []
    for class_id in np.sort(np.unique(y)):
        class_idx = np.flatnonzero(y == class_id)
        requested = int(round(len(class_idx) * fraction))
        take = min(len(class_idx), max(min_per_class, requested))
        selected.append(rng.choice(class_idx, size=take, replace=False))
    out = np.concatenate(selected).astype(np.int64)
    rng.shuffle(out)
    return out


def _load_context(
    cfg: E16Config,
    scenario_key: str,
    split: str,
    class_codes: list[int],
) -> pd.DataFrame:
    path = cfg.data_root / SCENARIO_TO_DIR[scenario_key] / f"{split}_fused_clean.csv.gz"
    lf = pl.scan_csv(path)
    columns = lf.collect_schema().names()
    sent_std_cols = [c for c in columns if "_vec_sent" in c and "_std_" in c]
    alph_std_cols = [c for c in columns if c.startswith("A") and c.endswith("_std_vec_alph")]

    exprs: list[pl.Expr] = []
    if cfg.target_col in columns:
        exprs.append(pl.col(cfg.target_col))
    pixel_source = next(
        (
            c
            for c in [
                "total_pixels_reconstructed_meta_recon",
                "total_pixels_parcel_meta_sent",
                "pixels_count_meta_sent",
                "pixel_count",
            ]
            if c in columns
        ),
        None,
    )
    if pixel_source:
        exprs.append(pl.col(pixel_source).cast(pl.Float64).alias("pixels_count_meta_sent"))
        exprs.append(pl.col(pixel_source).cast(pl.Float64).alias("total_pixels_parcel_meta_sent"))
    else:
        exprs.append(pl.lit(0.0).alias("pixels_count_meta_sent"))
        exprs.append(pl.lit(0.0).alias("total_pixels_parcel_meta_sent"))

    if "is_reconstructed" in columns:
        exprs.append(pl.col("is_reconstructed").cast(pl.Float64).alias("is_reconstructed_meta_recon"))
    else:
        exprs.append(pl.lit(0.0).alias("is_reconstructed_meta_recon"))
    exprs.append(pl.lit(1.0).alias("dominant_pixel_share_meta_recon"))
    exprs.append(pl.col(pixel_source).cast(pl.Float64).alias("dominant_pixels_meta_recon") if pixel_source else pl.lit(0.0).alias("dominant_pixels_meta_recon"))
    if sent_std_cols:
        exprs.append(pl.mean_horizontal(*[pl.col(c) for c in sent_std_cols]).alias("sent_std_mean_all"))
        exprs.append(pl.max_horizontal(*[pl.col(c) for c in sent_std_cols]).alias("sent_std_max_all"))
    else:
        exprs.append(pl.lit(0.0).alias("sent_std_mean_all"))
        exprs.append(pl.lit(0.0).alias("sent_std_max_all"))
    if alph_std_cols:
        exprs.append(pl.mean_horizontal(*[pl.col(c) for c in alph_std_cols]).alias("alph_std_mean_all"))
        exprs.append(pl.max_horizontal(*[pl.col(c) for c in alph_std_cols]).alias("alph_std_max_all"))
    else:
        exprs.append(pl.lit(0.0).alias("alph_std_mean_all"))
        exprs.append(pl.lit(0.0).alias("alph_std_max_all"))
    if cfg.target_col in columns:
        lf = lf.filter(pl.col(cfg.target_col).is_in(class_codes))
    return lf.select(exprs).collect(engine="streaming").to_pandas()


def _router_config(cfg: E16Config, seed: int) -> RouterConfig:
    return RouterConfig(
        name=f"e16_regularized_router_drop{cfg.router_dropout:.2f}_pen{cfg.router_penalty:.3f}",
        model_type="router",
        hidden_dims=(128, 64),
        network_dropout=0.15,
        expert_dropout=cfg.router_dropout,
        high_confidence_penalty=cfg.router_penalty,
        high_confidence_threshold=cfg.router_high_conf_threshold,
        learning_rate=1e-3,
        weight_decay=1e-4,
        batch_size=cfg.router_batch_size,
        max_epochs=cfg.router_max_epochs,
        patience=cfg.router_patience,
        seed=seed,
    )


def _append_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        frame = pd.concat([old, frame], ignore_index=True)
    frame.to_csv(path, index=False)


def _combo_done(report_path: Path, scenario_key: str, fraction: float, seed: int) -> bool:
    if not report_path.exists():
        return False
    frame = pd.read_csv(report_path)
    if frame.empty:
        return False
    mask = (
        (frame["scenario_key"] == scenario_key)
        & np.isclose(frame["train_fraction_requested"].astype(float), float(fraction))
        & (frame["seed"].astype(int) == int(seed))
    )
    expected = {"Sentinel-only", "AlphaEarth-only", "Late fusion", "E07 router"}
    return expected.issubset(set(frame.loc[mask, "model"].astype(str)))


def _drop_combo_rows(path: Path, scenario_key: str, fraction: float, seed: int) -> None:
    if not path.exists():
        return
    frame = pd.read_csv(path)
    if frame.empty:
        return
    mask = (
        (frame["scenario_key"] == scenario_key)
        & np.isclose(frame["train_fraction_requested"].astype(float), float(fraction))
        & (frame["seed"].astype(int) == int(seed))
    )
    if mask.any():
        frame.loc[~mask].to_csv(path, index=False)


def _evaluate_router(
    cfg: E16Config,
    seed: int,
    sent_val_probs: np.ndarray,
    alpha_val_probs: np.ndarray,
    y_val: np.ndarray,
    sent_test_probs: np.ndarray,
    alpha_test_probs: np.ndarray,
    y_test: np.ndarray,
    val_context: pd.DataFrame,
    test_context: pd.DataFrame,
) -> tuple[dict, pd.DataFrame]:
    if len(val_context) != len(sent_val_probs):
        raise ValueError(
            f"Validation context/probability length mismatch: "
            f"context={len(val_context):,}, probabilities={len(sent_val_probs):,}"
        )
    if len(test_context) != len(sent_test_probs):
        raise ValueError(
            f"Test context/probability length mismatch: "
            f"context={len(test_context):,}, probabilities={len(sent_test_probs):,}"
        )
    all_val_indices = np.arange(len(y_val))
    meta_fit, meta_select = train_test_split(
        all_val_indices,
        test_size=cfg.router_meta_select_size,
        random_state=seed,
        stratify=y_val,
    )
    val_features = build_router_features(sent_val_probs, alpha_val_probs, val_context, include_context=True)
    test_features = build_router_features(sent_test_probs, alpha_test_probs, test_context, include_context=True)
    result = train_model(
        _router_config(cfg, seed),
        val_features.iloc[meta_fit],
        sent_val_probs[meta_fit],
        alpha_val_probs[meta_fit],
        y_val[meta_fit],
        val_features.iloc[meta_select],
        sent_val_probs[meta_select],
        alpha_val_probs[meta_select],
        y_val[meta_select],
        cfg.device,
    )
    test_probs, test_gate = predict_model(
        result,
        test_features,
        sent_test_probs,
        alpha_test_probs,
        cfg.device,
        batch_size=cfg.router_batch_size,
    )
    metrics = classification_metrics(y_test, test_probs)
    metrics.update(
        {
            "router_best_meta_select_macro_f1": float(result.best_macro_f1),
            "router_best_epoch": int(result.best_epoch),
            "router_mean_alpha_gate_test": float(np.nanmean(test_gate)),
            "router_meta_fit_rows": int(len(meta_fit)),
            "router_meta_select_rows": int(len(meta_select)),
        }
    )
    return metrics, result.history


def run_scenario(cfg: E16Config, scenario_key: str) -> None:
    scenario_root = _scenario_root(cfg, scenario_key)
    report_dir = scenario_root / "reports"
    fig_dir = scenario_root / "figures"
    history_dir = scenario_root / "histories"
    for path in [report_dir, fig_dir, history_dir]:
        path.mkdir(parents=True, exist_ok=True)
    if cfg.clean_stale_outputs and scenario_root.exists():
        shutil.rmtree(scenario_root)
        for path in [report_dir, fig_dir, history_dir]:
            path.mkdir(parents=True, exist_ok=True)

    metrics_path = report_dir / "e16_label_efficiency_metrics.csv"
    subset_path = report_dir / "e16_subset_summary.csv"
    if cfg.clean_stale_outputs:
        for path in [metrics_path, subset_path]:
            if path.exists():
                path.unlink()

    print(f"\n{'=' * 90}")
    print(f"E16 LABEL EFFICIENCY | {scenario_key}")
    print(f"Fractions: {cfg.train_fractions}")
    print(f"Seeds: {cfg.seeds}")
    print(f"Full validation and full test are fixed across every training subset.")
    print(f"{'=' * 90}")

    train_path = cfg.data_root / SCENARIO_TO_DIR[scenario_key] / "train_fused_clean.csv.gz"
    sentinel_cols = discover_sentinel_columns(train_path, include_ndvi=cfg.include_ndvi)
    alpha_cols = discover_alphaearth_columns(train_path, include_std=cfg.include_alpha_std)
    y_train_full, class_codes = _load_train_labels(cfg, scenario_key)
    val_context = _load_context(cfg, scenario_key, "val", class_codes)
    test_context = _load_context(cfg, scenario_key, "test", class_codes)

    for fraction in cfg.train_fractions:
        for seed in cfg.seeds:
            if cfg.skip_existing and _combo_done(metrics_path, scenario_key, fraction, seed):
                print(f"Skipping existing {scenario_key} fraction={fraction:g} seed={seed}")
                continue
            _drop_combo_rows(metrics_path, scenario_key, fraction, seed)
            _drop_combo_rows(subset_path, scenario_key, fraction, seed)
            train_indices = _stratified_fraction_indices(
                y_train_full,
                fraction,
                seed,
                cfg.min_per_class,
            )
            subset_counts = pd.Series(y_train_full[train_indices]).value_counts().sort_index()
            subset_rows = [
                {
                    "scenario_key": scenario_key,
                    "train_fraction_requested": fraction,
                    "seed": seed,
                    "class_index": int(k),
                    "class_code": int(class_codes[int(k)]),
                    "subset_rows": int(v),
                    "full_train_rows_top10": int(len(y_train_full)),
                    "actual_fraction_top10": float(len(train_indices) / len(y_train_full)),
                }
                for k, v in subset_counts.items()
            ]
            _append_csv(subset_path, subset_rows)
            print(
                f"\n--- {scenario_key} | requested={fraction:g} | actual_rows={len(train_indices):,} "
                f"({len(train_indices) / len(y_train_full):.4%}) | seed={seed} ---"
            )

            sentinel_cfg = SentinelAblationConfig(
                workspace_root=cfg.workspace_root,
                data_root=cfg.data_root,
                experiment_name=cfg.experiment_name,
                scenario_key=scenario_key,
                target_col=cfg.target_col,
                top_k=cfg.top_k,
                max_epochs=cfg.max_epochs,
                patience=cfg.patience,
                batch_size=cfg.sentinel_batch_size,
                eval_batch_size=cfg.eval_batch_size,
                random_seed=seed,
                device=cfg.device,
            )
            alpha_cfg = AlphaEarthAblationConfig(
                workspace_root=cfg.workspace_root,
                data_root=cfg.data_root,
                experiment_name=cfg.experiment_name,
                scenario_key=scenario_key,
                target_col=cfg.target_col,
                top_k=cfg.top_k,
                include_std=cfg.include_alpha_std,
                max_epochs=cfg.max_epochs,
                patience=cfg.patience,
                batch_size=cfg.alpha_batch_size,
                eval_batch_size=cfg.eval_batch_size,
                random_seed=seed,
                save_predictions=False,
                save_models=False,
                device=cfg.device,
            )

            tag = f"frac{fraction:g}_seed{seed}".replace(".", "p")
            sent = fit_variant(
                sentinel_cfg,
                f"sentinel_std_gate_{tag}",
                sentinel_cols,
                loss_strategy="focal_smoothed_weighted",
                train_indices=train_indices,
            )
            alph = fit_alpha_variant(
                alpha_cfg,
                f"alphaearth_meanstd_{tag}",
                alpha_cols,
                loss_strategy="focal_smoothed_weighted",
                train_indices=train_indices,
            )
            if not np.array_equal(sent["y_val"], alph["y_val"]) or not np.array_equal(sent["y_test"], alph["y_test"]):
                raise ValueError("Sentinel and AlphaEarth label order differ; cannot fuse probabilities safely.")

            sentinel_weight, val_late_macro = _best_global_weight(
                sent["val_probs"],
                alph["val_probs"],
                sent["y_val"],
            )
            alpha_weight = 1.0 - sentinel_weight
            late_test_probs = mix_probabilities(
                sent["test_probs"],
                alph["test_probs"],
                np.full(len(sent["y_test"]), alpha_weight),
            )
            late_metrics = classification_metrics(sent["y_test"], late_test_probs)
            router_metrics, router_history = _evaluate_router(
                cfg,
                seed,
                sent["val_probs"],
                alph["val_probs"],
                sent["y_val"],
                sent["test_probs"],
                alph["test_probs"],
                sent["y_test"],
                val_context,
                test_context,
            )
            router_history.assign(
                scenario_key=scenario_key,
                train_fraction_requested=fraction,
                seed=seed,
            ).to_csv(history_dir / f"router_history_{tag}.csv", index=False)
            sent["history"].assign(
                scenario_key=scenario_key,
                train_fraction_requested=fraction,
                seed=seed,
            ).to_csv(history_dir / f"sentinel_history_{tag}.csv", index=False)
            alph["history"].assign(
                scenario_key=scenario_key,
                train_fraction_requested=fraction,
                seed=seed,
            ).to_csv(history_dir / f"alphaearth_history_{tag}.csv", index=False)

            common = {
                "scenario_key": scenario_key,
                "train_fraction_requested": fraction,
                "actual_fraction_top10": float(len(train_indices) / len(y_train_full)),
                "train_rows_fit": int(len(train_indices)),
                "full_train_rows_top10": int(len(y_train_full)),
                "seed": seed,
                "val_rows": int(len(sent["y_val"])),
                "test_rows": int(len(sent["y_test"])),
                "class_codes": "|".join(map(str, class_codes)),
                "class_names": "|".join(sent["class_names"]),
            }
            rows = []
            for model_name, metrics in [
                ("Sentinel-only", sent["metrics"]),
                ("AlphaEarth-only", alph["metrics"]),
            ]:
                rows.append(
                    {
                        **common,
                        "model": model_name,
                        "macro_f1_val": metrics.get("macro_f1_val", np.nan),
                        "macro_f1_test": metrics["macro_f1_test"],
                        "weighted_f1_test": metrics["weighted_f1_test"],
                        "accuracy_test": metrics["accuracy_test"],
                        "kappa_test": metrics["kappa_test"],
                        "w_sentinel_from_val": np.nan,
                        "w_alpha_from_val": np.nan,
                        "selected_by_val": False,
                    }
                )
            rows.append(
                {
                    **common,
                    "model": "Late fusion",
                    "macro_f1_val": val_late_macro,
                    "macro_f1_test": late_metrics["macro_f1"],
                    "weighted_f1_test": late_metrics["weighted_f1"],
                    "accuracy_test": late_metrics["accuracy"],
                    "kappa_test": late_metrics["kappa"],
                    "w_sentinel_from_val": sentinel_weight,
                    "w_alpha_from_val": alpha_weight,
                    "selected_by_val": False,
                }
            )
            rows.append(
                {
                    **common,
                    "model": "E07 router",
                    "macro_f1_val": router_metrics["router_best_meta_select_macro_f1"],
                    "macro_f1_test": router_metrics["macro_f1"],
                    "weighted_f1_test": router_metrics["weighted_f1"],
                    "accuracy_test": router_metrics["accuracy"],
                    "kappa_test": router_metrics["kappa"],
                    "w_sentinel_from_val": np.nan,
                    "w_alpha_from_val": router_metrics["router_mean_alpha_gate_test"],
                    "selected_by_val": True,
                }
            )
            _append_csv(metrics_path, rows)
            print(pd.DataFrame(rows)[["model", "macro_f1_test", "train_rows_fit", "seed"]])
            del sent, alph, late_test_probs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

    plot_scenario(cfg.workspace_root, cfg.experiment_name, scenario_key)


def _summary_frame(metrics: pd.DataFrame) -> pd.DataFrame:
    frame = metrics.copy()
    frame["fraction_label"] = frame["actual_fraction_top10"].map(lambda x: f"{100 * x:.2f}%")
    return (
        frame.groupby(["scenario_key", "actual_fraction_top10", "fraction_label", "model"], as_index=False)
        .agg(
            macro_f1_mean=("macro_f1_test", "mean"),
            macro_f1_std=("macro_f1_test", "std"),
            train_rows_mean=("train_rows_fit", "mean"),
            seeds=("seed", "nunique"),
        )
        .sort_values(["scenario_key", "actual_fraction_top10", "model"])
    )


def plot_scenario(workspace_root: Path, experiment_name: str, scenario_key: str) -> None:
    root = workspace_root / "output" / "experiments" / experiment_name / scenario_key
    metrics_path = root / "reports" / "e16_label_efficiency_metrics.csv"
    if not metrics_path.exists():
        return
    metrics = pd.read_csv(metrics_path)
    summary = _summary_frame(metrics)
    summary.to_csv(root / "reports" / "e16_label_efficiency_summary.csv", index=False)
    colors = {
        "Sentinel-only": "#2563EB",
        "AlphaEarth-only": "#F28E2B",
        "Late fusion": "#059669",
        "E07 router": "#7C3AED",
    }
    fig, ax = plt.subplots(figsize=(13, 7))
    for model, model_df in summary.groupby("model"):
        model_df = model_df.sort_values("actual_fraction_top10")
        x = model_df["actual_fraction_top10"].to_numpy()
        y = model_df["macro_f1_mean"].to_numpy()
        yerr = model_df["macro_f1_std"].fillna(0).to_numpy()
        ax.plot(x, y, marker="o", linewidth=2.8, label=model, color=colors.get(model))
        ax.fill_between(x, y - yerr, y + yerr, color=colors.get(model), alpha=0.12)
        for xx, yy, rows in zip(x, y, model_df["train_rows_mean"]):
            if model in ["Sentinel-only", "E07 router"]:
                ax.text(xx, yy + 0.003, f"{int(rows):,}", fontsize=8, ha="center", va="bottom")
    ax.set_xscale("log")
    ax.set_ylim(0.45, 1.0)
    ax.set_xlabel("Fraction of available training parcel-years (log scale)")
    ax.set_ylabel("Macro-F1 on full test")
    ax.set_title(f"E16 label efficiency: full validation/test fixed - {scenario_key}", fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.25)
    _save_figure(fig, root / "figures" / "e16_macro_f1_by_train_fraction")

    pivot = summary.pivot_table(index=["actual_fraction_top10", "fraction_label"], columns="model", values="macro_f1_mean").reset_index()
    for model in ["AlphaEarth-only", "Late fusion", "E07 router"]:
        if model in pivot.columns and "Sentinel-only" in pivot.columns:
            pivot[f"{model}_gain_over_sentinel"] = pivot[model] - pivot["Sentinel-only"]
            pivot[f"{model}_relative_error_reduction"] = (
                pivot[f"{model}_gain_over_sentinel"] / (1.0 - pivot["Sentinel-only"]).clip(lower=1e-8)
            )
    pivot.to_csv(root / "reports" / "e16_gain_over_sentinel_summary.csv", index=False)

    gain_cols = [c for c in pivot.columns if c.endswith("_gain_over_sentinel")]
    fig, ax = plt.subplots(figsize=(13, 7))
    for col in gain_cols:
        label = col.replace("_gain_over_sentinel", "")
        ax.plot(
            pivot["actual_fraction_top10"],
            pivot[col],
            marker="o",
            linewidth=2.8,
            label=label,
            color=colors.get(label),
        )
    ax.axhline(0, color="#111827", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("Fraction of available training parcel-years (log scale)")
    ax.set_ylabel("Macro-F1 gain over Sentinel-only")
    ax.set_title(f"E16 AlphaEarth contribution under label scarcity - {scenario_key}", fontweight="bold")
    ax.legend(loc="best", frameon=True)
    ax.grid(alpha=0.25)
    _save_figure(fig, root / "figures" / "e16_gain_over_sentinel_by_train_fraction")


def aggregate_scenarios(workspace_root: Path, experiment_name: str, scenario_keys: list[str]) -> None:
    rows = []
    for scenario_key in scenario_keys:
        path = workspace_root / "output" / "experiments" / experiment_name / scenario_key / "reports" / "e16_label_efficiency_metrics.csv"
        if path.exists():
            rows.append(pd.read_csv(path))
    out_root = workspace_root / "output" / "experiments" / experiment_name / "_all_scenarios"
    (out_root / "reports").mkdir(parents=True, exist_ok=True)
    (out_root / "figures").mkdir(parents=True, exist_ok=True)
    if not rows:
        print("No E16 scenario metrics found for aggregation.")
        return
    metrics = pd.concat(rows, ignore_index=True)
    metrics.to_csv(out_root / "reports" / "e16_all_metrics.csv", index=False)
    summary = _summary_frame(metrics)
    summary.to_csv(out_root / "reports" / "e16_all_summary.csv", index=False)

    colors = {
        "Sentinel-only": "#2563EB",
        "AlphaEarth-only": "#F28E2B",
        "Late fusion": "#059669",
        "E07 router": "#7C3AED",
    }
    fig, axes = plt.subplots(1, len(scenario_keys), figsize=(7 * len(scenario_keys), 6), sharey=True)
    if len(scenario_keys) == 1:
        axes = [axes]
    for ax, scenario_key in zip(axes, scenario_keys):
        scenario_df = summary[summary["scenario_key"] == scenario_key]
        for model, model_df in scenario_df.groupby("model"):
            model_df = model_df.sort_values("actual_fraction_top10")
            ax.plot(
                model_df["actual_fraction_top10"],
                model_df["macro_f1_mean"],
                marker="o",
                linewidth=2.5,
                label=model,
                color=colors.get(model),
            )
        ax.set_xscale("log")
        ax.set_ylim(0.45, 1.0)
        ax.set_title(scenario_key, fontweight="bold")
        ax.set_xlabel("Train fraction")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Macro-F1 on full test")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True)
    fig.suptitle("E16 label-efficiency curves across scenarios", fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0.10, 1, 1])
    _save_figure(fig, out_root / "figures" / "e16_all_scenarios_macro_f1_curves")

    gain_rows = []
    for (scenario_key, fraction), group in summary.groupby(["scenario_key", "actual_fraction_top10"]):
        base = group.loc[group["model"] == "Sentinel-only", "macro_f1_mean"]
        if base.empty:
            continue
        sentinel = float(base.iloc[0])
        for _, row in group.iterrows():
            if row["model"] == "Sentinel-only":
                continue
            gain_rows.append(
                {
                    "scenario_key": scenario_key,
                    "actual_fraction_top10": fraction,
                    "model": row["model"],
                    "macro_f1_gain_over_sentinel": float(row["macro_f1_mean"] - sentinel),
                    "relative_error_reduction": float((row["macro_f1_mean"] - sentinel) / max(1e-8, 1.0 - sentinel)),
                }
            )
    gains = pd.DataFrame(gain_rows)
    gains.to_csv(out_root / "reports" / "e16_all_gains_over_sentinel.csv", index=False)
    if not gains.empty:
        for value_col, title, filename in [
            ("macro_f1_gain_over_sentinel", "Macro-F1 gain over Sentinel-only", "e16_all_gain_heatmap"),
            ("relative_error_reduction", "Relative error reduction vs Sentinel-only", "e16_all_relative_error_reduction_heatmap"),
        ]:
            fig, axes = plt.subplots(1, len(scenario_keys), figsize=(6.8 * len(scenario_keys), 5.2), sharey=True)
            if len(scenario_keys) == 1:
                axes = [axes]
            vmax = max(abs(gains[value_col].min()), abs(gains[value_col].max()))
            for ax, scenario_key in zip(axes, scenario_keys):
                frame = gains[gains["scenario_key"] == scenario_key].copy()
                frame["fraction_label"] = frame["actual_fraction_top10"].map(lambda x: f"{100 * x:.2f}%")
                heat = frame.pivot_table(index="model", columns="fraction_label", values=value_col, aggfunc="mean")
                sns.heatmap(
                    heat,
                    annot=True,
                    fmt=".3f",
                    cmap="RdYlGn",
                    center=0,
                    vmin=-vmax,
                    vmax=vmax,
                    ax=ax,
                    cbar=ax is axes[-1],
                )
                ax.set_title(scenario_key, fontweight="bold")
                ax.set_xlabel("Train fraction")
                ax.set_ylabel("")
            fig.suptitle(f"E16 {title}", fontweight="bold", y=1.02)
            fig.tight_layout()
            _save_figure(fig, out_root / "figures" / filename)


def launch_all_scenarios_from_notebook(notebook_name: str, output_prefix: str = "03_E16") -> None:
    python = sys.executable
    env = os.environ.copy()
    env["E16_SCENARIO_KEY"] = ""
    for scenario_key in SCENARIO_KEYS_ORDERED:
        child_env = env.copy()
        child_env["E16_SCENARIO_KEY"] = scenario_key
        subprocess.run(
            [
                python,
                "-m",
                "jupyter",
                "nbconvert",
                "--to",
                "notebook",
                "--execute",
                notebook_name,
                "--output",
                f"{output_prefix}_{scenario_key}_executed.ipynb",
                "--ExecutePreprocessor.timeout=-1",
            ],
            env=child_env,
            check=True,
        )


__all__ = [
    "SCENARIO_KEYS_ORDERED",
    "E16Config",
    "aggregate_scenarios",
    "config_from_environment",
    "launch_all_scenarios_from_notebook",
    "run_scenario",
]
