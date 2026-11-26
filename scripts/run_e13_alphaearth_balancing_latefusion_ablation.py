from __future__ import annotations

import os
import re
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from alphaearth_ablation_utils import (
    AlphaEarthAblationConfig,
    SCENARIO_KEYS_ORDERED,
    discover_alphaearth_columns,
    fit_alpha_variant,
)


matplotlib.use("Agg")
sns.set_theme(style="whitegrid", context="talk")


MODEL_COLORS = {
    "Sentinel fixed": "#2563EB",
    "AlphaEarth isolated": "#F28E2B",
    "Late fusion": "#2CA25F",
}


def config_from_environment(workspace_root: Path) -> AlphaEarthAblationConfig:
    return AlphaEarthAblationConfig(
        workspace_root=workspace_root,
        data_root=Path(os.environ.get("E13_DATA_ROOT", workspace_root / "data" / "02_processed_v3_clean_taxonomy")),
        experiment_name=os.environ.get("E13_EXPERIMENT_NAME", "E13_alphaearth_balancing_latefusion_ablation_clean_taxonomy"),
        scenario_key=os.environ.get("E13_SCENARIO_KEY", "S3_Temporal"),
        top_k=int(os.environ.get("E13_TOP_K", "10")),
        include_std=os.environ.get("E13_INCLUDE_STD", "1") != "0",
        max_epochs=int(os.environ.get("E13_MAX_EPOCHS", "160")),
        patience=int(os.environ.get("E13_PATIENCE", "25")),
        batch_size=int(os.environ.get("E13_BATCH_SIZE", "16384")),
        eval_batch_size=int(os.environ.get("E13_EVAL_BATCH_SIZE", "65536")),
        learning_rate=float(os.environ.get("E13_LR", "0.0025")),
        weight_decay=float(os.environ.get("E13_WEIGHT_DECAY", "0.0001")),
        hidden_dim=int(os.environ.get("E13_HIDDEN_DIM", "384")),
        n_blocks=int(os.environ.get("E13_N_BLOCKS", "5")),
        dropout=float(os.environ.get("E13_DROPOUT", "0.18")),
        random_seed=int(os.environ.get("E13_SEED", "42")),
        save_predictions=os.environ.get("E13_SAVE_PREDICTIONS", "1") != "0",
    )


def probability_columns(frame: pd.DataFrame) -> list[str]:
    cols = [c for c in frame.columns if c.startswith("prob")]
    usable = []
    for col in cols:
        match = re.search(r"(\d+)$", col)
        if match:
            usable.append((int(match.group(1)), col))
    if not usable:
        raise ValueError(f"No probability columns found. Available columns: {list(frame.columns)[:20]}")
    return [col for _, col in sorted(usable)]


def read_probability_csv(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    frame = pd.read_csv(path)
    probs = frame[probability_columns(frame)].to_numpy(dtype=np.float32)
    y = None
    for col in ["true_label", "y_true", "label", "target"]:
        if col in frame.columns:
            y = frame[col].to_numpy(dtype=np.int64)
            break
    return probs, y


def normalize_probs(probs: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float64)
    probs = np.clip(probs, 1e-12, 1.0)
    return probs / probs.sum(axis=1, keepdims=True)


def load_fixed_sentinel_probs(cfg: AlphaEarthAblationConfig, split: str) -> tuple[np.ndarray, np.ndarray]:
    sentinel_exp = os.environ.get("E13_SENTINEL_EXPERIMENT_NAME", "E05_contextual_meta_learner_benchmark_clean_taxonomy")
    path = (
        cfg.workspace_root
        / "output"
        / "experiments"
        / sentinel_exp
        / cfg.scenario_key
        / "predictions"
        / f"preds_sentinel_{split}.csv"
    )
    if not path.exists():
        raise FileNotFoundError(
            f"Missing fixed Sentinel probabilities: {path}. Copy/run the clean-taxonomy E05 outputs first."
        )
    probs, y = read_probability_csv(path)
    if y is None:
        raise ValueError(f"Sentinel prediction file lacks true labels: {path}")
    return normalize_probs(probs), y


def sweep_late_fusion(
    y_val: np.ndarray,
    y_test: np.ndarray,
    p_sent_val: np.ndarray,
    p_sent_test: np.ndarray,
    p_alpha_val: np.ndarray,
    p_alpha_test: np.ndarray,
    variant: str,
    weights: np.ndarray,
) -> tuple[pd.DataFrame, dict, np.ndarray]:
    rows = []
    best = None
    for w in weights:
        p_val = normalize_probs(w * p_sent_val + (1.0 - w) * p_alpha_val)
        p_test = normalize_probs(w * p_sent_test + (1.0 - w) * p_alpha_test)
        val_f1 = f1_score(y_val, p_val.argmax(axis=1), average="macro", zero_division=0)
        test_f1 = f1_score(y_test, p_test.argmax(axis=1), average="macro", zero_division=0)
        rows.append({
            "variant": variant,
            "w_sentinel": float(w),
            "w_alpha": float(1.0 - w),
            "macro_f1_val": float(val_f1),
            "macro_f1_test": float(test_f1),
        })
        if best is None or val_f1 > best["macro_f1_val"]:
            best = {
                "variant": variant,
                "w_sentinel": float(w),
                "w_alpha": float(1.0 - w),
                "macro_f1_val": float(val_f1),
                "macro_f1_test": float(test_f1),
            }
    assert best is not None
    best_probs_test = normalize_probs(best["w_sentinel"] * p_sent_test + best["w_alpha"] * p_alpha_test)
    return pd.DataFrame(rows), best, best_probs_test


def plot_scenario_outputs(
    scenario_key: str,
    fig_dir: Path,
    alpha_metrics: pd.DataFrame,
    fusion_summary: pd.DataFrame,
    weight_curves: pd.DataFrame,
    y_test: np.ndarray,
    p_sent_test: np.ndarray,
    fusion_probs_by_variant: dict[str, np.ndarray],
    class_names: list[str],
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)

    sentinel_f1 = f1_score(y_test, p_sent_test.argmax(axis=1), average="macro", zero_division=0)
    rows = [{"model": "Sentinel fixed", "variant": "sentinel_fixed", "macro_f1_test": sentinel_f1, "family": "Sentinel fixed"}]
    for _, row in alpha_metrics.iterrows():
        rows.append({"model": "AlphaEarth isolated", "variant": row["variant"], "macro_f1_test": row["macro_f1_test"], "family": "AlphaEarth isolated"})
    for _, row in fusion_summary.iterrows():
        rows.append({"model": "Late fusion", "variant": row["variant"], "macro_f1_test": row["macro_f1_test"], "family": "Late fusion"})
    long = pd.DataFrame(rows)
    order = long.sort_values("macro_f1_test", ascending=True)
    fig, ax = plt.subplots(figsize=(13, max(6, 0.44 * len(order))))
    colors = [MODEL_COLORS.get(fam, "#777777") for fam in order["family"]]
    bars = ax.barh(order["family"] + " | " + order["variant"], order["macro_f1_test"], color=colors)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Macro-F1 on test")
    ax.set_title(f"E13 AlphaEarth balancing and late fusion - {scenario_key}", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    for bar, value in zip(bars, order["macro_f1_test"]):
        ax.text(min(value + 0.004, 0.99), bar.get_y() + bar.get_height() / 2, f"{value:.4f}", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "e13_alpha_latefusion_macro_f1.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.lineplot(data=weight_curves, x="w_sentinel", y="macro_f1_val", hue="variant", ax=ax, linewidth=2.0)
    sns.lineplot(data=weight_curves, x="w_sentinel", y="macro_f1_test", hue="variant", ax=ax, linestyle="--", legend=False, alpha=0.65)
    ax.set_xlabel("Sentinel weight")
    ax.set_ylabel("Macro-F1")
    ax.set_title(f"Late-fusion sweep (solid=validation, dashed=test) - {scenario_key}", fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(title="AlphaEarth variant", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "e13_latefusion_weight_curves.png", dpi=300)
    plt.close(fig)

    selected = fusion_summary.sort_values("macro_f1_val", ascending=False).iloc[0]
    selected_probs = fusion_probs_by_variant[selected["variant"]]
    sent_pred = p_sent_test.argmax(axis=1)
    sel_pred = selected_probs.argmax(axis=1)
    labels = np.arange(len(class_names))
    sent_f1 = f1_score(y_test, sent_pred, labels=labels, average=None, zero_division=0)
    sel_f1 = f1_score(y_test, sel_pred, labels=labels, average=None, zero_division=0)
    delta = pd.DataFrame({
        "crop": class_names,
        "delta_f1_pp": (sel_f1 - sent_f1) * 100.0,
        "n": [int(np.sum(y_test == idx)) for idx in labels],
    }).sort_values("delta_f1_pp")
    fig, ax = plt.subplots(figsize=(10, 6))
    palette = ["#B91C1C" if v < 0 else "#15803D" for v in delta["delta_f1_pp"]]
    bars = ax.barh(delta["crop"], delta["delta_f1_pp"], color=palette)
    ax.axvline(0, color="#111827", linewidth=1)
    ax.set_xlabel("Class F1 gain over fixed Sentinel (percentage points)")
    ax.set_title(f"Selected-by-validation fusion: {selected['variant']} - {scenario_key}", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    for bar, value in zip(bars, delta["delta_f1_pp"]):
        x = value + (0.15 if value >= 0 else -0.15)
        ha = "left" if value >= 0 else "right"
        ax.text(x, bar.get_y() + bar.get_height() / 2, f"{value:+.1f}", va="center", ha=ha, fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "e13_per_class_f1_delta_selected_fusion_vs_sentinel.png", dpi=300)
    plt.close(fig)

    cm_sent = confusion_matrix(y_test, sent_pred, labels=labels, normalize="true")
    cm_sel = confusion_matrix(y_test, sel_pred, labels=labels, normalize="true")
    diff = (cm_sel - cm_sent) * 100.0
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(
        diff,
        annot=True,
        fmt="+.2f",
        cmap="RdYlGn",
        center=0,
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Fusion - Sentinel (pp)"},
        ax=ax,
        linewidths=0.4,
    )
    ax.set_title(f"Confusion difference, selected fusion vs Sentinel - {scenario_key}", fontweight="bold")
    ax.set_xlabel("Predicted crop")
    ax.set_ylabel("True crop")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(fig_dir / "e13_confusion_delta_selected_fusion_vs_sentinel.png", dpi=300)
    plt.close(fig)


def run_scenario(cfg: AlphaEarthAblationConfig) -> pd.DataFrame:
    output_root = cfg.workspace_root / "output" / "experiments" / cfg.experiment_name / cfg.scenario_key
    report_dir = output_root / "reports"
    fig_dir = output_root / "figures"
    report_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    train_path = cfg.data_root / {
        "S1_Regional": "Escenario_1_Regional",
        "S2_Spatial": "Escenario_2_Spatial",
        "S3_Temporal": "Escenario_3_Temporal",
    }[cfg.scenario_key] / "train_fused_clean.csv.gz"
    feature_cols = discover_alphaearth_columns(train_path, include_std=cfg.include_std)
    pd.DataFrame({"feature": feature_cols}).to_csv(report_dir / "alphaearth_feature_columns.csv", index=False)

    variants = [
        {
            "variant": "alpha_ce_unweighted_full",
            "loss_strategy": "cross_entropy_unweighted",
            "balanced_training": False,
            "max_balanced_per_class": None,
            "interpretation": "AlphaEarth with plain cross entropy on the natural train distribution.",
        },
        {
            "variant": "alpha_ce_weighted_full",
            "loss_strategy": "cross_entropy_weighted",
            "balanced_training": False,
            "max_balanced_per_class": None,
            "interpretation": "AlphaEarth with class-weighted cross entropy on the full train set.",
        },
        {
            "variant": "alpha_focal_unweighted_full",
            "loss_strategy": "focal_unweighted",
            "balanced_training": False,
            "max_balanced_per_class": None,
            "interpretation": "AlphaEarth with focal loss only, isolating hard-example emphasis.",
        },
        {
            "variant": "alpha_focal_smoothed_weighted_full",
            "loss_strategy": "focal_smoothed_weighted",
            "balanced_training": False,
            "max_balanced_per_class": None,
            "interpretation": "Current AlphaEarth baseline: focal loss with smoothed class weights.",
        },
        {
            "variant": "alpha_focal_smoothed_weighted_balanced_subset",
            "loss_strategy": "focal_smoothed_weighted",
            "balanced_training": True,
            "max_balanced_per_class": int(os.environ.get("E13_MAX_BALANCED_PER_CLASS", "250000")),
            "interpretation": "Class-balanced under-sampled AlphaEarth train subset, evaluated on natural validation/test.",
        },
    ]
    pd.DataFrame(variants).to_csv(report_dir / "alphaearth_loss_sampling_variants.csv", index=False)

    p_sent_val, y_sent_val = load_fixed_sentinel_probs(cfg, "val")
    p_sent_test, y_sent_test = load_fixed_sentinel_probs(cfg, "test")
    sentinel_metrics = {
        "scenario_key": cfg.scenario_key,
        "model": "Sentinel_fixed",
        "macro_f1_test": float(f1_score(y_sent_test, p_sent_test.argmax(axis=1), average="macro", zero_division=0)),
        "accuracy_test": float(accuracy_score(y_sent_test, p_sent_test.argmax(axis=1))),
    }
    pd.DataFrame([sentinel_metrics]).to_csv(report_dir / "fixed_sentinel_metrics.csv", index=False)

    alpha_rows = []
    histories = []
    curve_rows = []
    fusion_rows = []
    fusion_probs_by_variant = {}
    class_names = None
    weights = np.linspace(0, 1, int(os.environ.get("E13_N_WEIGHTS", "101")))

    for item in variants:
        result = fit_alpha_variant(
            cfg,
            variant_name=item["variant"],
            feature_cols=feature_cols,
            loss_strategy=item["loss_strategy"],
            balanced_training=item["balanced_training"],
            max_balanced_per_class=item["max_balanced_per_class"],
        )
        class_names = result["class_names"]
        if not np.array_equal(y_sent_val, result["y_val"]):
            raise ValueError(f"Validation labels do not align with fixed Sentinel probabilities for {item['variant']}")
        if not np.array_equal(y_sent_test, result["y_test"]):
            raise ValueError(f"Test labels do not align with fixed Sentinel probabilities for {item['variant']}")

        alpha_metric = dict(result["metrics"])
        alpha_metric["interpretation"] = item["interpretation"]
        alpha_rows.append(alpha_metric)
        histories.append(result["history"])

        curves, best, best_probs_test = sweep_late_fusion(
            y_sent_val,
            y_sent_test,
            p_sent_val,
            p_sent_test,
            result["val_probs"],
            result["test_probs"],
            item["variant"],
            weights,
        )
        curve_rows.append(curves)
        best.update({
            "scenario_key": cfg.scenario_key,
            "alpha_macro_f1_test": alpha_metric["macro_f1_test"],
            "sentinel_macro_f1_test": sentinel_metrics["macro_f1_test"],
            "delta_latefusion_vs_sentinel": best["macro_f1_test"] - sentinel_metrics["macro_f1_test"],
            "loss_strategy": item["loss_strategy"],
            "balanced_training": item["balanced_training"],
            "train_rows_fit": alpha_metric["train_rows_fit"],
        })
        fusion_rows.append(best)
        fusion_probs_by_variant[item["variant"]] = best_probs_test

    assert class_names is not None
    alpha_metrics = pd.DataFrame(alpha_rows)
    history = pd.concat(histories, ignore_index=True)
    weight_curves = pd.concat(curve_rows, ignore_index=True)
    fusion_summary = pd.DataFrame(fusion_rows)
    baseline_variant = os.environ.get("E13_BASELINE_ALPHA_VARIANT", "alpha_focal_smoothed_weighted_full")
    baseline_rows = fusion_summary[fusion_summary["variant"] == baseline_variant]
    if not baseline_rows.empty:
        baseline_f1 = float(baseline_rows.iloc[0]["macro_f1_test"])
        fusion_summary["delta_latefusion_vs_baseline_alpha_variant"] = fusion_summary["macro_f1_test"] - baseline_f1
    fusion_summary["selected_alpha_variant_by_val"] = fusion_summary["macro_f1_val"] == fusion_summary["macro_f1_val"].max()

    pd.DataFrame({"class_index": range(len(class_names)), "crop_name": class_names}).to_csv(report_dir / "e13_class_names.csv", index=False)
    alpha_metrics.to_csv(report_dir / "e13_alpha_variant_metrics.csv", index=False)
    history.to_csv(report_dir / "e13_alpha_training_history.csv", index=False)
    weight_curves.to_csv(report_dir / "e13_latefusion_weight_curves.csv", index=False)
    fusion_summary.sort_values("macro_f1_val", ascending=False).to_csv(report_dir / "e13_latefusion_summary.csv", index=False)

    plot_scenario_outputs(
        cfg.scenario_key,
        fig_dir,
        alpha_metrics,
        fusion_summary,
        weight_curves,
        y_sent_test,
        p_sent_test,
        fusion_probs_by_variant,
        class_names,
    )
    print("\nE13 summary:")
    print(fusion_summary.sort_values("macro_f1_val", ascending=False)[[
        "variant",
        "w_sentinel",
        "macro_f1_val",
        "macro_f1_test",
        "alpha_macro_f1_test",
        "delta_latefusion_vs_sentinel",
    ]])
    return fusion_summary


def aggregate_scenarios(workspace_root: Path, experiment_name: str) -> None:
    output_root = workspace_root / "output" / "experiments" / experiment_name
    rows = []
    curves = []
    for scenario_key in SCENARIO_KEYS_ORDERED:
        report_dir = output_root / scenario_key / "reports"
        summary_path = report_dir / "e13_latefusion_summary.csv"
        curve_path = report_dir / "e13_latefusion_weight_curves.csv"
        if summary_path.exists():
            rows.append(pd.read_csv(summary_path))
        if curve_path.exists():
            c = pd.read_csv(curve_path)
            c["scenario_key"] = scenario_key
            curves.append(c)

    agg_dir = output_root / "_all_scenarios"
    (agg_dir / "reports").mkdir(parents=True, exist_ok=True)
    (agg_dir / "figures").mkdir(parents=True, exist_ok=True)
    if not rows:
        print("No E13 scenario summaries found for aggregation.")
        return

    summary = pd.concat(rows, ignore_index=True)
    summary.to_csv(agg_dir / "reports" / "e13_all_scenarios_latefusion_summary.csv", index=False)
    selected = summary[summary["selected_alpha_variant_by_val"]].copy()
    selected.to_csv(agg_dir / "reports" / "e13_all_scenarios_selected_by_val.csv", index=False)

    fig, ax = plt.subplots(figsize=(13, 6))
    plot_df = summary.copy()
    sns.barplot(data=plot_df, x="scenario_key", y="macro_f1_test", hue="variant", ax=ax)
    ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("Scenario")
    ax.set_ylabel("Late-fusion Macro-F1 on test")
    ax.set_title("E13 AlphaEarth training variants: late-fusion test performance", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="AlphaEarth variant", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7, padding=2)
    fig.tight_layout()
    fig.savefig(agg_dir / "figures" / "e13_all_scenarios_latefusion_macro_f1.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.barplot(data=selected, x="scenario_key", y="w_sentinel", hue="variant", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Scenario")
    ax.set_ylabel("Selected Sentinel weight")
    ax.set_title("E13 validation-selected late-fusion weights", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Selected AlphaEarth variant", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(agg_dir / "figures" / "e13_all_scenarios_selected_weights.png", dpi=300)
    plt.close(fig)

    if curves:
        all_curves = pd.concat(curves, ignore_index=True)
        all_curves.to_csv(agg_dir / "reports" / "e13_all_scenarios_weight_curves.csv", index=False)
        fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
        for ax, scenario_key in zip(axes, SCENARIO_KEYS_ORDERED):
            subset = all_curves[all_curves["scenario_key"] == scenario_key]
            sns.lineplot(data=subset, x="w_sentinel", y="macro_f1_val", hue="variant", ax=ax, legend=False)
            ax.set_title(scenario_key)
            ax.set_xlabel("Sentinel weight")
            ax.grid(alpha=0.25)
        axes[0].set_ylabel("Validation Macro-F1")
        fig.suptitle("E13 validation weight curves across scenarios", fontweight="bold")
        fig.tight_layout()
        fig.savefig(agg_dir / "figures" / "e13_all_scenarios_weight_curves_val.png", dpi=300)
        plt.close(fig)


def run_from_environment() -> None:
    workspace_root = Path.cwd()
    if workspace_root.name == "notebooks":
        workspace_root = workspace_root.parent
    cfg = config_from_environment(workspace_root)
    if cfg.scenario_key.lower() == "all":
        for scenario_key in SCENARIO_KEYS_ORDERED:
            child = config_from_environment(workspace_root)
            child.scenario_key = scenario_key
            run_scenario(child)
        aggregate_scenarios(workspace_root, cfg.experiment_name)
    else:
        run_scenario(cfg)


if __name__ == "__main__":
    run_from_environment()
