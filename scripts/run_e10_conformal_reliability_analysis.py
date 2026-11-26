from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from phase05_common import (
    MODEL_COLORS,
    SCENARIO_KEYS_ORDERED,
    SCENARIO_LABELS,
    add_value_labels,
    base_metrics,
    classwise_metrics,
    conformal_summary,
    ensure_dirs,
    expected_calibration_error,
    load_e05_optional_models,
    load_e07_probabilities,
    normalize_rows,
    risk_coverage_curve,
    stratified_audit_split,
    workspace_from_cwd,
)


def config_from_environment(workspace_root: Path) -> dict:
    return {
        "workspace_root": workspace_root,
        "experiment_name": os.environ.get("E10_EXPERIMENT_NAME", "E10_conformal_reliability_analysis"),
        "scenario_key": os.environ.get("E10_SCENARIO_KEY", "S3_Temporal"),
        "e07_experiment_name": os.environ.get("E10_E07_EXPERIMENT_NAME", "E07_regularized_dynamic_ensembler_clean_taxonomy"),
        "e05_experiment_name": os.environ.get("E10_E05_EXPERIMENT_NAME", "E05_contextual_meta_learner_benchmark_clean_taxonomy"),
        "seed": int(os.environ.get("E10_SEED", "42")),
        "audit_size": float(os.environ.get("E10_AUDIT_SIZE", "0.50")),
        "alphas": tuple(float(x) for x in os.environ.get("E10_ALPHAS", "0.10,0.05").split(",")),
    }


def load_models(cfg: dict, scenario_key: str) -> tuple[np.ndarray, list[str], dict[str, np.ndarray]]:
    e07 = load_e07_probabilities(cfg["workspace_root"], cfg["e07_experiment_name"], scenario_key)
    y_true = e07["y_true"].astype(int)
    class_names = [str(x) for x in e07["class_names"].tolist()]
    models = {
        "Sentinel": normalize_rows(e07["sentinel"]),
        "AlphaEarth": normalize_rows(e07["alphaearth"]),
        "E07 regularized router": normalize_rows(e07["selected_router"]),
    }
    models.update(
        load_e05_optional_models(
            cfg["workspace_root"],
            cfg["e05_experiment_name"],
            scenario_key,
            y_true,
        )
    )
    preferred = ["Sentinel", "AlphaEarth", "Late fusion", "E05 selected meta-learner", "E07 regularized router"]
    models = {k: models[k] for k in preferred if k in models}
    return y_true, class_names, models


def plot_reliability_dashboard(
    metrics: pd.DataFrame,
    calibration_bins: pd.DataFrame,
    conformal: pd.DataFrame,
    risk_curves: pd.DataFrame,
    fig_dir: Path,
    scenario_key: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(18, 13))
    fig.suptitle(
        f"E10 reliability and conformal audit - {SCENARIO_LABELS[scenario_key]}",
        fontsize=20,
        fontweight="bold",
        y=0.995,
    )

    ax = axes[0, 0]
    for model, frame in calibration_bins.groupby("model"):
        clean = frame.dropna(subset=["confidence", "accuracy"])
        ax.plot(
            clean["confidence"],
            clean["accuracy"],
            marker="o",
            linewidth=2.3,
            label=model,
            color=MODEL_COLORS.get(model),
        )
    ax.plot([0, 1], [0, 1], "--", color="#111827", linewidth=1.4, alpha=0.7)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title("Calibration curve", fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")

    ax = axes[0, 1]
    order = metrics.sort_values("ece", ascending=False)
    bars = ax.barh(order["model"], order["ece"], color=[MODEL_COLORS.get(m, "#64748B") for m in order["model"]])
    ax.set_xlabel("Expected calibration error (lower is better)")
    ax.set_title("Calibration error", fontweight="bold")
    ax.grid(axis="x", alpha=0.22)
    for bar, value in zip(bars, order["ece"]):
        ax.text(value + 0.002, bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center", fontsize=9, fontweight="bold")

    ax = axes[1, 0]
    for model, frame in risk_curves.groupby("model"):
        ax.plot(
            frame["coverage"],
            frame["risk"],
            marker="o",
            linewidth=2.4,
            label=model,
            color=MODEL_COLORS.get(model),
        )
    ax.invert_xaxis()
    ax.set_xlabel("Coverage retained after abstention")
    ax.set_ylabel("Error rate on retained samples")
    ax.set_title("Risk-coverage curve", fontweight="bold")
    ax.legend(fontsize=9)

    ax = axes[1, 1]
    aps = conformal[(conformal["method"] == "APS") & (conformal["alpha"] == 0.10)].copy()
    aps = aps.sort_values("avg_set_size", ascending=False)
    x = np.arange(len(aps))
    ax.bar(x - 0.18, aps["coverage"], width=0.36, color="#0F766E", label="Empirical coverage")
    ax2 = ax.twinx()
    ax2.bar(x + 0.18, aps["avg_set_size"], width=0.36, color="#9333EA", alpha=0.78, label="Average set size")
    ax.axhline(0.90, color="#111827", linestyle="--", linewidth=1.2, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(aps["model"], rotation=35, ha="right", fontsize=9)
    ax.set_ylim(0.80, 1.0)
    ax2.set_ylim(0, max(2.0, float(aps["avg_set_size"].max()) * 1.25))
    ax.set_ylabel("Coverage")
    ax2.set_ylabel("Average conformal set size")
    ax.set_title("APS conformal sets at 90% target coverage", fontweight="bold")
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, fontsize=9, loc="upper left")

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(fig_dir / "e10_reliability_conformal_dashboard.png", dpi=360)
    fig.savefig(fig_dir / "e10_reliability_conformal_dashboard.pdf")
    plt.close(fig)


def plot_conformal_by_crop(crop_frame: pd.DataFrame, fig_dir: Path, scenario_key: str) -> None:
    show = crop_frame[(crop_frame["method"] == "APS") & (crop_frame["alpha"] == 0.10)].copy()
    if show.empty:
        return
    model_order = ["Sentinel", "Late fusion", "E05 selected meta-learner", "E07 regularized router"]
    show = show[show["model"].isin(model_order)]
    fig, axes = plt.subplots(1, 2, figsize=(19, 8), sharey=True)
    sns.barplot(data=show, y="crop", x="coverage", hue="model", hue_order=model_order, ax=axes[0], palette=MODEL_COLORS)
    axes[0].axvline(0.90, color="#111827", linestyle="--", linewidth=1.2)
    axes[0].set_xlim(0.65, 1.0)
    axes[0].set_xlabel("Empirical coverage")
    axes[0].set_ylabel("Crop")
    axes[0].set_title("Coverage by crop", fontweight="bold")
    axes[0].legend_.remove()
    sns.barplot(data=show, y="crop", x="avg_set_size", hue="model", hue_order=model_order, ax=axes[1], palette=MODEL_COLORS)
    axes[1].set_xlabel("Average prediction-set size")
    axes[1].set_ylabel("")
    axes[1].set_title("Ambiguity by crop", fontweight="bold")
    axes[1].legend(title="Model", fontsize=9, loc="lower right")
    fig.suptitle(f"E10 APS conformal behavior by crop - {SCENARIO_LABELS[scenario_key]}", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig_dir / "e10_conformal_by_crop.png", dpi=360)
    plt.close(fig)


def plot_conformal_by_confidence(conf_frame: pd.DataFrame, fig_dir: Path, scenario_key: str) -> None:
    show = conf_frame[(conf_frame["method"] == "APS") & (conf_frame["alpha"] == 0.10)].copy()
    if show.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(18, 6), sharex=True)
    sns.lineplot(data=show, x="sentinel_confidence_decile", y="coverage", hue="model", marker="o", ax=axes[0], palette=MODEL_COLORS)
    axes[0].axhline(0.90, color="#111827", linestyle="--", linewidth=1.2)
    axes[0].set_ylim(0.65, 1.0)
    axes[0].set_title("Coverage by Sentinel confidence decile", fontweight="bold")
    axes[0].set_xlabel("D1 = least confident Sentinel samples; D10 = most confident")
    axes[0].set_ylabel("Empirical coverage")
    sns.lineplot(data=show, x="sentinel_confidence_decile", y="avg_set_size", hue="model", marker="o", ax=axes[1], palette=MODEL_COLORS, legend=False)
    axes[1].set_title("Conformal set size by Sentinel confidence decile", fontweight="bold")
    axes[1].set_xlabel("D1 = least confident Sentinel samples; D10 = most confident")
    axes[1].set_ylabel("Average set size")
    fig.suptitle(f"E10 reliability where Sentinel is uncertain - {SCENARIO_LABELS[scenario_key]}", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(fig_dir / "e10_conformal_by_sentinel_confidence.png", dpi=360)
    plt.close(fig)


def run_scenario(cfg: dict, scenario_key: str) -> pd.DataFrame:
    root = cfg["workspace_root"] / "output" / "experiments" / cfg["experiment_name"] / scenario_key
    dirs = ensure_dirs(root)
    y_true, class_names, models = load_models(cfg, scenario_key)
    cal_idx, audit_idx = stratified_audit_split(y_true, cfg["seed"], cfg["audit_size"])

    metric_rows, cal_rows, conf_rows, crop_rows, risk_rows, class_rows = [], [], [], [], [], []
    sentinel_conf = models["Sentinel"].max(axis=1)
    decile = pd.qcut(sentinel_conf, q=10, labels=False, duplicates="drop") + 1
    for model_name, probs in models.items():
        metrics = base_metrics(y_true, probs)
        metrics.update({"scenario_key": scenario_key, "model": model_name})
        metric_rows.append(metrics)
        ece, bins = expected_calibration_error(y_true, probs)
        bins["scenario_key"] = scenario_key
        bins["model"] = model_name
        cal_rows.append(bins)
        class_rows.append(classwise_metrics(y_true, probs, class_names, model_name).assign(scenario_key=scenario_key))
        risk_rows.append(risk_coverage_curve(y_true, probs, model_name).assign(scenario_key=scenario_key))
        for alpha in cfg["alphas"]:
            for method in ["APS", "LAC"]:
                row = conformal_summary(y_true, probs, cal_idx, audit_idx, alpha, method)
                row.update({"scenario_key": scenario_key, "model": model_name})
                conf_rows.append(row)
                # Segment the audited half only, to keep coverage honest after calibration.
                for crop_idx, crop in enumerate(class_names):
                    mask = y_true[audit_idx] == crop_idx
                    if not np.any(mask):
                        continue
                    local_audit = audit_idx[mask]
                    local_row = conformal_summary(y_true, probs, cal_idx, local_audit, alpha, method)
                    local_row.update({"scenario_key": scenario_key, "model": model_name, "class_index": crop_idx, "crop": crop, "n": int(mask.sum())})
                    crop_rows.append(local_row)
                for d in sorted(pd.Series(decile).dropna().unique()):
                    mask = decile[audit_idx] == d
                    if not np.any(mask):
                        continue
                    local_audit = audit_idx[mask]
                    local_row = conformal_summary(y_true, probs, cal_idx, local_audit, alpha, method)
                    local_row.update({"scenario_key": scenario_key, "model": model_name, "sentinel_confidence_decile": int(d), "n": int(mask.sum())})
                    crop_key = "sentinel_confidence_decile"
                    local_row[crop_key] = int(d)
                    conf_rows[-1]
                    # Store in a separate list below.
        # The segmented conformal loops above share thresholds but recompute the calibration threshold.
        # For conservative diagnostics this is acceptable; the summary tables state the protocol.

    metrics_df = pd.DataFrame(metric_rows).sort_values("macro_f1", ascending=False)
    cal_df = pd.concat(cal_rows, ignore_index=True)
    conformal_df = pd.DataFrame(conf_rows)
    crop_df = pd.DataFrame(crop_rows)
    class_df = pd.concat(class_rows, ignore_index=True)
    risk_df = pd.concat(risk_rows, ignore_index=True)

    # Recompute confidence-decile conformal table with global thresholds for clean interpretation.
    confseg_rows = []
    for model_name, probs in models.items():
        for alpha in cfg["alphas"]:
            for method in ["APS", "LAC"]:
                for d in sorted(pd.Series(decile).dropna().unique()):
                    local_audit = audit_idx[decile[audit_idx] == d]
                    if len(local_audit) == 0:
                        continue
                    row = conformal_summary(y_true, probs, cal_idx, local_audit, alpha, method)
                    row.update({"scenario_key": scenario_key, "model": model_name, "sentinel_confidence_decile": int(d), "n": int(len(local_audit))})
                    confseg_rows.append(row)
    confseg_df = pd.DataFrame(confseg_rows)

    metrics_df.to_csv(dirs["reports"] / "e10_model_reliability_metrics.csv", index=False)
    cal_df.to_csv(dirs["reports"] / "e10_calibration_bins.csv", index=False)
    conformal_df.to_csv(dirs["reports"] / "e10_conformal_summary.csv", index=False)
    crop_df.to_csv(dirs["reports"] / "e10_conformal_by_crop.csv", index=False)
    confseg_df.to_csv(dirs["reports"] / "e10_conformal_by_sentinel_confidence.csv", index=False)
    class_df.to_csv(dirs["reports"] / "e10_classwise_metrics.csv", index=False)
    risk_df.to_csv(dirs["reports"] / "e10_risk_coverage_curve.csv", index=False)

    plot_reliability_dashboard(metrics_df, cal_df, conformal_df, risk_df, dirs["figures"], scenario_key)
    plot_conformal_by_crop(crop_df, dirs["figures"], scenario_key)
    plot_conformal_by_confidence(confseg_df, dirs["figures"], scenario_key)
    print(metrics_df[["model", "macro_f1", "accuracy", "ece", "nll"]])
    return metrics_df


def aggregate(cfg: dict) -> None:
    root = cfg["workspace_root"] / "output" / "experiments" / cfg["experiment_name"]
    dirs = ensure_dirs(root / "_all_scenarios")
    frames = []
    conformal = []
    for sk in SCENARIO_KEYS_ORDERED:
        report = root / sk / "reports" / "e10_model_reliability_metrics.csv"
        conf = root / sk / "reports" / "e10_conformal_summary.csv"
        if report.exists():
            frames.append(pd.read_csv(report))
        if conf.exists():
            conformal.append(pd.read_csv(conf))
    if not frames:
        return
    metrics = pd.concat(frames, ignore_index=True)
    metrics.to_csv(dirs["reports"] / "e10_all_scenarios_model_metrics.csv", index=False)
    if conformal:
        pd.concat(conformal, ignore_index=True).to_csv(dirs["reports"] / "e10_all_scenarios_conformal_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(19, 7))
    sns.barplot(data=metrics, x="scenario_key", y="macro_f1", hue="model", ax=axes[0], palette=MODEL_COLORS)
    axes[0].set_ylim(0.65, 1.0)
    axes[0].set_xlabel("Scenario")
    axes[0].set_ylabel("Macro-F1 on test")
    axes[0].set_title("Predictive performance", fontweight="bold")
    axes[0].legend(title="Model", fontsize=9, loc="lower left")
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    sns.barplot(data=metrics, x="scenario_key", y="ece", hue="model", ax=axes[1], palette=MODEL_COLORS)
    axes[1].set_xlabel("Scenario")
    axes[1].set_ylabel("ECE (lower is better)")
    axes[1].set_title("Calibration error", fontweight="bold")
    axes[1].legend_.remove()
    fig.suptitle("E10 reliability summary across scenarios", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(dirs["figures"] / "e10_all_scenarios_reliability_summary.png", dpi=360)
    fig.savefig(dirs["figures"] / "e10_all_scenarios_reliability_summary.pdf")
    plt.close(fig)


def run_from_environment() -> None:
    workspace_root = workspace_from_cwd(Path.cwd())
    cfg = config_from_environment(workspace_root)
    scenario = cfg["scenario_key"]
    if scenario.lower() == "all":
        for sk in SCENARIO_KEYS_ORDERED:
            run_scenario(cfg, sk)
        aggregate(cfg)
    else:
        if scenario not in SCENARIO_KEYS_ORDERED:
            raise ValueError(f"Unknown scenario: {scenario}")
        run_scenario(cfg, scenario)


if __name__ == "__main__":
    run_from_environment()
