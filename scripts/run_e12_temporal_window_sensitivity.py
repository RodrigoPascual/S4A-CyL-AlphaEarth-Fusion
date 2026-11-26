from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sentinel_ablation_utils import (
    SCENARIO_KEYS_ORDERED,
    SentinelAblationConfig,
    aggregate_experiment,
    discover_sentinel_columns,
    fit_variant,
    plot_training_curves,
)


def config_from_environment(workspace_root: Path) -> SentinelAblationConfig:
    return SentinelAblationConfig(
        workspace_root=workspace_root,
        data_root=Path(os.environ.get("E12_DATA_ROOT", workspace_root / "data" / "02_processed_v3_clean_taxonomy")),
        experiment_name=os.environ.get("E12_EXPERIMENT_NAME", "E12_temporal_window_sensitivity"),
        scenario_key=os.environ.get("E12_SCENARIO_KEY", "S3_Temporal"),
        top_k=int(os.environ.get("E12_TOP_K", "10")),
        max_epochs=int(os.environ.get("E12_MAX_EPOCHS", "140")),
        patience=int(os.environ.get("E12_PATIENCE", "22")),
        batch_size=int(os.environ.get("E12_BATCH_SIZE", "8192")),
        eval_batch_size=int(os.environ.get("E12_EVAL_BATCH_SIZE", "32768")),
        random_seed=int(os.environ.get("E12_SEED", "42")),
    )


def scenario_dir(scenario_key: str) -> str:
    return {
        "S1_Regional": "Escenario_1_Regional",
        "S2_Spatial": "Escenario_2_Spatial",
        "S3_Temporal": "Escenario_3_Temporal",
    }[scenario_key]


def parse_month(col: str) -> int | None:
    parts = col.split("_")
    if len(parts) < 3 or not parts[1].isdigit():
        return None
    return int(parts[1])


def select_months(cols: list[str], months: list[int]) -> list[str]:
    wanted = set(months)
    return [c for c in cols if parse_month(c) in wanted]


def build_window_feature_sets(all_cols: list[str]) -> dict[str, list[str]]:
    months = sorted({m for c in all_cols if (m := parse_month(c)) is not None})
    if len(months) < 3:
        raise ValueError(f"Cannot build temporal windows from months={months}")
    n = len(months)
    early = months[: max(1, n // 3)]
    mid = months[max(1, n // 3) : max(2, 2 * n // 3)]
    late = months[max(2, 2 * n // 3) :]
    sets = {
        "full_year_reference": all_cols,
        "early_window": select_months(all_cols, early),
        "mid_window": select_months(all_cols, mid),
        "late_window": select_months(all_cols, late),
        "early_plus_mid": select_months(all_cols, early + mid),
        "mid_plus_late": select_months(all_cols, mid + late),
        "early_plus_late": select_months(all_cols, early + late),
    }
    requested = os.environ.get("E12_VARIANTS", "").strip()
    if requested:
        keep = [x.strip() for x in requested.split(",") if x.strip()]
        sets = {k: v for k, v in sets.items() if k in keep}
    return sets


def feature_set_metadata(feature_sets: dict[str, list[str]]) -> pd.DataFrame:
    rows = []
    for variant, cols in feature_sets.items():
        months = sorted({parse_month(c) for c in cols if parse_month(c) is not None})
        bands = sorted({c.split("_")[0] for c in cols})
        rows.append(
            {
                "variant": variant,
                "feature_count": len(cols),
                "month_count": len(months),
                "months": ",".join(f"{m:02d}" for m in months),
                "bands": "|".join(bands),
            }
        )
    return pd.DataFrame(rows)


def plot_window_summary(metrics: pd.DataFrame, metadata: pd.DataFrame, fig_dir: Path, scenario_key: str) -> None:
    merged = metrics.merge(metadata, on="variant", how="left")
    order = merged.sort_values("macro_f1_test", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(18, max(6, 0.65 * len(order))))
    colors = sns.color_palette("mako", len(order))
    bars = axes[0].barh(order["variant"], order["macro_f1_test"], color=colors)
    axes[0].set_xlim(0.5, 1.0)
    axes[0].set_xlabel("Macro-F1 on test")
    axes[0].set_title("Predictive value of temporal windows", fontweight="bold")
    axes[0].grid(axis="x", alpha=0.25)
    for bar, value in zip(bars, order["macro_f1_test"]):
        axes[0].text(value + 0.004, bar.get_y() + bar.get_height() / 2, f"{value:.4f}", va="center", fontsize=10, fontweight="bold")

    # Month coverage matrix.
    all_months = sorted({int(m) for months in metadata["months"] for m in months.split(",") if m})
    matrix = []
    for _, row in order.iloc[::-1].iterrows():
        row_months = {int(m) for m in str(row["months"]).split(",") if m}
        matrix.append([1 if m in row_months else 0 for m in all_months])
    sns.heatmap(
        matrix,
        cmap=sns.color_palette(["#F3F4F6", "#2563EB"], as_cmap=True),
        cbar=False,
        linewidths=0.5,
        xticklabels=[f"M{m:02d}" for m in all_months],
        yticklabels=order.iloc[::-1]["variant"],
        ax=axes[1],
    )
    axes[1].set_title("Months used by each variant", fontweight="bold")
    axes[1].set_xlabel("Temporal position in annual Sentinel vector")
    axes[1].set_ylabel("")
    fig.suptitle(f"E12 temporal window sensitivity - {scenario_key}", fontweight="bold", fontsize=18)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_dir / "e12_temporal_window_summary.png", dpi=360)
    fig.savefig(fig_dir / "e12_temporal_window_summary.pdf")
    plt.close(fig)


def aggregate_e12(output_root: Path, scenario_keys: list[str]) -> None:
    aggregate_experiment(output_root, scenario_keys)
    agg_dir = output_root / "_all_scenarios"
    report = agg_dir / "reports" / "all_scenarios_variant_metrics.csv"
    if not report.exists():
        return
    metrics = pd.read_csv(report)
    fig, ax = plt.subplots(figsize=(15, 7))
    sns.lineplot(
        data=metrics,
        x="variant",
        y="macro_f1_test",
        hue="scenario_key",
        marker="o",
        linewidth=2.5,
        ax=ax,
    )
    ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("Temporal window variant")
    ax.set_ylabel("Macro-F1 on test")
    ax.set_title("E12 Sentinel temporal-window sensitivity across scenarios", fontweight="bold")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Scenario")
    fig.tight_layout()
    fig.savefig(agg_dir / "figures" / "e12_all_scenarios_temporal_window_lines.png", dpi=360)
    fig.savefig(agg_dir / "figures" / "e12_all_scenarios_temporal_window_lines.pdf")
    plt.close(fig)


def aggregate(cfg: SentinelAblationConfig) -> None:
    aggregate_e12(cfg.workspace_root / "output" / "experiments" / cfg.experiment_name, SCENARIO_KEYS_ORDERED)


def run_scenario(cfg: SentinelAblationConfig, scenario_key: str | None = None) -> pd.DataFrame:
    if scenario_key is not None:
        cfg.scenario_key = scenario_key

    output_root = cfg.workspace_root / "output" / "experiments" / cfg.experiment_name / cfg.scenario_key
    report_dir = output_root / "reports"
    fig_dir = output_root / "figures"
    report_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    train_path = cfg.data_root / scenario_dir(cfg.scenario_key) / "train_fused_clean.csv.gz"
    all_cols = discover_sentinel_columns(train_path, include_ndvi=True)
    feature_sets = build_window_feature_sets(all_cols)
    metadata = feature_set_metadata(feature_sets)
    metadata.to_csv(report_dir / "temporal_window_feature_sets.csv", index=False)

    results = []
    histories = []
    for variant, cols in feature_sets.items():
        print(f"\nE12 window variant: {variant} | features={len(cols)}")
        result = fit_variant(
            cfg,
            variant_name=variant,
            feature_cols=cols,
            loss_strategy="focal_smoothed_weighted",
            balanced_training=False,
        )
        results.append(result["metrics"])
        histories.append(result["history"])

    metrics = pd.DataFrame(results).sort_values("macro_f1_test", ascending=False)
    history = pd.concat(histories, ignore_index=True)
    metrics.to_csv(report_dir / "variant_metrics.csv", index=False)
    history.to_csv(report_dir / "training_history.csv", index=False)
    plot_window_summary(metrics, metadata, fig_dir, cfg.scenario_key)
    plot_training_curves(history, fig_dir, f"E12 temporal-window sensitivity - {cfg.scenario_key}")
    print(metrics[["variant", "macro_f1_test", "best_val_macro_f1", "feature_count"]])
    return metrics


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
        aggregate_e12(workspace_root / "output" / "experiments" / cfg.experiment_name, SCENARIO_KEYS_ORDERED)
    else:
        run_scenario(cfg)


if __name__ == "__main__":
    run_from_environment()
