from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from sentinel_ablation_utils import (
    SCENARIO_KEYS_ORDERED,
    SentinelAblationConfig,
    aggregate_experiment,
    discover_sentinel_columns,
    fit_variant,
    plot_training_curves,
    plot_variant_summary,
)


def config_from_environment(workspace_root: Path) -> SentinelAblationConfig:
    return SentinelAblationConfig(
        workspace_root=workspace_root,
        data_root=Path(os.environ.get("E09_DATA_ROOT", workspace_root / "data" / "02_processed_v3_clean_taxonomy")),
        experiment_name=os.environ.get("E09_EXPERIMENT_NAME", "E09_balanced_training_ablation_clean_taxonomy"),
        scenario_key=os.environ.get("E09_SCENARIO_KEY", "S3_Temporal"),
        top_k=int(os.environ.get("E09_TOP_K", "10")),
        max_epochs=int(os.environ.get("E09_MAX_EPOCHS", "160")),
        patience=int(os.environ.get("E09_PATIENCE", "25")),
        batch_size=int(os.environ.get("E09_BATCH_SIZE", "8192")),
        eval_batch_size=int(os.environ.get("E09_EVAL_BATCH_SIZE", "32768")),
        random_seed=int(os.environ.get("E09_SEED", "42")),
    )


def run_scenario(cfg: SentinelAblationConfig) -> pd.DataFrame:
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
    feature_cols = discover_sentinel_columns(train_path, include_ndvi=True)

    variants = [
        {
            "variant": "focal_smoothed_weighted_full",
            "loss_strategy": "focal_smoothed_weighted",
            "balanced_training": False,
            "max_balanced_per_class": None,
            "interpretation": "Current Sentinel baseline: focal loss with smoothed class weights on the natural train distribution.",
        },
        {
            "variant": "cross_entropy_unweighted_full",
            "loss_strategy": "cross_entropy_unweighted",
            "balanced_training": False,
            "max_balanced_per_class": None,
            "interpretation": "No class reweighting; tests whether the natural prior dominates minority crops.",
        },
        {
            "variant": "cross_entropy_weighted_full",
            "loss_strategy": "cross_entropy_weighted",
            "balanced_training": False,
            "max_balanced_per_class": None,
            "interpretation": "Class-weighted cross entropy on the full train distribution.",
        },
        {
            "variant": "focal_unweighted_full",
            "loss_strategy": "focal_unweighted",
            "balanced_training": False,
            "max_balanced_per_class": None,
            "interpretation": "Focal loss without class weights; isolates hard-example emphasis from explicit balancing.",
        },
        {
            "variant": "focal_smoothed_weighted_balanced_subset",
            "loss_strategy": "focal_smoothed_weighted",
            "balanced_training": True,
            "max_balanced_per_class": int(os.environ.get("E09_MAX_BALANCED_PER_CLASS", "250000")),
            "interpretation": "Under-sampled class-balanced train subset, evaluated on the original unbalanced validation and test sets.",
        },
    ]
    pd.DataFrame(variants).to_csv(report_dir / "loss_sampling_variants.csv", index=False)

    results = []
    histories = []
    for item in variants:
        result = fit_variant(
            cfg,
            variant_name=item["variant"],
            feature_cols=feature_cols,
            loss_strategy=item["loss_strategy"],
            balanced_training=item["balanced_training"],
            max_balanced_per_class=item["max_balanced_per_class"],
        )
        metrics = result["metrics"]
        metrics["interpretation"] = item["interpretation"]
        results.append(metrics)
        histories.append(result["history"])

    metrics = pd.DataFrame(results).sort_values("macro_f1_test", ascending=False)
    history = pd.concat(histories, ignore_index=True)
    metrics.to_csv(report_dir / "variant_metrics.csv", index=False)
    history.to_csv(report_dir / "training_history.csv", index=False)
    plot_variant_summary(metrics, fig_dir, f"E09 Sentinel loss/balancing ablation - {cfg.scenario_key}")
    plot_training_curves(history, fig_dir, f"E09 Sentinel loss/balancing ablation - {cfg.scenario_key}")
    print(metrics[["variant", "macro_f1_test", "best_val_macro_f1", "train_rows_fit"]])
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
        aggregate_experiment(workspace_root / "output" / "experiments" / cfg.experiment_name, SCENARIO_KEYS_ORDERED)
    else:
        run_scenario(cfg)


if __name__ == "__main__":
    run_from_environment()
