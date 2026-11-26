from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


SCENARIO_KEYS = ("S1_Regional", "S2_Spatial", "S3_Temporal")
EXPECTED_CLASS_IDS = (110, 120, 150, 160, 170, 330, 435, 438, 510, 770)
AMBIGUOUS_CLASS_IDS = (790, 911)
E16_FRACTIONS = (0.001, 0.003, 0.01, 0.03, 0.10, 0.30, 1.0)
E16_SEEDS = (42, 43, 44, 45, 46)


@dataclass(frozen=True)
class CampaignStep:
    key: str
    notebook: str
    executed_notebook: str
    experiment_name: str
    description: str
    dependencies: tuple[str, ...] = ()
    environment: Mapping[str, str] = field(default_factory=dict)
    required_report_globs: tuple[str, ...] = ()
    canonical_predictions: bool = False


def _all(key: str, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    values = {f"{key}_SCENARIO_KEY": "all"}
    if extra:
        values.update(extra)
    return values


CANONICAL_STEPS = (
    CampaignStep(
        "E01",
        "notebooks/03_E01_latefusion_mean_only_clean_taxonomy.ipynb",
        "03_E01_clean_taxonomy_ALL_executed.ipynb",
        "E01_latefusion_mean_only_clean_taxonomy",
        "Mean-only expert baseline and validation-selected late fusion.",
        environment=_all("E01"),
        required_report_globs=("benchmark_summary_test.csv", "late_fusion_test_metrics.csv"),
    ),
    CampaignStep(
        "E02",
        "notebooks/03_E02_latefusion_meanstd_clean_taxonomy.ipynb",
        "03_E02_clean_taxonomy_ALL_executed.ipynb",
        "E02_latefusion_meanstd_clean_taxonomy",
        "Mean plus STD concatenation ablation.",
        environment=_all("E02"),
        required_report_globs=("benchmark_summary_test.csv", "late_fusion_test_metrics.csv"),
    ),
    CampaignStep(
        "E03",
        "notebooks/03_E03_std_gated_sentinel_clean_taxonomy.ipynb",
        "03_E03_clean_taxonomy_ALL_executed.ipynb",
        "E03_std_gated_sentinel_clean_taxonomy",
        "Sentinel contextual STD gating.",
        environment=_all("E03"),
        required_report_globs=("benchmark_summary_test.csv", "late_fusion_test_metrics.csv"),
    ),
    CampaignStep(
        "E04",
        "notebooks/03_E04_std_gated_alphaearth_clean_taxonomy.ipynb",
        "03_E04_clean_taxonomy_ALL_executed.ipynb",
        "E04_std_gated_alphaearth_clean_taxonomy",
        "AlphaEarth contextual STD gating.",
        environment=_all("E04"),
        required_report_globs=("benchmark_summary_test.csv", "late_fusion_test_metrics.csv"),
    ),
    CampaignStep(
        "E05",
        "notebooks/03_E05_contextual_meta_learner_benchmark_clean_taxonomy.ipynb",
        "03_E05_clean_taxonomy_ALL_executed.ipynb",
        "E05_contextual_meta_learner_benchmark_clean_taxonomy",
        "Contextual meta-learner benchmark and feature importance.",
        environment=_all(
            "E05",
            {
                "E05_CLEAN_STALE_OUTPUTS": "1",
                "E05_REQUIRE_REFERENCE_DEPS": "1",
                "E05_RUN_HGB": "1",
                "E05_RUN_CATBOOST": "1",
                "E05_RUN_TABM": "1",
                "E05_RUN_EXTRATREES": "1",
            },
        ),
        required_report_globs=(
            "benchmark_summary_test.csv",
            "meta_model_selection_scores.csv",
            "meta_model_test_metrics.csv",
            "class_index_mapping.csv",
        ),
        canonical_predictions=True,
    ),
    CampaignStep(
        "E06",
        "notebooks/04_E06_alphaearth_niche_diagnostics_clean_taxonomy.ipynb",
        "04_E06_clean_taxonomy_ALL_executed.ipynb",
        "E06_alphaearth_niche_diagnostics_clean_taxonomy",
        "Conditional AlphaEarth benefit diagnostics.",
        dependencies=("E05",),
        environment=_all("E06", {"E06_CLEAN_STALE_OUTPUTS": "1", "E06_SAVE_ROW_LEVEL": "0"}),
        required_report_globs=(
            "e06_bin_boundaries.csv",
            "e06_models_by_class.csv",
            "e06_models_by_context_group.csv",
            "e06_models_overall_test.csv",
        ),
    ),
    CampaignStep(
        "E07",
        "notebooks/04_E07_regularized_dynamic_ensembler_clean_taxonomy.ipynb",
        "04_E07_clean_taxonomy_ALL_executed.ipynb",
        "E07_regularized_dynamic_ensembler_clean_taxonomy",
        "Regularized dynamic router.",
        dependencies=("E05",),
        environment=_all(
            "E07",
            {
                "E07_EXPERIMENT_NAME": "E07_regularized_dynamic_ensembler_clean_taxonomy",
                "E07_E05_EXPERIMENT_NAME": "E05_contextual_meta_learner_benchmark_clean_taxonomy",
                "E07_CLEAN_STALE_OUTPUTS": "1",
            },
        ),
        required_report_globs=(
            "e07_candidate_test_metrics.csv",
            "e07_candidate_validation_scores.csv",
            "e07_routing_audit.csv",
            "e07_run_summary.json",
        ),
        canonical_predictions=True,
    ),
    CampaignStep(
        "E08",
        "notebooks/03_E08_sentinel_feature_ablation.ipynb",
        "03_E08_clean_taxonomy_ALL_executed.ipynb",
        "E08_sentinel_feature_ablation_clean_taxonomy",
        "Sentinel feature and vegetation-index ablation.",
        environment=_all(
            "E08",
            {
                "E08_EXPERIMENT_NAME": "E08_sentinel_feature_ablation_clean_taxonomy",
                "E08_DATA_ROOT": "data/02_processed_v3_clean_taxonomy",
            },
        ),
        required_report_globs=("feature_sets.csv", "training_history.csv", "variant_metrics.csv"),
    ),
    CampaignStep(
        "E09",
        "notebooks/03_E09_balanced_training_ablation.ipynb",
        "03_E09_clean_taxonomy_ALL_executed.ipynb",
        "E09_balanced_training_ablation_clean_taxonomy",
        "Sentinel class-imbalance strategy ablation.",
        environment=_all(
            "E09",
            {
                "E09_EXPERIMENT_NAME": "E09_balanced_training_ablation_clean_taxonomy",
                "E09_DATA_ROOT": "data/02_processed_v3_clean_taxonomy",
            },
        ),
        required_report_globs=("loss_sampling_variants.csv", "training_history.csv", "variant_metrics.csv"),
    ),
    CampaignStep(
        "E10",
        "notebooks/05_E10_conformal_reliability_analysis.ipynb",
        "05_E10_clean_taxonomy_ALL_executed.ipynb",
        "E10_conformal_reliability_analysis_clean_taxonomy",
        "Reliability and conformal analysis.",
        dependencies=("E05", "E07"),
        environment=_all(
            "E10",
            {
                "E10_EXPERIMENT_NAME": "E10_conformal_reliability_analysis_clean_taxonomy",
                "E10_E07_EXPERIMENT_NAME": "E07_regularized_dynamic_ensembler_clean_taxonomy",
                "E10_E05_EXPERIMENT_NAME": "E05_contextual_meta_learner_benchmark_clean_taxonomy",
            },
        ),
        required_report_globs=("*.csv",),
    ),
    CampaignStep(
        "E11",
        "notebooks/05_E11_alphaearth_counterfactual_audit.ipynb",
        "05_E11_clean_taxonomy_ALL_executed.ipynb",
        "E11_alphaearth_counterfactual_audit_clean_taxonomy",
        "Counterfactual AlphaEarth audit.",
        dependencies=("E05", "E07"),
        environment=_all(
            "E11",
            {
                "E11_EXPERIMENT_NAME": "E11_alphaearth_counterfactual_audit_clean_taxonomy",
                "E11_E07_EXPERIMENT_NAME": "E07_regularized_dynamic_ensembler_clean_taxonomy",
                "E11_E05_EXPERIMENT_NAME": "E05_contextual_meta_learner_benchmark_clean_taxonomy",
            },
        ),
        required_report_globs=("*.csv",),
    ),
    CampaignStep(
        "E12",
        "notebooks/05_E12_temporal_window_sensitivity.ipynb",
        "05_E12_clean_taxonomy_ALL_executed.ipynb",
        "E12_temporal_window_sensitivity_clean_taxonomy",
        "Temporal-window sensitivity.",
        environment=_all(
            "E12",
            {
                "E12_EXPERIMENT_NAME": "E12_temporal_window_sensitivity_clean_taxonomy",
                "E12_DATA_ROOT": "data/02_processed_v3_clean_taxonomy",
            },
        ),
        required_report_globs=("*.csv",),
    ),
    CampaignStep(
        "E13",
        "notebooks/03_E13_alphaearth_balancing_latefusion_ablation.ipynb",
        "03_E13_clean_taxonomy_ALL_executed.ipynb",
        "E13_alphaearth_balancing_latefusion_ablation_clean_taxonomy",
        "AlphaEarth imbalance and late-fusion ablation.",
        dependencies=("E05",),
        environment=_all(
            "E13",
            {
                "E13_EXPERIMENT_NAME": "E13_alphaearth_balancing_latefusion_ablation_clean_taxonomy",
                "E13_SENTINEL_EXPERIMENT_NAME": "E05_contextual_meta_learner_benchmark_clean_taxonomy",
                "E13_DATA_ROOT": "data/02_processed_v3_clean_taxonomy",
            },
        ),
        required_report_globs=(
            "e13_alpha_variant_metrics.csv",
            "e13_latefusion_summary.csv",
            "e13_latefusion_weight_curves.csv",
        ),
    ),
    CampaignStep(
        "E14",
        "notebooks/03_E14_intermediate_fusion_clean_taxonomy.ipynb",
        "03_E14_clean_taxonomy_ALL_executed.ipynb",
        "E14_intermediate_fusion_clean_taxonomy",
        "Intermediate neural fusion.",
        environment=_all(
            "E14",
            {
                "E14_EXPERIMENT_NAME": "E14_intermediate_fusion_clean_taxonomy",
                "E14_DATA_ROOT": "data/02_processed_v3_clean_taxonomy",
            },
        ),
        required_report_globs=(
            "e14_selected_by_validation.csv",
            "e14_training_history.csv",
            "e14_variant_metrics.csv",
        ),
    ),
    CampaignStep(
        "E16",
        "notebooks/03_E16_label_efficiency_clean_taxonomy.ipynb",
        "03_E16_clean_taxonomy_ALL_executed.ipynb",
        "E16_label_efficiency_clean_taxonomy",
        "End-to-end label-efficiency experiment.",
        environment=_all(
            "E16",
            {
                "E16_EXPERIMENT_NAME": "E16_label_efficiency_clean_taxonomy",
                "E16_DATA_ROOT": "data/02_processed_v3_clean_taxonomy",
                "E16_TRAIN_FRACTIONS": ",".join(str(x) for x in E16_FRACTIONS),
                "E16_SEEDS": ",".join(str(x) for x in E16_SEEDS),
                "E16_MIN_PER_CLASS": "25",
                "E16_SKIP_EXISTING": "1",
                "E16_CLEAN_STALE_OUTPUTS": "0",
            },
        ),
        required_report_globs=(
            "e16_gain_over_sentinel_summary.csv",
            "e16_label_efficiency_metrics.csv",
            "e16_label_efficiency_summary.csv",
            "e16_subset_summary.csv",
        ),
    ),
)


def expected_experiment_names() -> list[str]:
    return [step.experiment_name for step in CANONICAL_STEPS]


def step_by_key(key: str) -> CampaignStep:
    for step in CANONICAL_STEPS:
        if step.key == key:
            return step
    raise KeyError(key)
