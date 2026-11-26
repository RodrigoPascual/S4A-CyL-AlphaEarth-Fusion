"""Publication-quality E05/E06 figures generated from saved experiment outputs."""

from __future__ import annotations

import re
import runpy
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from sklearn.metrics import confusion_matrix


SCENARIOS = ["S1_Regional", "S2_Spatial", "S3_Temporal"]
SCENARIO_LABELS = {
    "S1_Regional": "S1 Regional",
    "S2_Spatial": "S2 Spatial",
    "S3_Temporal": "S3 Temporal",
}
CROP_NAMES = {index: f"Class {index}" for index in range(10)}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HARMONIZED_CROP_ENCODING = runpy.run_path(
    str(PROJECT_ROOT / "data" / "encodings_en (1).py")
)["CROP_ENCODING"]
HARMONIZED_ID_TO_NAME = {
    int(crop_id): crop_name for crop_name, crop_id in HARMONIZED_CROP_ENCODING.items()
}

TOKENS = {
    "surface": "#FCFCFD",
    "panel": "#FFFFFF",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "axis": "#D7DBE7",
    "blue": "#5477C4",
    "orange": "#F0986E",
    "olive": "#71B436",
    "gold": "#B8A037",
    "purple": "#7655C5",
    "neutral": "#7A828F",
    "neutral_light": "#E2E5EA",
}

MODEL_COLORS = {
    "AlphaEarth expert": TOKENS["orange"],
    "Sentinel expert": TOKENS["blue"],
    "Global late fusion": TOKENS["olive"],
    "Logit probs": "#A9B1BF",
    "Logit + context": "#7A828F",
    "HGB raw probs": "#CFC4F5",
    "HGB engineered probs": "#A995E6",
    "HGB + context": TOKENS["purple"],
    "ExtraTrees probs": "#FFE15B",
    "ExtraTrees + context": "#DCA921",
    "CatBoost probs": "#F5BACC",
    "CatBoost + context": "#D66C8A",
    "TabM probs": "#8ED8E8",
    "TabM + context": "#248DA8",
}

MODEL_ORDER = [
    "AlphaEarth expert",
    "Sentinel expert",
    "Global late fusion",
    "Logit probs",
    "Logit + context",
    "HGB raw probs",
    "HGB engineered probs",
    "HGB + context",
    "ExtraTrees probs",
    "ExtraTrees + context",
    "CatBoost probs",
    "CatBoost + context",
    "TabM probs",
    "TabM + context",
]

FEATURE_SPACE_NOTES = [
    ("Sentinel expert", "312 temporal statistics: 156 means + 156 standard deviations; STD-gated temporal CNN."),
    ("AlphaEarth expert", "128 embedding statistics: 64 means + 64 standard deviations; tabular residual network."),
    ("Global late fusion", "20 class probabilities (10 Sentinel + 10 AlphaEarth); one validation-tuned global weight."),
    ("Raw-probability meta-learners", "20 inputs: the two ten-class probability vectors."),
    ("Engineered-probability meta-learners", "39 inputs: 20 probabilities + 10 classwise differences + 9 confidence/margin/entropy/agreement features."),
    ("Contextual meta-learners", "46 inputs: the 39 engineered probability features + 7 parcel/STD/reconstruction variables."),
]

EXACT_META_FEATURE_DICTIONARY = [
    (
        "Classwise vectors (30 variables)",
        "sent_prob_[0..9], alpha_prob_[0..9], prob_diff_[0..9]. Class indices are resolved "
        "separately for each scenario through class_index_mapping.csv; S2 Spatial orders "
        "Rapeseed and Peas differently from S1/S3.",
    ),
    (
        "Decision diagnostics (9 variables)",
        "sent_conf, alpha_conf, sent_margin, alpha_margin, sent_entropy, alpha_entropy, "
        "conf_gap_alpha_minus_sent, entropy_gap_alpha_minus_sent, experts_agree.",
    ),
    (
        "Parcel and uncertainty context (7 variables)",
        "log1p_parcel_pixels, sent_std_mean_all, sent_std_max_all, alph_std_mean_all, "
        "alph_std_max_all, dominant_pixel_share, is_reconstructed.",
    ),
]

FEATURE_LABELS = {
    "sent_conf": "Sentinel confidence",
    "alpha_conf": "AlphaEarth confidence",
    "sent_margin": "Sentinel top-2 margin",
    "alpha_margin": "AlphaEarth top-2 margin",
    "sent_entropy": "Sentinel normalized entropy",
    "alpha_entropy": "AlphaEarth normalized entropy",
    "conf_gap_alpha_minus_sent": "Confidence gap: AlphaEarth - Sentinel",
    "entropy_gap_alpha_minus_sent": "Entropy gap: AlphaEarth - Sentinel",
    "experts_agree": "Experts agree",
    "log1p_parcel_pixels": "log(1 + parcel pixels)",
    "sent_std_mean_all": "Sentinel mean STD",
    "sent_std_max_all": "Sentinel maximum STD",
    "alph_std_mean_all": "AlphaEarth mean STD",
    "alph_std_max_all": "AlphaEarth maximum STD",
    "dominant_pixel_share": "Dominant-fragment pixel share",
    "is_reconstructed": "Parcel reconstructed",
}


def _theme() -> None:
    sns.set_theme(
        style="whitegrid",
        rc={
            "figure.facecolor": TOKENS["surface"],
            "axes.facecolor": TOKENS["panel"],
            "axes.edgecolor": TOKENS["axis"],
            "axes.labelcolor": TOKENS["ink"],
            "text.color": TOKENS["ink"],
            "xtick.color": TOKENS["muted"],
            "ytick.color": TOKENS["ink"],
            "grid.color": TOKENS["grid"],
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
            "font.monospace": ["Consolas", "DejaVu Sans Mono"],
        },
    )


def _save(fig: plt.Figure, path: Path, dpi: int = 360) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def _header(fig: plt.Figure, title: str, subtitle: str, *, y: float = 0.985) -> None:
    fig.text(0.04, y, title, ha="left", va="top", fontsize=18, fontweight="bold")
    fig.text(
        0.04,
        y - 0.036,
        textwrap.fill(subtitle, 165),
        ha="left",
        va="top",
        fontsize=10.5,
        color=TOKENS["muted"],
    )


def _scenario_crop_names(reports: Path) -> dict[int, str]:
    class_map = pd.read_csv(reports / "class_index_mapping.csv")
    return {
        int(row.class_index): HARMONIZED_ID_TO_NAME.get(
            int(row.class_original), f"Crop {int(row.class_original)}"
        )
        for row in class_map.itertuples(index=False)
    }


def _matching_e05_root(e06_root: Path) -> Path:
    """Return the E05 experiment whose class mapping matches an E06 output root."""
    if "clean_taxonomy" in e06_root.name:
        return e06_root.parent / "E05_contextual_meta_learner_benchmark_clean_taxonomy"
    return e06_root.parent / "E05_contextual_meta_learner_benchmark"


def _feature_label(feature: str, crop_names: dict[int, str] | None = None) -> str:
    crop_names = crop_names or CROP_NAMES
    for prefix, source in [
        ("sent_prob_", "Sentinel P"),
        ("alpha_prob_", "AlphaEarth P"),
        ("prob_diff_", "Probability difference"),
    ]:
        if feature.startswith(prefix):
            class_index = int(feature.replace(prefix, ""))
            return f"{source}({crop_names[class_index]})"
    return FEATURE_LABELS.get(feature, feature.replace("_", " ").title())


def _ordered_probability_columns(df: pd.DataFrame, prefix: str) -> list[str]:
    return sorted(
        [column for column in df.columns if column.startswith(prefix)],
        key=lambda column: int(column.rsplit("_", 1)[-1]),
    )


def refresh_e05_aggregate_visuals(output_root: str | Path) -> None:
    """Regenerate all requested aggregate E05 figures from definitive CSVs."""
    _theme()
    output_root = Path(output_root)
    reports = output_root / "_all_scenarios" / "reports"
    figures = output_root / "_all_scenarios" / "figures"
    all_test = pd.read_csv(reports / "e05_all_scenarios_all_models_test.csv")
    pairs = pd.read_csv(reports / "e05_feature_space_comparison_all_scenarios.csv")
    importance = pd.read_csv(reports / "e05_hgb_importance_all_scenarios.csv")
    grouped = pd.read_csv(reports / "e05_hgb_grouped_importance_all_scenarios.csv")

    fig, axes = plt.subplots(1, 3, figsize=(26, 17), sharex=True)
    for axis, scenario in zip(axes, SCENARIOS):
        scenario_rows = all_test[all_test["scenario_key"].eq(scenario)]
        available = set(scenario_rows["display_model"])
        frame = (
            scenario_rows.drop_duplicates("display_model", keep="last")
            .set_index("display_model")
            .reindex([model for model in MODEL_ORDER if model in available])
            .dropna(subset=["macro_f1_test"])
            .reset_index()
            .iloc[::-1]
        )
        bars = axis.barh(
            frame["display_model"],
            frame["macro_f1_test"],
            color=[MODEL_COLORS.get(model, TOKENS["neutral"]) for model in frame["display_model"]],
            edgecolor="white",
            linewidth=0.8,
            height=0.72,
        )
        axis.set_xlim(0.5, 1)
        axis.xaxis.set_major_locator(mticker.MultipleLocator(0.1))
        axis.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
        axis.set_xlabel("Test Macro-F1", fontweight="bold")
        axis.set_title(SCENARIO_LABELS[scenario], fontsize=15, fontweight="bold", pad=12)
        axis.grid(axis="x", alpha=0.7)
        axis.grid(axis="y", visible=False)
        for bar, score, selected in zip(
            bars, frame["macro_f1_test"], frame["selected_by_val"].astype(bool)
        ):
            y = bar.get_y() + bar.get_height() / 2
            label_x = max(score - 0.012, 0.055)
            axis.text(
                label_x,
                y,
                f"{score:.4f}",
                va="center",
                ha="right",
                fontsize=9,
                fontfamily="monospace",
                color="white" if score >= 0.16 else TOKENS["ink"],
                fontweight="bold" if selected else "normal",
            )
            if selected:
                axis.scatter(
                    0.515,
                    y,
                    marker="D",
                    s=42,
                    color=TOKENS["gold"],
                    edgecolor="white",
                    linewidth=0.8,
                    zorder=4,
                )

    _header(
        fig,
        "E05 optimized meta-learners across all scenarios",
        "All bars are definitive test Macro-F1 values on a common 0-1 scale. "
        "The gold diamond marks the candidate selected exclusively on validation.",
    )
    fig.subplots_adjust(left=0.13, right=0.98, top=0.88, bottom=0.36, wspace=0.32)
    legend_y = 0.315
    fig.text(0.04, legend_y + 0.035, "Model input spaces", fontsize=12, fontweight="bold")
    for index, (name, description) in enumerate(FEATURE_SPACE_NOTES):
        col = 0 if index < 3 else 1
        row = index if index < 3 else index - 3
        x = 0.04 + col * 0.49
        y = legend_y - row * 0.045
        fig.text(x, y, name, fontsize=9.5, fontweight="bold", va="top")
        fig.text(
            x + 0.12,
            y,
            textwrap.fill(description, 78),
            fontsize=9.2,
            color=TOKENS["muted"],
            va="top",
        )
    fig.text(
        0.04,
        0.048,
        "Interpretation: Sentinel remains the strongest isolated expert. Learned nonlinear "
        "combiners improve increasingly from S1 to S3, while AlphaEarth contributes as a "
        "conditional complementary expert.",
        fontsize=10.2,
    )
    fig.text(0.04, 0.165, "Exact contextual feature dictionary", fontsize=11, fontweight="bold")
    for index, (name, description) in enumerate(EXACT_META_FEATURE_DICTIONARY):
        y = 0.14 - index * 0.032
        fig.text(0.04, y, name, fontsize=8.8, fontweight="bold", va="top")
        fig.text(
            0.205,
            y,
            textwrap.fill(description, 165),
            fontsize=8.5,
            color=TOKENS["muted"],
            va="top",
        )
    _save(fig, figures / "e05_all_scenarios_all_models_test_macro_f1.png")

    fig, axes = plt.subplots(1, 3, figsize=(22, 7.2), sharex=False)
    family_order = ["Logistic", "HGB", "ExtraTrees", "CatBoost", "TabM"]
    for axis, scenario in zip(axes, SCENARIOS):
        frame = pairs[pairs["scenario_key"].eq(scenario)]
        pivot = (
            frame.pivot(index="family", columns="feature_space", values="macro_f1_test")
            .reindex(family_order)
        )
        y = np.arange(len(pivot))
        probs = pivot["Probabilities only"].to_numpy()
        context = pivot["Probabilities + context"].to_numpy()
        delta_bp = (context - probs) * 10000
        axis.barh(
            y,
            delta_bp,
            color=[TOKENS["blue"] if value >= 0 else TOKENS["orange"] for value in delta_bp],
            edgecolor="white",
            height=0.64,
        )
        for yi, p0, p1 in zip(y, probs, context):
            value = (p1 - p0) * 10000
            pad = 0.35 if value >= 0 else -0.35
            axis.text(
                value + pad,
                yi,
                f"{value:+.2f}",
                ha="left" if value >= 0 else "right",
                va="center",
                fontsize=8.5,
                fontfamily="monospace",
            )
            axis.text(
                0.98,
                yi - 0.27,
                f"{p0:.4f} -> {p1:.4f}",
                transform=axis.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=7.5,
                color=TOKENS["muted"],
                fontfamily="monospace",
            )
        axis.set_yticks(y, pivot.index)
        axis.invert_yaxis()
        limit = max(float(np.nanmax(np.abs(delta_bp))) * 1.30, 1.0)
        axis.set_xlim(-limit, limit)
        axis.axvline(0, color=TOKENS["ink"], linewidth=1)
        axis.set_xlabel("Context effect on test Macro-F1 (x10^-4)", fontweight="bold")
        axis.set_title(SCENARIO_LABELS[scenario], fontsize=14, fontweight="bold")
        axis.grid(axis="x", alpha=0.7)
        axis.grid(axis="y", visible=False)
    _header(
        fig,
        "Does explicit context improve the meta-learners?",
        "Signed test change after adding seven parcel, uncertainty and reconstruction variables. "
        "Values inside each row show probabilities-only -> contextual Macro-F1.",
    )
    fig.text(
        0.5,
        0.035,
        "A value of +1 on this axis equals +0.0001 Macro-F1. The deliberately magnified scale "
        "shows that explicit context changes performance only marginally.",
        ha="center",
        fontsize=9.5,
        color=TOKENS["muted"],
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.78, bottom=0.14, wspace=0.28)
    _save(fig, figures / "e05_all_scenarios_with_vs_without_context.png")

    max_importance = float(importance["importance_mean_macro_f1_drop"].max())
    fig, axes = plt.subplots(1, 3, figsize=(29, 22), sharex=True)
    for axis, scenario in zip(axes, SCENARIOS):
        frame = importance[importance["scenario_key"].eq(scenario)].copy()
        crop_names = _scenario_crop_names(output_root / scenario / "reports")
        frame["label"] = frame["feature"].map(
            lambda feature: _feature_label(feature, crop_names)
        )
        frame = frame.sort_values("importance_mean_macro_f1_drop", ascending=True)
        colors = [
            TOKENS["blue"] if feature.startswith("sent_prob_")
            else TOKENS["orange"] if feature.startswith("alpha_prob_")
            else TOKENS["purple"] if feature.startswith("prob_diff_")
            else TOKENS["neutral"]
            for feature in frame["feature"]
        ]
        bars = axis.barh(
            frame["label"],
            frame["importance_mean_macro_f1_drop"],
            color=colors,
            edgecolor="white",
            linewidth=0.6,
        )
        axis.set_xlim(0, max_importance * 1.24)
        axis.set_title(SCENARIO_LABELS[scenario], fontsize=14, fontweight="bold")
        axis.set_xlabel("Macro-F1 decrease after permutation", fontweight="bold")
        axis.grid(axis="x", alpha=0.65)
        axis.grid(axis="y", visible=False)
        axis.tick_params(axis="y", labelsize=7.7)
        for bar, value in zip(bars, frame["importance_mean_macro_f1_drop"]):
            axis.text(
                value + max_importance * 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.4f}",
                va="center",
                fontsize=7.2,
                fontfamily="monospace",
            )
    axes[0].legend(
        handles=[
            Patch(facecolor=TOKENS["blue"], label="Sentinel class probability"),
            Patch(facecolor=TOKENS["orange"], label="AlphaEarth class probability"),
            Patch(facecolor=TOKENS["purple"], label="Classwise probability difference"),
            Patch(facecolor=TOKENS["neutral"], label="Confidence or parcel context"),
        ],
        loc="lower left",
        bbox_to_anchor=(0, 1.015),
        frameon=False,
        ncol=2,
    )
    _header(
        fig,
        "HGB contextual permutation importance: all 46 variables",
        "Mean decrease in validation Macro-F1 across three permutation repeats on 75,000 audit rows. "
        "All 46 HGB contextual inputs are shown on a common scale.",
    )
    fig.subplots_adjust(left=0.13, right=0.99, top=0.89, bottom=0.05, wspace=0.42)
    _save(fig, figures / "e05_hgb_all_features_importance_heatmap.png")

    group_order = [
        "Sentinel class probabilities",
        "AlphaEarth class probabilities",
        "Confidence, margin and entropy",
        "Classwise expert differences",
        "Parcel and uncertainty context",
    ]
    grouped = grouped.copy()
    grouped["feature_group"] = pd.Categorical(
        grouped["feature_group"], categories=group_order, ordered=True
    )
    grouped = grouped.sort_values(["feature_group", "scenario_key"])
    fig, (ax_main, ax_zoom) = plt.subplots(
        1, 2, figsize=(20, 8), gridspec_kw={"width_ratios": [1.15, 1]}
    )
    palette = {
        "S1_Regional": TOKENS["blue"],
        "S2_Spatial": TOKENS["orange"],
        "S3_Temporal": TOKENS["purple"],
    }
    major = grouped[grouped["feature_group"].isin(group_order[:2])]
    minor = grouped[grouped["feature_group"].isin(group_order[2:])]
    sns.barplot(
        data=major,
        y="feature_group",
        x="importance_mean_macro_f1_drop",
        hue="scenario_key",
        hue_order=SCENARIOS,
        palette=palette,
        ax=ax_main,
        edgecolor="white",
    )
    sns.barplot(
        data=minor,
        y="feature_group",
        x="importance_mean_macro_f1_drop",
        hue="scenario_key",
        hue_order=SCENARIOS,
        palette=palette,
        ax=ax_zoom,
        edgecolor="white",
    )
    ax_main.set_title("Probability blocks: full scale", fontweight="bold")
    ax_zoom.set_title("Context and diagnostics: magnified scale", fontweight="bold")
    for axis in [ax_main, ax_zoom]:
        axis.set_ylabel("")
        axis.set_xlabel("Macro-F1 decrease after grouped permutation", fontweight="bold")
        axis.grid(axis="x", alpha=0.65)
        axis.grid(axis="y", visible=False)
        for container in axis.containers:
            axis.bar_label(container, fmt="%.4f", padding=3, fontsize=8, fontfamily="monospace")
    ax_main.legend(
        title="Scenario",
        labels=[SCENARIO_LABELS[key] for key in SCENARIOS],
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        frameon=False,
        ncol=3,
    )
    if ax_zoom.get_legend() is not None:
        ax_zoom.get_legend().remove()
    _header(
        fig,
        "HGB grouped permutation importance",
        "The separate magnified panel prevents the small contextual blocks from being visually flattened "
        "by the much larger Sentinel and AlphaEarth probability blocks.",
    )
    fig.subplots_adjust(left=0.19, right=0.98, top=0.80, bottom=0.14, wspace=0.38)
    _save(fig, figures / "e05_hgb_grouped_importance_all_scenarios.png")


def _calibration_bins(run_reports: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    ece = pd.read_csv(run_reports / "calibration_ece_test.csv")
    rows = [pd.read_csv(path) for path in run_reports.glob("calibration_bins_*.csv")]
    if not rows:
        raise FileNotFoundError(f"No calibration bin files found in {run_reports}")
    return ece, pd.concat(rows, ignore_index=True)


def _confusion_figure(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    scenario_label: str,
    output_path: Path,
    crop_names: dict[int, str],
) -> None:
    labels = np.arange(len(crop_names))
    names = [crop_names[index] for index in labels]
    cm_abs = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    fig, axes = plt.subplots(1, 2, figsize=(23, 9))
    sns.heatmap(
        cm_abs, annot=True, fmt=",d", cmap="Blues", xticklabels=names,
        yticklabels=names, cbar=False, linewidths=0.6, linecolor="white",
        ax=axes[0], annot_kws={"fontsize": 8},
    )
    sns.heatmap(
        cm_norm, annot=True, fmt=".1%", cmap="Blues", xticklabels=names,
        yticklabels=names, cbar=False, linewidths=0.6, linecolor="white",
        vmin=0, vmax=1, ax=axes[1], annot_kws={"fontsize": 8},
    )
    axes[0].set_title("Absolute confusion matrix", fontsize=14, fontweight="bold")
    axes[1].set_title("Row-normalized confusion matrix (recall)", fontsize=14, fontweight="bold")
    for axis in axes:
        axis.set_xlabel("Predicted crop", fontweight="bold")
        axis.set_ylabel("True crop", fontweight="bold")
        axis.tick_params(axis="x", rotation=42, labelsize=9)
        axis.tick_params(axis="y", rotation=0, labelsize=9)
    _header(
        fig,
        f"{model_name}: classification performance",
        f"{scenario_label} test set. The left panel shows counts; the right panel shows recall-normalized percentages.",
    )
    fig.subplots_adjust(left=0.12, right=0.99, top=0.82, bottom=0.25, wspace=0.24)
    _save(fig, output_path)


def _combined_confusion_figure(
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    scenario_label: str,
    output_path: Path,
    crop_names: dict[int, str],
) -> None:
    """Compare four row-normalized confusion matrices on one square canvas."""
    labels = np.arange(len(crop_names))
    names = [crop_names[index] for index in labels]
    model_style = [
        ("Sentinel", "Blues"),
        ("AlphaEarth", "Oranges"),
        ("Global late fusion", "Greens"),
        ("Validation-selected meta-learner", "Purples"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(18, 17))
    for axis, (model_name, cmap) in zip(axes.flat, model_style):
        cm_norm = confusion_matrix(
            y_true,
            predictions[model_name],
            labels=labels,
            normalize="true",
        )
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".1%",
            cmap=cmap,
            xticklabels=names,
            yticklabels=names,
            cbar=False,
            square=True,
            linewidths=0.6,
            linecolor="white",
            vmin=0,
            vmax=1,
            ax=axis,
            annot_kws={"fontsize": 7.3},
        )
        axis.set_title(model_name, fontsize=14, fontweight="bold", pad=10)
        axis.set_xlabel("Predicted crop", fontweight="bold")
        axis.set_ylabel("True crop", fontweight="bold")
        axis.tick_params(axis="x", rotation=42, labelsize=8.5)
        axis.tick_params(axis="y", rotation=0, labelsize=8.5)
    _header(
        fig,
        f"Model confusion comparison - {scenario_label}",
        "All panels show row-normalized test confusion matrices (class recall) using the same "
        "verified ten-class taxonomy and the same 0-100% scale.",
    )
    fig.subplots_adjust(left=0.12, right=0.98, top=0.89, bottom=0.10, hspace=0.34, wspace=0.23)
    _save(fig, output_path)


def refresh_e05_scenario_visuals(output_root: str | Path, scenario_key: str) -> None:
    """Regenerate calibration and confusion figures for one E05 scenario."""
    _theme()
    output_root = Path(output_root)
    run = output_root / scenario_key
    reports = run / "reports"
    predictions = run / "predictions"
    figures = run / "figures"
    scenario_label = SCENARIO_LABELS[scenario_key]
    crop_names = _scenario_crop_names(reports)

    ece, bins = _calibration_bins(reports)
    name_map = {
        "GlobalLateFusion": "Global late fusion",
        "MetaSelected:tabm_piecewise_context": "TabM + context (selected on validation)",
    }
    bins["display_model"] = bins["model"].replace(name_map)
    ece["display_model"] = ece["model"].replace(name_map)
    model_order = [
        "Sentinel",
        "AlphaEarth",
        "Global late fusion",
        "TabM + context (selected on validation)",
    ]
    colors = {
        "Sentinel": TOKENS["blue"],
        "AlphaEarth": TOKENS["orange"],
        "Global late fusion": TOKENS["olive"],
        "TabM + context (selected on validation)": TOKENS["purple"],
    }
    fig, (ax_curve, ax_ece) = plt.subplots(
        1, 2, figsize=(17, 7), gridspec_kw={"width_ratios": [1.35, 0.8]}
    )
    ax_curve.plot([0, 1], [0, 1], linestyle="--", color=TOKENS["ink"], label="Perfect calibration")
    for model in model_order:
        part = bins[bins["display_model"].eq(model)].sort_values("confidence")
        if part.empty:
            continue
        ece_value = float(ece.loc[ece["display_model"].eq(model), "ece"].iloc[0])
        ax_curve.plot(
            part["confidence"], part["accuracy"], marker="o", markersize=4.5,
            linewidth=1.6, color=colors[model], label=f"{model} · ECE={ece_value:.4f}",
        )
    ax_curve.set_xlim(0, 1)
    ax_curve.set_ylim(0, 1)
    ax_curve.set_aspect("equal", adjustable="box")
    ax_curve.set_xlabel("Mean predicted confidence", fontweight="bold")
    ax_curve.set_ylabel("Observed accuracy", fontweight="bold")
    ax_curve.set_title("Reliability curves", fontweight="bold")
    ax_curve.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax_curve.grid(alpha=0.65)

    ece_plot = ece.set_index("display_model").reindex(model_order).dropna().reset_index()
    bars = ax_ece.barh(
        ece_plot["display_model"], ece_plot["ece"],
        color=[colors[model] for model in ece_plot["display_model"]], edgecolor="white",
    )
    ax_ece.invert_yaxis()
    ax_ece.set_xlabel("Expected calibration error (lower is better)", fontweight="bold")
    ax_ece.set_title("Summary calibration error", fontweight="bold")
    ax_ece.grid(axis="x", alpha=0.65)
    ax_ece.grid(axis="y", visible=False)
    for bar, value in zip(bars, ece_plot["ece"]):
        ax_ece.text(
            value + max(ece_plot["ece"].max() * 0.025, 0.001),
            bar.get_y() + bar.get_height() / 2, f"{value:.4f}",
            va="center", fontfamily="monospace", fontsize=9,
        )
    ax_ece.set_xlim(0, max(0.16, ece_plot["ece"].max() * 1.18))
    _header(
        fig,
        f"E05 probability calibration - {scenario_label}",
        "A calibrated model lies near the diagonal: among predictions made with confidence p, approximately p "
        "should be correct. ECE is the sample-weighted average absolute confidence-accuracy gap.",
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.80, bottom=0.13, wspace=0.30)
    _save(fig, figures / "e05_calibration_ece_test.png")

    sent_df = pd.read_csv(predictions / "preds_sentinel_test.csv")
    sent_probs = sent_df[_ordered_probability_columns(sent_df, "prob_sentinel_class_")].to_numpy()
    y_true = sent_df["true_label"].to_numpy(dtype=int)
    sent_pred = sent_probs.argmax(axis=1)
    alpha_df = pd.read_csv(predictions / "preds_alpha_test.csv")
    alpha_probs = alpha_df[_ordered_probability_columns(alpha_df, "prob_alpha_class_")].to_numpy()
    alpha_y = alpha_df["true_label"].to_numpy(dtype=int)
    late_df = pd.read_csv(predictions / "preds_late_fusion_test.csv")
    late_y = late_df["true_label"].to_numpy(dtype=int)
    late_pred = late_df["pred_late_fusion"].to_numpy(dtype=int)
    meta_df = pd.read_csv(predictions / "preds_meta_fusion_test.csv")
    meta_y = meta_df["true_label"].to_numpy(dtype=int)
    meta_pred = meta_df["pred_meta_fusion"].to_numpy(dtype=int)
    if not (
        np.array_equal(y_true, alpha_y)
        and np.array_equal(y_true, late_y)
        and np.array_equal(y_true, meta_y)
    ):
        raise AssertionError("Expert, late-fusion and meta-learner test rows are not aligned.")
    alpha_pred = alpha_probs.argmax(axis=1)
    with np.load(predictions / "meta_test_probabilities_all_candidates.npz") as archive:
        hgb_probs = archive["hgb_context"]
        npz_y = archive["y_true"].astype(int)
    if not np.array_equal(y_true, npz_y):
        raise AssertionError("Sentinel and HGB test rows are not aligned.")
    hgb_pred = hgb_probs.argmax(axis=1)
    _confusion_figure(
        y_true, sent_pred, "Sentinel-2 temporal expert", scenario_label,
        figures / "e05_confusion_sentinel_absolute_normalized.png",
        crop_names,
    )
    _confusion_figure(
        y_true, hgb_pred, "HGB contextual meta-learner", scenario_label,
        figures / "e05_confusion_hgb_absolute_normalized.png",
        crop_names,
    )
    _combined_confusion_figure(
        y_true,
        {
            "Sentinel": sent_pred,
            "AlphaEarth": alpha_pred,
            "Global late fusion": late_pred,
            "Validation-selected meta-learner": meta_pred,
        },
        scenario_label,
        figures / "e05_confusion_all_models_normalized.png",
        crop_names,
    )

    cm_sent = confusion_matrix(y_true, sent_pred, labels=np.arange(10), normalize="true")
    cm_hgb = confusion_matrix(y_true, hgb_pred, labels=np.arange(10), normalize="true")
    delta = (cm_hgb - cm_sent) * 100
    limit = max(1.0, float(np.abs(delta).max()))
    fig, axis = plt.subplots(figsize=(12.5, 10))
    sns.heatmap(
        delta, annot=True, fmt="+.2f",
        cmap=sns.diverging_palette(25, 145, s=70, l=55, as_cmap=True),
        center=0, vmin=-limit, vmax=limit,
        xticklabels=[crop_names[i] for i in range(10)],
        yticklabels=[crop_names[i] for i in range(10)],
        linewidths=0.6, linecolor="white",
        cbar_kws={"label": "Recall/confusion change (percentage points)"},
        ax=axis, annot_kws={"fontsize": 7.6},
    )
    axis.set_xlabel("Predicted crop", fontweight="bold")
    axis.set_ylabel("True crop", fontweight="bold")
    axis.tick_params(axis="x", rotation=42, labelsize=9)
    axis.tick_params(axis="y", rotation=0, labelsize=9)
    _header(
        fig,
        f"HGB contextual minus Sentinel confusion structure - {scenario_label}",
        "Positive diagonal cells indicate improved recall. Off-diagonal values show how specific confusions "
        "increase or decrease. Values are percentage-point changes.",
    )
    fig.subplots_adjust(left=0.19, right=0.92, top=0.84, bottom=0.22)
    _save(fig, figures / "e05_confusion_sentinel_hgb_delta_composite.png")


def _bin_order(value: str) -> int:
    match = re.match(r"[A-Z_]+(\d+)", str(value))
    return int(match.group(1)) if match else 999


def _diagnostic_dumbbell(
    frame: pd.DataFrame,
    title: str,
    subtitle: str,
    output_path: Path,
    bin_labels: list[str] | None = None,
    x_axis_label: str = "Ordered test stratum",
) -> None:
    frame = frame.copy()
    frame["order"] = frame["group"].map(_bin_order)
    frame = frame.sort_values("order")
    x = np.arange(len(frame))
    fig, (ax_score, ax_delta) = plt.subplots(
        1, 2, figsize=(18, 7), gridspec_kw={"width_ratios": [1.45, 0.75]}
    )
    ax_score.plot(
        x, frame["sentinel_macro_f1"], marker="o", color=TOKENS["blue"],
        label="Sentinel", linewidth=1.8,
    )
    ax_score.plot(
        x, frame["macro_f1"], marker="o", color=TOKENS["purple"],
        label="Validation-selected meta-learner", linewidth=1.8,
    )
    ax_score.set_ylim(0, 1)
    ax_score.set_ylabel("Macro-F1 within bin", fontweight="bold")
    ax_score.set_xlabel(x_axis_label, fontweight="bold")
    if bin_labels is None:
        bin_labels = [f"B{i + 1}" for i in range(len(frame))]
    tick_labels = [
        f"{label}\n{str(group).split(':', 1)[-1].strip()}\nn={int(n):,}"
        for label, group, n in zip(bin_labels, frame["group"], frame["n"])
    ]
    ax_score.set_xticks(x, tick_labels, fontsize=8)
    ax_score.legend(loc="lower right", frameon=False)
    ax_score.grid(alpha=0.65)

    delta = frame["delta_macro_f1_vs_sentinel"].to_numpy()
    bars = ax_delta.bar(
        x, delta,
        color=[TOKENS["olive"] if value >= 0 else TOKENS["orange"] for value in delta],
        edgecolor="white",
    )
    ax_delta.axhline(0, color=TOKENS["ink"], linewidth=1)
    ax_delta.set_ylabel("Meta-learner minus Sentinel", fontweight="bold")
    ax_delta.set_xlabel(x_axis_label, fontweight="bold")
    ax_delta.set_xticks(x, bin_labels, fontsize=8)
    ax_delta.grid(axis="y", alpha=0.65)
    ax_delta.grid(axis="x", visible=False)
    pad = max(np.abs(delta).max() * 0.06, 0.002)
    for bar, value in zip(bars, delta):
        ax_delta.text(
            bar.get_x() + bar.get_width() / 2,
            value + (pad if value >= 0 else -pad),
            f"{value:+.3f}", ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=8.5, fontfamily="monospace",
        )
    _header(fig, title, subtitle)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.16, wspace=0.25)
    _save(fig, output_path)


def refresh_e06_scenario_visuals(output_root: str | Path, scenario_key: str) -> None:
    """Regenerate interpretable E06 niche figures from saved diagnostic tables."""
    _theme()
    output_root = Path(output_root)
    run = output_root / scenario_key
    reports = run / "reports"
    figures = run / "figures"
    overall = pd.read_csv(reports / "e06_models_overall_test.csv")
    groups = pd.read_csv(reports / "e06_models_by_context_group.csv")
    classes = pd.read_csv(reports / "e06_models_by_class.csv")
    crop_names = _scenario_crop_names(
        _matching_e05_root(output_root) / scenario_key / "reports"
    )
    selected = str(
        overall.loc[overall["selected_by_validation"].astype(bool), "model"].iloc[0]
    )
    scenario_label = SCENARIO_LABELS[scenario_key]

    selected_groups = groups[groups["model"].eq(selected)]
    confidence = selected_groups[
        selected_groups["group_variable"].eq("sentinel_confidence_decile")
    ]
    parcel = selected_groups[selected_groups["group_variable"].eq("parcel_size_bin")]
    sentinel_std = selected_groups[
        selected_groups["group_variable"].eq("sentinel_std_bin")
    ]
    alpha_std = selected_groups[
        selected_groups["group_variable"].eq("alpha_std_bin")
    ]
    if not confidence.empty:
        _diagnostic_dumbbell(
            confidence,
            f"Where the selected meta-learner helps: Sentinel confidence - {scenario_label}",
            "D1 contains the least confident Sentinel predictions and D10 the most confident. "
            "Absolute performance and signed gain are shown separately.",
            figures / "e06_selected_delta_by_confidence.png",
            [f"D{i}" for i in range(1, len(confidence) + 1)],
            "Sentinel confidence decile (low to high)",
        )
    if not parcel.empty:
        _diagnostic_dumbbell(
            parcel,
            f"Where the selected meta-learner helps: parcel size - {scenario_label}",
            "Q1 contains the smallest reconstructed parcels and Q5 the largest. Parcel size is measured "
            "in 10 m pixels; absolute performance and signed gain are shown separately.",
            figures / "e06_selected_delta_by_parcel_size.png",
            [f"Q{i}" for i in range(1, len(parcel) + 1)],
            "Reconstructed parcel-size quintile in 10 m pixels (small to large)",
        )
    if not sentinel_std.empty:
        _diagnostic_dumbbell(
            sentinel_std,
            f"Where the selected meta-learner helps: Sentinel variability - {scenario_label}",
            "Q1 contains parcels with the lowest mean Sentinel within-parcel STD and Q5 the highest. "
            "The upper panel shows absolute Macro-F1 and the lower panel the signed gain over Sentinel.",
            figures / "e06_selected_delta_by_sentinel_std.png",
            [f"Q{i}" for i in range(1, len(sentinel_std) + 1)],
            "Sentinel mean-STD quintile (low to high)",
        )
    if not alpha_std.empty:
        _diagnostic_dumbbell(
            alpha_std,
            f"Where the selected meta-learner helps: AlphaEarth variability - {scenario_label}",
            "Q1 contains parcels with the lowest mean AlphaEarth within-parcel STD and Q5 the highest. "
            "The upper panel shows absolute Macro-F1 and the lower panel the signed gain over Sentinel.",
            figures / "e06_selected_delta_by_alpha_std.png",
            [f"Q{i}" for i in range(1, len(alpha_std) + 1)],
            "AlphaEarth mean-STD quintile (low to high)",
        )

    selected_classes = classes[classes["model"].eq(selected)].copy()
    selected_classes["crop_name"] = selected_classes["class_index"].map(crop_names)
    selected_classes = selected_classes.sort_values("delta_class_f1_vs_sentinel")
    y = np.arange(len(selected_classes))
    fig, (ax_scores, ax_delta) = plt.subplots(
        1, 2, figsize=(18, 8), gridspec_kw={"width_ratios": [1.3, 0.85]}
    )
    ax_scores.hlines(
        y, selected_classes["sentinel_class_f1_ovr"],
        selected_classes["class_f1_ovr"], color=TOKENS["neutral_light"], linewidth=4,
    )
    ax_scores.scatter(
        selected_classes["sentinel_class_f1_ovr"], y,
        color=TOKENS["blue"], s=75, label="Sentinel", zorder=3,
    )
    ax_scores.scatter(
        selected_classes["class_f1_ovr"], y,
        color=TOKENS["purple"], s=75,
        label="Validation-selected meta-learner", zorder=3,
    )
    ax_scores.set_yticks(
        y,
        [
            f"{row.crop_name}  (n={int(row.support_test):,})"
            for row in selected_classes.itertuples()
        ],
    )
    ax_scores.set_xlim(0, 1)
    ax_scores.set_xlabel("One-vs-rest class F1", fontweight="bold")
    ax_scores.set_title("Absolute class performance", fontweight="bold")
    ax_scores.legend(loc="upper left", frameon=False)
    ax_scores.grid(axis="x", alpha=0.65)
    ax_scores.grid(axis="y", visible=False)

    delta = selected_classes["delta_class_f1_vs_sentinel"].to_numpy()
    bars = ax_delta.barh(
        y, delta,
        color=[TOKENS["olive"] if value >= 0 else TOKENS["orange"] for value in delta],
        edgecolor="white",
    )
    ax_delta.axvline(0, color=TOKENS["ink"], linewidth=1)
    ax_delta.set_yticks(y, [])
    ax_delta.set_xlabel("Class F1 gain over Sentinel", fontweight="bold")
    ax_delta.set_title("Signed contribution", fontweight="bold")
    ax_delta.grid(axis="x", alpha=0.65)
    ax_delta.grid(axis="y", visible=False)
    pad = max(np.abs(delta).max() * 0.04, 0.001)
    for bar, value in zip(bars, delta):
        ax_delta.text(
            value + (pad if value >= 0 else -pad),
            bar.get_y() + bar.get_height() / 2,
            f"{value:+.3f}", ha="left" if value >= 0 else "right",
            va="center", fontsize=8.5, fontfamily="monospace",
        )
    _header(
        fig,
        f"Crop-specific effect of the selected meta-learner - {scenario_label}",
        "Classes use the verified ten-class harmonized taxonomy. The left panel prevents a large delta "
        "from being mistaken for high absolute performance; the right panel isolates the contribution over Sentinel.",
    )
    fig.subplots_adjust(left=0.19, right=0.98, top=0.79, bottom=0.13, wspace=0.18)
    _save(fig, figures / "e06_selected_class_delta_vs_sentinel.png")


def refresh_e06_aggregate_visuals(output_root: str | Path) -> None:
    """Create the three cross-scenario summaries owned by E06."""
    _theme()
    output_root = Path(output_root)
    aggregate = output_root / "_all_scenarios"
    figures = aggregate / "figures"
    reports = aggregate / "reports"
    figures.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    group_frames = []
    class_frames = []
    for scenario in SCENARIOS:
        scenario_reports = output_root / scenario / "reports"
        groups = pd.read_csv(
            scenario_reports / "e06_models_by_context_group.csv"
        )
        classes = pd.read_csv(
            scenario_reports / "e06_models_by_class.csv"
        )
        selected_groups = groups[
            groups["selected_by_validation"].astype(bool)
        ].copy()
        selected_classes = classes[
            classes["selected_by_validation"].astype(bool)
        ].copy()
        selected_classes["crop_name"] = selected_classes["class_index"].map(
            _scenario_crop_names(
                _matching_e05_root(output_root) / scenario / "reports"
            )
        )
        group_frames.append(selected_groups)
        class_frames.append(selected_classes)

    selected_groups = pd.concat(group_frames, ignore_index=True)
    selected_classes = pd.concat(class_frames, ignore_index=True)
    selected_groups.to_csv(
        reports / "e06_selected_models_by_context_all_scenarios.csv",
        index=False,
    )
    selected_classes.to_csv(
        reports / "e06_selected_models_by_crop_all_scenarios.csv",
        index=False,
    )

    def plot_ordered_groups(
        group_variable: str,
        output_name: str,
        title: str,
        subtitle: str,
        tick_prefix: str,
        x_label: str,
    ) -> None:
        frame = selected_groups[
            selected_groups["group_variable"].eq(group_variable)
        ].copy()
        if frame.empty:
            return
        frame["bin_order"] = (
            frame["group"].str.extract(r"(\d+)")[0].astype(int)
        )
        fig, axes = plt.subplots(
            1, 3, figsize=(20, 6.8), sharey=True
        )
        for axis, scenario in zip(axes, SCENARIOS):
            part = frame[frame["scenario_key"].eq(scenario)].sort_values(
                "bin_order"
            )
            x = np.arange(len(part))
            delta = part["delta_macro_f1_vs_sentinel"].to_numpy()
            bars = axis.bar(
                x,
                delta,
                color=[
                    TOKENS["olive"] if value >= 0 else TOKENS["orange"]
                    for value in delta
                ],
                edgecolor="white",
            )
            axis.axhline(0, color=TOKENS["ink"], linewidth=1)
            axis.set_xticks(
                x, [f"{tick_prefix}{i}" for i in range(1, len(part) + 1)]
            )
            axis.set_title(SCENARIO_LABELS[scenario], fontweight="bold")
            axis.set_xlabel(x_label)
            axis.grid(axis="x", visible=False)
            pad = max(np.max(np.abs(delta)) * 0.05, 0.001)
            for bar, value in zip(bars, delta):
                axis.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + (pad if value >= 0 else -pad),
                    f"{value:+.3f}",
                    ha="center",
                    va="bottom" if value >= 0 else "top",
                    fontsize=8.5,
                    fontfamily="monospace",
                )
        axes[0].set_ylabel("Macro-F1 gain over Sentinel", fontweight="bold")
        _header(fig, title, subtitle)
        fig.subplots_adjust(
            left=0.06, right=0.99, top=0.78, bottom=0.14, wspace=0.12
        )
        _save(fig, figures / output_name)

    plot_ordered_groups(
        "sentinel_confidence_decile",
        "e06_confidence_deciles_all_scenarios.png",
        "E06 AlphaEarth contribution by Sentinel confidence",
        "Each panel uses the validation-selected meta-learner for that scenario. "
        "D1 contains the least confident Sentinel predictions and D10 the most confident.",
        "D",
        "Sentinel confidence decile",
    )
    plot_ordered_groups(
        "parcel_size_bin",
        "e06_parcel_size_quintiles_all_scenarios.png",
        "E06 AlphaEarth contribution by reconstructed parcel size",
        "Each panel uses the validation-selected meta-learner. Q1 contains the smallest "
        "parcels and Q5 the largest, measured using reconstructed 10 m pixel counts.",
        "Q",
        "Parcel-size quintile",
    )

    crop_pivot = selected_classes.pivot_table(
        index="crop_name",
        columns="scenario_key",
        values="delta_class_f1_vs_sentinel",
        aggfunc="first",
    ).reindex(columns=SCENARIOS)
    crop_pivot["mean_delta"] = crop_pivot.mean(axis=1)
    crop_pivot = crop_pivot.sort_values("mean_delta").drop(
        columns="mean_delta"
    )
    fig, axis = plt.subplots(figsize=(11, max(7, len(crop_pivot) * 0.55)))
    sns.heatmap(
        crop_pivot,
        cmap=sns.diverging_palette(25, 135, as_cmap=True),
        center=0,
        annot=True,
        fmt="+.3f",
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "Class F1 gain over Sentinel"},
        ax=axis,
    )
    axis.set_xticklabels(
        [SCENARIO_LABELS[key] for key in SCENARIOS], rotation=0
    )
    axis.set_xlabel("")
    axis.set_ylabel("")
    _header(
        fig,
        "E06 crop-specific contribution of the selected meta-learners",
        "Positive values indicate that the validation-selected contextual meta-learner "
        "improves one-vs-rest class F1 over Sentinel; negative values indicate degradation.",
    )
    fig.subplots_adjust(left=0.22, right=0.94, top=0.82, bottom=0.12)
    _save(fig, figures / "e06_crop_effect_all_scenarios.png")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    e05_root = project_root / "output" / "experiments" / "E05_contextual_meta_learner_benchmark"
    e06_root = project_root / "output" / "experiments" / "E06_alphaearth_niche_diagnostics"
    refresh_e05_aggregate_visuals(e05_root)
    for scenario in SCENARIOS:
        refresh_e05_scenario_visuals(e05_root, scenario)
        refresh_e06_scenario_visuals(e06_root, scenario)
    refresh_e06_aggregate_visuals(e06_root)
