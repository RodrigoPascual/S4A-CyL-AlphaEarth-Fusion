from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from phase05_common import (
    MODEL_COLORS,
    SCENARIO_KEYS_ORDERED,
    SCENARIO_LABELS,
    base_metrics,
    classwise_metrics,
    ensure_dirs,
    load_e05_optional_models,
    load_e07_probabilities,
    normalize_rows,
    workspace_from_cwd,
)


def config_from_environment(workspace_root: Path) -> dict:
    return {
        "workspace_root": workspace_root,
        "experiment_name": os.environ.get("E11_EXPERIMENT_NAME", "E11_alphaearth_counterfactual_audit"),
        "scenario_key": os.environ.get("E11_SCENARIO_KEY", "S3_Temporal"),
        "e07_experiment_name": os.environ.get("E11_E07_EXPERIMENT_NAME", "E07_regularized_dynamic_ensembler_clean_taxonomy"),
        "e05_experiment_name": os.environ.get("E11_E05_EXPERIMENT_NAME", "E05_contextual_meta_learner_benchmark_clean_taxonomy"),
        "seed": int(os.environ.get("E11_SEED", "42")),
    }


def load_inputs(cfg: dict, scenario_key: str) -> dict:
    e07 = load_e07_probabilities(cfg["workspace_root"], cfg["e07_experiment_name"], scenario_key)
    y_true = e07["y_true"].astype(int)
    class_names = [str(x) for x in e07["class_names"].tolist()]
    e05_models = load_e05_optional_models(cfg["workspace_root"], cfg["e05_experiment_name"], scenario_key, y_true)
    run_summary = (
        cfg["workspace_root"]
        / "output"
        / "experiments"
        / cfg["e07_experiment_name"]
        / scenario_key
        / "reports"
        / "e07_run_summary.json"
    )
    w_sentinel = 0.60
    if run_summary.exists():
        payload = json.loads(run_summary.read_text(encoding="utf-8"))
        w_sentinel = float(payload.get("global_late_fusion_sentinel_weight", w_sentinel))
    return {
        "y_true": y_true,
        "class_names": class_names,
        "sentinel": normalize_rows(e07["sentinel"]),
        "alphaearth": normalize_rows(e07["alphaearth"]),
        "selected_router": normalize_rows(e07["selected_router"]),
        "alpha_gate": np.asarray(e07["alpha_gate"], dtype=np.float64),
        "late_fusion": normalize_rows(e05_models.get("Late fusion", w_sentinel * e07["sentinel"] + (1 - w_sentinel) * e07["alphaearth"])),
        "meta_selected": normalize_rows(e05_models["E05 selected meta-learner"]) if "E05 selected meta-learner" in e05_models else None,
        "w_sentinel": w_sentinel,
    }


def mix_with_gate(sentinel: np.ndarray, alpha: np.ndarray, gate: np.ndarray) -> np.ndarray:
    gate = np.clip(gate.reshape(-1, 1), 0.0, 1.0)
    return normalize_rows((1.0 - gate) * sentinel + gate * alpha)


def counterfactual_alpha_variants(
    y_true: np.ndarray,
    alpha: np.ndarray,
    sentinel_conf: np.ndarray,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n, k = alpha.shape
    variants: dict[str, np.ndarray] = {}
    variants["Alpha original"] = alpha
    variants["Alpha permuted globally"] = alpha[rng.permutation(n)]
    within_class = alpha.copy()
    for cls in np.unique(y_true):
        idx = np.flatnonzero(y_true == cls)
        within_class[idx] = alpha[rng.permutation(idx)]
    variants["Alpha permuted within true crop"] = within_class
    decile = pd.qcut(sentinel_conf, q=10, labels=False, duplicates="drop")
    within_conf = alpha.copy()
    for d in pd.Series(decile).dropna().unique():
        idx = np.flatnonzero(decile == d)
        within_conf[idx] = alpha[rng.permutation(idx)]
    variants["Alpha permuted within Sentinel confidence"] = within_conf
    variants["Alpha replaced by uniform"] = np.ones((n, k), dtype=np.float64) / k
    return variants


def evaluate_counterfactuals(data: dict, scenario_key: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    y = data["y_true"]
    sentinel = data["sentinel"]
    alpha = data["alphaearth"]
    gate = data["alpha_gate"]
    w_s = data["w_sentinel"]
    class_names = data["class_names"]
    sentinel_conf = sentinel.max(axis=1)
    alpha_variants = counterfactual_alpha_variants(y, alpha, sentinel_conf, seed)

    rows = []
    class_rows = []
    conf_rows = []
    reference_router = data["selected_router"]
    reference_late = data["late_fusion"]
    router_replay = mix_with_gate(sentinel, alpha, gate)
    base_models = {
        "Sentinel": sentinel,
        "AlphaEarth": alpha,
        "Late fusion original": reference_late,
        "E07 router original": reference_router,
        "Router replay original": router_replay,
    }
    if data["meta_selected"] is not None:
        base_models["E05 selected meta-learner"] = data["meta_selected"]
    for model_name, probs in base_models.items():
        row = base_metrics(y, probs)
        row.update({"scenario_key": scenario_key, "family": "reference", "variant": model_name, "alpha_counterfactual": "none"})
        rows.append(row)
        class_rows.append(
            classwise_metrics(y, probs, class_names, model_name).assign(
                scenario_key=scenario_key,
                family="reference",
                variant=model_name,
                alpha_counterfactual="none",
            )
        )

    for alpha_name, alpha_cf in alpha_variants.items():
        if alpha_name == "Alpha original":
            continue
        late_cf = normalize_rows(w_s * sentinel + (1.0 - w_s) * alpha_cf)
        replay_cf = mix_with_gate(sentinel, alpha_cf, gate)
        for model_name, probs, original in [
            ("Late fusion counterfactual", late_cf, reference_late),
            ("Router replay counterfactual", replay_cf, router_replay),
        ]:
            row = base_metrics(y, probs)
            original_metrics = base_metrics(y, original)
            row.update(
                {
                    "scenario_key": scenario_key,
                    "family": "counterfactual",
                    "variant": model_name,
                    "alpha_counterfactual": alpha_name,
                    "macro_f1_drop_vs_original": original_metrics["macro_f1"] - row["macro_f1"],
                }
            )
            rows.append(row)
            c = classwise_metrics(y, probs, class_names, model_name).assign(
                scenario_key=scenario_key,
                family="counterfactual",
                variant=model_name,
                alpha_counterfactual=alpha_name,
            )
            original_c = classwise_metrics(y, original, class_names, "original")[["class_index", "f1", "recall", "precision"]].rename(
                columns={"f1": "f1_original", "recall": "recall_original", "precision": "precision_original"}
            )
            c = c.merge(original_c, on="class_index", how="left")
            c["delta_f1_vs_original"] = c["f1"] - c["f1_original"]
            c["delta_recall_vs_original"] = c["recall"] - c["recall_original"]
            class_rows.append(c)

    # Confidence-decile table for the most interpretable perturbation.
    decile = pd.qcut(sentinel_conf, q=10, labels=False, duplicates="drop") + 1
    for d in sorted(pd.Series(decile).dropna().unique()):
        mask = decile == d
        for label, probs in {
            "Sentinel": sentinel,
            "E07 router original": reference_router,
            "Router replay original": router_replay,
            "Router replay with globally permuted AlphaEarth": mix_with_gate(sentinel, alpha_variants["Alpha permuted globally"], gate),
        }.items():
            row = base_metrics(y[mask], probs[mask])
            row.update({"scenario_key": scenario_key, "sentinel_confidence_decile": int(d), "variant": label, "n": int(mask.sum())})
            conf_rows.append(row)

    return pd.DataFrame(rows), pd.concat(class_rows, ignore_index=True), pd.DataFrame(conf_rows)


def plot_main_dashboard(metrics: pd.DataFrame, conf: pd.DataFrame, class_df: pd.DataFrame, fig_dir: Path, scenario_key: str) -> None:
    if "variant" not in class_df.columns and "model" in class_df.columns:
        class_df = class_df.assign(variant=class_df["model"])

    fig, axes = plt.subplots(2, 2, figsize=(20, 13))
    fig.suptitle(f"E11 AlphaEarth counterfactual audit - {SCENARIO_LABELS[scenario_key]}", fontsize=20, fontweight="bold")

    ax = axes[0, 0]
    show = metrics[metrics["variant"].isin(["Sentinel", "AlphaEarth", "Late fusion original", "E07 router original", "Router replay original", "E05 selected meta-learner"])].copy()
    name_map = {"Late fusion original": "Late fusion", "E07 router original": "E07 regularized router", "Router replay original": "Router replay"}
    show["label"] = show["variant"].replace(name_map)
    show = show.sort_values("macro_f1")
    ax.barh(show["label"], show["macro_f1"], color=[MODEL_COLORS.get(x, "#64748B") for x in show["label"]])
    ax.set_xlim(0.55, 1.0)
    ax.set_xlabel("Macro-F1 on test")
    ax.set_title("Reference models", fontweight="bold")
    for patch, value in zip(ax.patches, show["macro_f1"]):
        ax.text(value + 0.004, patch.get_y() + patch.get_height() / 2, f"{value:.4f}", va="center", fontsize=10, fontweight="bold")

    ax = axes[0, 1]
    cf = metrics[(metrics["family"] == "counterfactual") & (metrics["variant"] == "Router replay counterfactual")].copy()
    cf = cf.sort_values("macro_f1_drop_vs_original")
    ax.barh(cf["alpha_counterfactual"], cf["macro_f1_drop_vs_original"], color="#DC2626")
    ax.set_xlabel("Macro-F1 drop when AlphaEarth is degraded")
    ax.set_title("Does AlphaEarth carry aligned information?", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    for patch, value in zip(ax.patches, cf["macro_f1_drop_vs_original"]):
        ax.text(value + 0.001, patch.get_y() + patch.get_height() / 2, f"{value:.4f}", va="center", fontsize=10, fontweight="bold")

    ax = axes[1, 0]
    conf_show = conf[conf["variant"].isin(["Sentinel", "E07 router original", "Router replay with globally permuted AlphaEarth"])].copy()
    sns.lineplot(data=conf_show, x="sentinel_confidence_decile", y="macro_f1", hue="variant", marker="o", linewidth=2.5, ax=ax)
    ax.set_xlabel("D1 = least confident Sentinel samples; D10 = most confident")
    ax.set_ylabel("Macro-F1")
    ax.set_title("Counterfactual effect by Sentinel confidence", fontweight="bold")
    ax.legend(fontsize=9)

    ax = axes[1, 1]
    crop_cf = class_df[
        (class_df["variant"] == "Router replay counterfactual")
        & (class_df["alpha_counterfactual"] == "Alpha permuted globally")
    ].copy()
    crop_cf = crop_cf.sort_values("delta_f1_vs_original")
    colors = ["#DC2626" if v < 0 else "#16A34A" for v in crop_cf["delta_f1_vs_original"]]
    ax.barh(crop_cf["crop"], crop_cf["delta_f1_vs_original"], color=colors)
    ax.axvline(0, color="#111827", linewidth=1.2)
    ax.set_xlabel("Class F1 change after global AlphaEarth permutation")
    ax.set_title("Which crops rely most on aligned AlphaEarth?", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(fig_dir / "e11_alphaearth_counterfactual_dashboard.png", dpi=360)
    fig.savefig(fig_dir / "e11_alphaearth_counterfactual_dashboard.pdf")
    plt.close(fig)


def plot_confusion_counterfactual(data: dict, fig_dir: Path, scenario_key: str) -> None:
    y = data["y_true"]
    class_names = data["class_names"]
    sentinel = data["sentinel"]
    router = data["selected_router"]
    gate = data["alpha_gate"]
    rng = np.random.default_rng(7)
    alpha_perm = data["alphaearth"][rng.permutation(len(y))]
    replay_perm = mix_with_gate(sentinel, alpha_perm, gate)
    cm_router = confusion_matrix(y, router.argmax(axis=1), normalize="true")
    cm_perm = confusion_matrix(y, replay_perm.argmax(axis=1), normalize="true")
    delta = (cm_perm - cm_router) * 100
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        delta,
        annot=True,
        fmt="+.2f",
        cmap="RdYlGn",
        center=0,
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.35,
        cbar_kws={"label": "Counterfactual - original router replay (pp)"},
        ax=ax,
    )
    ax.set_title(
        f"E11 effect of globally permuting AlphaEarth - {SCENARIO_LABELS[scenario_key]}\nrow-normalized confusion difference, percentage points",
        fontweight="bold",
    )
    ax.set_xlabel("Predicted crop")
    ax.set_ylabel("True crop")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "e11_alpha_permutation_confusion_delta.png", dpi=360)
    plt.close(fig)


def run_scenario(cfg: dict, scenario_key: str) -> pd.DataFrame:
    dirs = ensure_dirs(cfg["workspace_root"] / "output" / "experiments" / cfg["experiment_name"] / scenario_key)
    data = load_inputs(cfg, scenario_key)
    metrics, class_df, conf_df = evaluate_counterfactuals(data, scenario_key, cfg["seed"])
    metrics.to_csv(dirs["reports"] / "e11_counterfactual_metrics.csv", index=False)
    class_df.to_csv(dirs["reports"] / "e11_counterfactual_by_crop.csv", index=False)
    conf_df.to_csv(dirs["reports"] / "e11_counterfactual_by_sentinel_confidence.csv", index=False)
    plot_main_dashboard(metrics, conf_df, class_df, dirs["figures"], scenario_key)
    plot_confusion_counterfactual(data, dirs["figures"], scenario_key)
    print(metrics[["variant", "alpha_counterfactual", "macro_f1", "macro_f1_drop_vs_original"]].fillna(""))
    return metrics


def aggregate(cfg: dict) -> None:
    root = cfg["workspace_root"] / "output" / "experiments" / cfg["experiment_name"]
    dirs = ensure_dirs(root / "_all_scenarios")
    frames = []
    for sk in SCENARIO_KEYS_ORDERED:
        path = root / sk / "reports" / "e11_counterfactual_metrics.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
    if not frames:
        return
    metrics = pd.concat(frames, ignore_index=True)
    metrics.to_csv(dirs["reports"] / "e11_all_scenarios_counterfactual_metrics.csv", index=False)
    show = metrics[
        (metrics["family"] == "counterfactual")
        & (metrics["variant"] == "Router replay counterfactual")
    ].copy()
    fig, ax = plt.subplots(figsize=(15, 7))
    sns.barplot(data=show, x="scenario_key", y="macro_f1_drop_vs_original", hue="alpha_counterfactual", ax=ax)
    ax.set_xlabel("Scenario")
    ax.set_ylabel("Macro-F1 drop vs original router replay")
    ax.set_title("E11 AlphaEarth counterfactual sensitivity across scenarios", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Counterfactual", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(dirs["figures"] / "e11_all_scenarios_counterfactual_sensitivity.png", dpi=360)
    fig.savefig(dirs["figures"] / "e11_all_scenarios_counterfactual_sensitivity.pdf")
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
