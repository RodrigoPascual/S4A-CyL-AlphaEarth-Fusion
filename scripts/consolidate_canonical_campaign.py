from __future__ import annotations

import csv
from collections import OrderedDict
from pathlib import Path
from typing import Iterable


PROVENANCE_COLUMNS = (
    "campaign_id",
    "experiment",
    "scenario",
    "source_file",
    "source_path",
)


def _family_for(path: Path) -> str | None:
    name = path.name.lower()
    if "history" in name:
        return "training_histories"
    if "importance" in name:
        return "feature_importances"
    if "per_class" in name or "by_class" in name or "models_by_class" in name:
        return "per_class_metrics"
    if (
        "bin_boundar" in name
        or "context_group" in name
        or "routing_audit" in name
        or "counterfactual" in name
        or "conformal" in name
    ):
        return "conditional_diagnostics"
    if "selection" in name or "selected_" in name or "weight_curve" in name:
        return "validation_selections"
    if "ablation" in name or "variant" in name or "feature_set" in name:
        return "ablation_results"
    if "e16_label_efficiency_metrics" in name:
        return "e16_all_runs"
    if "e16_label_efficiency_summary" in name or "e16_gain_over" in name:
        return "e16_summary"
    if "metric" in name or "benchmark_summary" in name or "overall_test" in name:
        return "test_metrics"
    return None


def _read_rows(
    path: Path,
    *,
    workspace_root: Path,
    campaign_id: str,
    experiment: str,
    scenario: str,
) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            rows.append(
                {
                    "campaign_id": campaign_id,
                    "experiment": experiment,
                    "scenario": scenario,
                    "source_file": path.name,
                    "source_path": str(path.relative_to(workspace_root)),
                    **{str(key): value for key, value in row.items()},
                }
            )
        return rows


def _write_union_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    row_values = list(rows)
    fields: OrderedDict[str, None] = OrderedDict(
        (column, None) for column in PROVENANCE_COLUMNS
    )
    for row in row_values:
        for column in row:
            fields.setdefault(column, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(row_values)


def consolidate_campaign(
    workspace_root: Path,
    campaign_id: str,
) -> dict[str, Path]:
    experiments_root = workspace_root / "output" / "experiments"
    destination = (
        workspace_root / "output" / "canonical_campaigns" / campaign_id / "consolidated"
    )
    families: dict[str, list[dict[str, str]]] = {
        "test_metrics": [],
        "validation_selections": [],
        "per_class_metrics": [],
        "training_histories": [],
        "ablation_results": [],
        "conditional_diagnostics": [],
        "feature_importances": [],
        "e16_all_runs": [],
        "e16_summary": [],
    }
    artefacts: list[dict[str, object]] = []
    predictions: list[dict[str, object]] = []

    if experiments_root.is_dir():
        for experiment_root in sorted(
            path for path in experiments_root.iterdir() if path.is_dir()
        ):
            for path in sorted(
                candidate
                for candidate in experiment_root.rglob("*")
                if candidate.is_file()
            ):
                relative = path.relative_to(experiment_root)
                scenario = relative.parts[0] if relative.parts else ""
                entry = {
                    "campaign_id": campaign_id,
                    "experiment": experiment_root.name,
                    "scenario": scenario,
                    "source_file": path.name,
                    "source_path": str(path.relative_to(workspace_root)),
                    "bytes": path.stat().st_size,
                    "suffix": path.suffix.lower(),
                }
                artefacts.append(entry)
                if "predictions" in relative.parts:
                    predictions.append(entry)
                if path.suffix.lower() != ".csv":
                    continue
                family = _family_for(path)
                if family:
                    families[family].extend(
                        _read_rows(
                            path,
                            workspace_root=workspace_root,
                            campaign_id=campaign_id,
                            experiment=experiment_root.name,
                            scenario=scenario,
                        )
                    )

    outputs: dict[str, Path] = {}
    for family, rows in families.items():
        output_path = destination / f"all_{family}.csv"
        _write_union_csv(output_path, rows)
        outputs[family] = output_path

    artefact_path = destination / "artefact_catalog.csv"
    prediction_path = destination / "canonical_prediction_catalog.csv"
    _write_union_csv(artefact_path, artefacts)
    _write_union_csv(prediction_path, predictions)
    outputs["artefact_catalog"] = artefact_path
    outputs["prediction_catalog"] = prediction_path
    return outputs

