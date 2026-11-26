import csv
from pathlib import Path

import pytest

from scripts.canonical_campaign_core import (
    CampaignIntegrityError,
    validate_e16_completeness,
    validate_probability_csv,
    validate_step_artifacts,
)
from scripts.canonical_campaign_manifest import CampaignStep


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_validate_step_requires_each_report_in_each_scenario(tmp_path: Path) -> None:
    step = CampaignStep(
        key="E99",
        notebook="notebooks/example.ipynb",
        executed_notebook="example_executed.ipynb",
        experiment_name="E99_example",
        description="fixture",
        required_report_globs=("metrics.csv",),
    )
    for scenario in ("S1_Regional", "S2_Spatial", "S3_Temporal"):
        _write_csv(
            tmp_path
            / "output"
            / "experiments"
            / "E99_example"
            / scenario
            / "reports"
            / "metrics.csv",
            [{"macro_f1_test": 0.8, "accuracy_test": 0.9}],
        )

    result = validate_step_artifacts(tmp_path, step)
    assert result["ok"] is True
    assert result["csv_files_checked"] == 3


def test_validate_step_rejects_missing_and_invalid_metric(tmp_path: Path) -> None:
    step = CampaignStep(
        key="E99",
        notebook="notebooks/example.ipynb",
        executed_notebook="example_executed.ipynb",
        experiment_name="E99_example",
        description="fixture",
        required_report_globs=("metrics.csv",),
    )
    _write_csv(
        tmp_path
        / "output"
        / "experiments"
        / "E99_example"
        / "S1_Regional"
        / "reports"
        / "metrics.csv",
        [{"macro_f1_test": 1.4}],
    )

    with pytest.raises(CampaignIntegrityError):
        validate_step_artifacts(tmp_path, step)


def test_validate_step_accepts_signed_macro_f1_drop(tmp_path: Path) -> None:
    step = CampaignStep(
        key="E99",
        notebook="notebooks/example.ipynb",
        executed_notebook="example_executed.ipynb",
        experiment_name="E99_example",
        description="fixture",
        required_report_globs=("metrics.csv",),
    )
    for scenario in ("S1_Regional", "S2_Spatial", "S3_Temporal"):
        _write_csv(
            tmp_path
            / "output"
            / "experiments"
            / "E99_example"
            / scenario
            / "reports"
            / "metrics.csv",
            [{"macro_f1": 0.8, "macro_f1_drop_vs_original": -0.02}],
        )

    result = validate_step_artifacts(tmp_path, step)
    assert result["ok"] is True


def test_e16_requires_all_fraction_seed_model_combinations(tmp_path: Path) -> None:
    fractions = (0.1, 1.0)
    seeds = (42, 43)
    models = ("Sentinel-only", "AlphaEarth-only", "Late fusion", "E07 router")
    rows = [
        {
            "train_fraction_requested": fraction,
            "seed": seed,
            "model": model,
            "macro_f1_test": 0.75,
        }
        for fraction in fractions
        for seed in seeds
        for model in models
    ]
    path = tmp_path / "metrics.csv"
    _write_csv(path, rows)

    result = validate_e16_completeness(path, fractions, seeds)
    assert result["rows"] == 16
    assert result["combinations"] == 16

    _write_csv(path, rows[:-1])
    with pytest.raises(CampaignIntegrityError, match="incomplete"):
        validate_e16_completeness(path, fractions, seeds)


def test_probability_csv_checks_ten_probabilities_and_normalization(
    tmp_path: Path,
) -> None:
    columns = [f"prob_model_class_{index}" for index in range(10)]
    valid = {column: 0.1 for column in columns}
    valid["true_label"] = 3
    path = tmp_path / "predictions.csv"
    _write_csv(path, [valid])

    result = validate_probability_csv(
        path, probability_prefix="prob_model_class_"
    )
    assert result["rows"] == 1

    invalid = dict(valid)
    invalid[columns[0]] = 0.4
    _write_csv(path, [invalid])
    with pytest.raises(CampaignIntegrityError, match="sum to one"):
        validate_probability_csv(path, probability_prefix="prob_model_class_")
