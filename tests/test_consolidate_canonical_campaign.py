import csv
from pathlib import Path

from scripts.consolidate_canonical_campaign import consolidate_campaign


def _write(path: Path, field: str, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[field])
        writer.writeheader()
        writer.writerow({field: value})


def test_consolidation_preserves_provenance_and_separates_families(
    tmp_path: Path,
) -> None:
    experiments = tmp_path / "output" / "experiments"
    _write(
        experiments
        / "E01_example"
        / "S1_Regional"
        / "reports"
        / "benchmark_summary_test.csv",
        "macro_f1_test",
        0.8,
    )
    _write(
        experiments
        / "E03_example"
        / "S1_Regional"
        / "reports"
        / "training_history.csv",
        "epoch",
        1,
    )

    outputs = consolidate_campaign(tmp_path, "canonical_test")

    metrics = list(csv.DictReader(outputs["test_metrics"].open(encoding="utf-8")))
    histories = list(
        csv.DictReader(outputs["training_histories"].open(encoding="utf-8"))
    )
    assert metrics[0]["campaign_id"] == "canonical_test"
    assert metrics[0]["experiment"] == "E01_example"
    assert metrics[0]["scenario"] == "S1_Regional"
    assert metrics[0]["source_file"] == "benchmark_summary_test.csv"
    assert histories[0]["epoch"] == "1"
    assert "epoch" not in metrics[0]

