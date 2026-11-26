import subprocess
import sys
from pathlib import Path

from scripts.run_canonical_campaign import scientific_configuration_projection


ROOT = Path(__file__).resolve().parents[1]


def test_dry_run_lists_canonical_scope_without_e15() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/run_canonical_campaign.py", "--dry-run"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "E01:" in result.stdout
    assert "E14:" in result.stdout
    assert "E16:" in result.stdout
    assert "E15:" not in result.stdout
    assert "E15 is intentionally excluded" in result.stdout


def test_scientific_projection_ignores_only_orchestrator_hashes() -> None:
    base = {
        "schema_version": 1,
        "expected_class_ids": [110],
        "steps": [{"key": "E01", "notebook_sha256": "same"}],
        "implementation_files": [
            {"path": "scripts/run_e01.py", "sha256": "science"},
            {"path": "scripts/canonical_campaign_core.py", "sha256": "old"},
        ],
    }
    hotfix = {
        **base,
        "implementation_files": [
            {"path": "scripts/run_e01.py", "sha256": "science"},
            {"path": "scripts/canonical_campaign_core.py", "sha256": "new"},
        ],
    }
    assert scientific_configuration_projection(base) == scientific_configuration_projection(
        hotfix
    )

    changed_science = {
        **base,
        "implementation_files": [
            {"path": "scripts/run_e01.py", "sha256": "changed"},
            {"path": "scripts/canonical_campaign_core.py", "sha256": "new"},
        ],
    }
    assert scientific_configuration_projection(
        base
    ) != scientific_configuration_projection(changed_science)
