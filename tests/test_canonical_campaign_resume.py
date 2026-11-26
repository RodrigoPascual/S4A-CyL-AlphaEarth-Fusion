from pathlib import Path

import pytest

from scripts.canonical_campaign_core import (
    CampaignIntegrityError,
    create_campaign_state,
    load_campaign_state,
    recover_interrupted_steps,
    transition_step,
)


def test_state_round_trip_and_legal_transitions(tmp_path: Path) -> None:
    state = create_campaign_state(tmp_path, "canonical_20260731_120000", ["E01"])

    transition_step(state, "E01", "RUNNING", message="started")
    transition_step(state, "E01", "VALIDATING")
    transition_step(state, "E01", "COMPLETED", validation={"ok": True})

    loaded = load_campaign_state(Path(state["_state_path"]))
    step = loaded["steps"]["E01"]
    assert step["status"] == "COMPLETED"
    assert step["attempts"] == 1
    assert step["completed_at"]
    assert step["validation"] == {"ok": True}


def test_illegal_transition_is_rejected(tmp_path: Path) -> None:
    state = create_campaign_state(tmp_path, "canonical_20260731_120001", ["E01"])

    with pytest.raises(CampaignIntegrityError, match="Illegal step transition"):
        transition_step(state, "E01", "COMPLETED")


def test_recovery_quarantines_partial_output_and_resets_step(tmp_path: Path) -> None:
    state = create_campaign_state(tmp_path, "canonical_20260731_120002", ["E01"])
    transition_step(state, "E01", "RUNNING")
    partial = tmp_path / "output" / "experiments" / "E01_example"
    partial.mkdir(parents=True)
    (partial / "partial.csv").write_text("x\n1\n", encoding="utf-8")

    recovered = recover_interrupted_steps(
        tmp_path,
        state,
        {"E01": "E01_example"},
    )

    assert recovered == ["E01"]
    assert state["steps"]["E01"]["status"] == "PENDING"
    assert not partial.exists()
    quarantined = list(
        (
            tmp_path
            / "output"
            / "canonical_campaigns"
            / state["campaign_id"]
            / "quarantine"
            / "E01"
        ).glob("attempt_*")
    )
    assert len(quarantined) == 1
    assert (quarantined[0] / "partial.csv").is_file()


def test_completed_step_is_not_recovered(tmp_path: Path) -> None:
    state = create_campaign_state(tmp_path, "canonical_20260731_120003", ["E01"])
    transition_step(state, "E01", "RUNNING")
    transition_step(state, "E01", "VALIDATING")
    transition_step(state, "E01", "COMPLETED", validation={"ok": True})

    assert recover_interrupted_steps(
        tmp_path, state, {"E01": "E01_example"}
    ) == []

