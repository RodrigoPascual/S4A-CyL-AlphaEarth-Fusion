"""Tests for the per-arm benchmark and the complementarity decomposition.

These two functions turn "the gain went down" into "this is where it went down",
so their definitions have to be exact.  In particular the distinction between a
fix the auxiliary expert explains and one it does not is the whole content of
the recalibration question, and a sign error there would answer it backwards.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest


HERE = Path(__file__).resolve().parent
MODULE_PATH = HERE.parent / "parcel_disjoint_protocol.py"


def load_protocol():
    spec = importlib.util.spec_from_file_location("parcel_disjoint_protocol", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def protocol():
    return load_protocol()


def test_benchmark_reference_row_is_zero_and_rer_matches_definition(protocol):
    y = np.array([0, 0, 1, 1, 2, 2])
    sentinel = np.array([0, 1, 1, 1, 2, 2])       # one error
    perfect = y.copy()
    table = protocol.candidate_benchmark(
        y_true=y,
        candidate_predictions={"sentinel_expert": sentinel, "perfect": perfect},
    ).set_index("candidate")

    assert table.loc["sentinel_expert", "delta_vs_sentinel"] == pytest.approx(0.0)
    assert table.loc["sentinel_expert", "rer_percent"] == pytest.approx(0.0)
    # A perfect candidate removes all of the residual error, by definition.
    assert table.loc["perfect", "macro_f1"] == pytest.approx(1.0)
    assert table.loc["perfect", "rer_percent"] == pytest.approx(100.0)


def test_benchmark_rejects_a_missing_reference(protocol):
    with pytest.raises(protocol.ProtocolError, match="reference"):
        protocol.candidate_benchmark(
            y_true=[0, 1], candidate_predictions={"something_else": [0, 1]}
        )


def test_complementarity_partitions_the_test_set(protocol):
    y = np.array([0, 1, 2, 3, 4, 5])
    sentinel = np.array([0, 1, 9, 9, 4, 9])       # right on 0,1,4
    alpha = np.array([0, 9, 2, 9, 9, 9])          # right on 0,2
    out = protocol.complementarity(y_true=y, sentinel_pred=sentinel, alpha_pred=alpha)

    # both right: index 0.  rescuable: index 2.  at risk: 1 and 4.  neither: 3, 5.
    assert out["both_right_percent"] == pytest.approx(100 / 6)
    assert out["rescuable_percent"] == pytest.approx(100 / 6)
    assert out["at_risk_percent"] == pytest.approx(200 / 6)
    assert out["neither_right_percent"] == pytest.approx(200 / 6)
    total = (
        out["both_right_percent"] + out["rescuable_percent"]
        + out["at_risk_percent"] + out["neither_right_percent"]
    )
    assert total == pytest.approx(100.0)


def test_oracle_is_right_wherever_either_expert_is(protocol):
    y = np.array([0, 1, 2, 3])
    sentinel = np.array([0, 9, 9, 9])
    alpha = np.array([9, 1, 2, 9])
    out = protocol.complementarity(y_true=y, sentinel_pred=sentinel, alpha_pred=alpha)
    # Three of four are reachable; only index 3 is beyond any selector.
    assert 0.0 < out["oracle_macro_f1"] < 1.0


def test_recalibration_is_separated_from_alphaearth_rescues(protocol):
    """A fix where AlphaEarth was also wrong is not AlphaEarth information."""

    y = np.array([0, 1, 2, 3])
    sentinel = np.array([9, 9, 2, 3])   # wrong on 0 and 1
    alpha = np.array([0, 9, 9, 9])      # right only on 0
    # The fusion fixes both Sentinel errors, but only the first is one that
    # AlphaEarth could have supplied.
    fused = np.array([0, 1, 2, 3])

    out = protocol.complementarity(
        y_true=y, sentinel_pred=sentinel, alpha_pred=alpha,
        fused_pred={"stacker": fused},
    )
    assert out["stacker_fixed_percent"] == pytest.approx(50.0)       # 2 of 4
    assert out["stacker_rescued_percent"] == pytest.approx(25.0)     # 1 of 4
    assert out["stacker_recalibration_percent"] == pytest.approx(25.0)
    assert out["stacker_recalibration_share_of_fixes_percent"] == pytest.approx(50.0)
    # Rescuable mass is index 0 alone, and the fusion took all of it.
    assert out["stacker_share_of_ceiling_percent"] == pytest.approx(100.0)


def test_pure_alphaearth_rescue_reports_no_recalibration(protocol):
    y = np.array([0, 1, 2, 3])
    sentinel = np.array([9, 1, 2, 3])
    alpha = np.array([0, 9, 9, 9])
    out = protocol.complementarity(
        y_true=y, sentinel_pred=sentinel, alpha_pred=alpha,
        fused_pred={"stacker": y.copy()},
    )
    assert out["stacker_recalibration_percent"] == pytest.approx(0.0)
    assert out["stacker_rescued_percent"] == out["stacker_fixed_percent"]


def test_harm_counts_only_losses_on_safe_parcels(protocol):
    y = np.array([0, 1, 2, 3])
    sentinel = y.copy()                 # right everywhere
    alpha = np.array([9, 9, 9, 9])      # wrong everywhere: all four are at risk
    fused = np.array([0, 1, 9, 9])      # loses two of them
    out = protocol.complementarity(
        y_true=y, sentinel_pred=sentinel, alpha_pred=alpha,
        fused_pred={"late_fusion": fused},
    )
    assert out["at_risk_percent"] == pytest.approx(100.0)
    assert out["late_fusion_harmed_percent"] == pytest.approx(50.0)
    assert out["rescuable_percent"] == pytest.approx(0.0)
    assert np.isnan(out["late_fusion_share_of_ceiling_percent"])


def test_complementarity_rejects_mismatched_lengths(protocol):
    with pytest.raises(protocol.ProtocolError, match="different lengths"):
        protocol.complementarity(
            y_true=[0, 1], sentinel_pred=[0], alpha_pred=[0, 1]
        )
