from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from e07_dynamic_ensembler import (  # noqa: E402
    apply_feature_expert_dropout,
    apply_expert_dropout,
    expected_calibration_error,
    mix_probabilities,
    multiclass_brier_score,
    oracle_complementarity,
    feature_dropout_groups,
    routing_accuracy,
)


def test_mix_probability_endpoints_and_normalization():
    sentinel = np.array([[0.8, 0.2], [0.1, 0.9]], dtype=np.float64)
    alpha = np.array([[0.3, 0.7], [0.6, 0.4]], dtype=np.float64)

    only_sentinel = mix_probabilities(sentinel, alpha, np.zeros(2))
    only_alpha = mix_probabilities(sentinel, alpha, np.ones(2))
    middle = mix_probabilities(sentinel, alpha, np.full(2, 0.25))

    np.testing.assert_allclose(only_sentinel, sentinel)
    np.testing.assert_allclose(only_alpha, alpha)
    np.testing.assert_allclose(middle.sum(axis=1), 1.0)
    np.testing.assert_allclose(
        middle,
        0.75 * sentinel + 0.25 * alpha,
    )


def test_expert_dropout_never_removes_both_experts():
    generator = torch.Generator().manual_seed(11)
    sent_mask, alpha_mask = apply_expert_dropout(
        batch_size=10_000,
        dropout_probability=0.9,
        device=torch.device("cpu"),
        generator=generator,
    )

    assert torch.all((sent_mask + alpha_mask) >= 1)
    assert torch.any(sent_mask == 0)
    assert torch.any(alpha_mask == 0)


def test_feature_dropout_neutralizes_missing_expert_and_joint_features():
    columns = [
        "sent_prob_0",
        "alpha_prob_0",
        "prob_diff_0",
        "sent_conf",
        "alpha_conf",
        "log1p_parcel_pixels",
    ]
    features = torch.ones((2, len(columns)))
    sentinel_mask = torch.tensor([[0.0], [1.0]])
    alpha_mask = torch.tensor([[1.0], [0.0]])
    output = apply_feature_expert_dropout(
        features,
        sentinel_mask,
        alpha_mask,
        feature_dropout_groups(columns),
    )

    np.testing.assert_allclose(
        output.numpy(),
        np.array(
            [
                [0, 1, 0, 0, 1, 1],
                [1, 0, 0, 1, 0, 1],
            ],
            dtype=np.float32,
        ),
    )


def test_oracle_complementarity_partitions_all_samples():
    y = np.array([0, 0, 1, 1, 2, 2])
    sentinel_pred = np.array([0, 1, 1, 0, 2, 1])
    alpha_pred = np.array([0, 0, 2, 1, 0, 1])

    result = oracle_complementarity(y, sentinel_pred, alpha_pred)

    assert result["both_correct"] == 1
    assert result["sentinel_only"] == 2
    assert result["alpha_only"] == 2
    assert result["neither_correct"] == 1
    assert sum(result.values()) == len(y)


def test_routing_accuracy_when_exactly_one_expert_is_correct():
    y = np.array([0, 1, 2, 0])
    sentinel_pred = np.array([0, 0, 2, 1])
    alpha_pred = np.array([1, 1, 0, 0])
    alpha_weight = np.array([0.1, 0.9, 0.2, 0.8])

    result = routing_accuracy(
        y,
        sentinel_pred,
        alpha_pred,
        alpha_weight,
        threshold=0.5,
    )

    assert result["n_routable"] == 4
    assert result["n_routed_correctly"] == 4
    assert result["routing_accuracy"] == 1.0


def test_perfect_probabilities_have_zero_brier_and_ece():
    y = np.array([0, 1, 2, 1])
    probs = np.eye(3)[y]

    assert multiclass_brier_score(y, probs) == 0.0
    assert expected_calibration_error(y, probs, n_bins=10)[0] == 0.0
