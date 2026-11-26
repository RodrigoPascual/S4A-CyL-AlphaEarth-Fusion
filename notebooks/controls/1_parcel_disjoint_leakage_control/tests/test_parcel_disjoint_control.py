from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / "parcel_disjoint_control.py"


def load_module():
    spec = importlib.util.spec_from_file_location("parcel_disjoint_control", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tiny_frame() -> pd.DataFrame:
    rows = []
    for parcel_id in range(30):
        for year in (2020, 2021):
            rows.append(
                {
                    "parcel_id": parcel_id,
                    "year": year,
                    "crop_id": parcel_id % 3,
                    "source_split": ("train", "val", "test")[parcel_id % 3],
                }
            )
    return pd.DataFrame(rows)


def test_project_root_discovery_and_portable_paths(tmp_path: Path):
    mod = load_module()
    root = tmp_path / "project"
    notebook_dir = root / "notebooks" / "controls" / "1_parcel_disjoint_leakage_control"
    (root / "data").mkdir(parents=True)
    (root / "scripts").mkdir()
    notebook_dir.mkdir(parents=True)

    assert mod.find_project_root(notebook_dir) == root
    cfg = mod.ExperimentConfig.from_notebook_dir(notebook_dir)
    assert cfg.data_root == root / "data" / "02_processed_v3_clean_taxonomy"
    assert cfg.artifact_root == notebook_dir / "artifacts"
    assert not cfg.data_root.is_absolute() or str(cfg.data_root).startswith(str(root))


def test_group_partition_is_reproducible_and_parcel_disjoint():
    mod = load_module()
    frame = tiny_frame()
    first = mod.group_partition(frame, fractions=(0.6, 0.2, 0.2), seed=42)
    second = mod.group_partition(frame, fractions=(0.6, 0.2, 0.2), seed=42)

    pd.testing.assert_frame_equal(first, second)
    assert set(first["split"]) == {"train", "val", "test"}
    mod.assert_parcel_disjoint(first)
    assert first.groupby("parcel_id")["split"].nunique().max() == 1


def test_fixed_test_partition_purges_test_ids_from_development():
    mod = load_module()
    development = tiny_frame().query("source_split != 'test'").copy()
    fixed_test = tiny_frame().query("source_split == 'test'").copy()

    # Introduce a physical-parcel recurrence across dev and test.
    recurring = fixed_test.iloc[[0]].copy()
    recurring["source_split"] = "train"
    development = pd.concat([development, recurring], ignore_index=True)

    manifest, audit = mod.partition_with_fixed_test(
        development=development,
        fixed_test=fixed_test,
        seed=42,
        train_fraction_within_dev=0.75,
    )

    mod.assert_parcel_disjoint(manifest)
    assert audit["purged_development_rows"] == 1
    assert audit["purged_development_parcels"] == 1
    test_ids = set(manifest.loc[manifest["split"] == "test", "parcel_id"])
    dev_ids = set(manifest.loc[manifest["split"] != "test", "parcel_id"])
    assert test_ids.isdisjoint(dev_ids)


def test_overlap_audit_distinguishes_record_and_physical_identity():
    mod = load_module()
    frame = pd.DataFrame(
        {
            "parcel_id": [1, 1, 2, 3],
            "year": [2020, 2021, 2020, 2020],
            "split": ["train", "test", "train", "test"],
        }
    )
    audit = mod.split_overlap_audit(frame)
    pair = audit.query("split_a == 'train' and split_b == 'test'").iloc[0]

    assert pair["parcel_overlap"] == 1
    assert pair["parcel_year_overlap"] == 0


def test_cluster_bootstrap_is_paired_and_reproducible():
    mod = load_module()
    rng = np.random.default_rng(7)
    n = 120
    frame = pd.DataFrame(
        {
            "parcel_id": np.repeat(np.arange(40), 3),
            "y_true": rng.integers(0, 3, size=n),
        }
    )
    frame["pred_reference"] = frame["y_true"]
    frame["pred_candidate"] = rng.integers(0, 3, size=n)

    first = mod.paired_cluster_bootstrap(
        frame,
        reference_col="pred_reference",
        candidate_col="pred_candidate",
        metric="macro_f1",
        n_bootstrap=40,
        seed=42,
    )
    second = mod.paired_cluster_bootstrap(
        frame,
        reference_col="pred_reference",
        candidate_col="pred_candidate",
        metric="macro_f1",
        n_bootstrap=40,
        seed=42,
    )

    assert first == second
    assert first["estimate"] < 0
    assert first["n_clusters"] == 40
    assert first["n_bootstrap"] == 40


def test_true_label_alignment_rejects_row_order_mismatch():
    mod = load_module()
    metadata = pd.DataFrame({"crop_id": [0, 1, 2]})
    predictions = pd.DataFrame({"true_label": [0, 2, 1]})

    with pytest.raises(ValueError, match="alignment"):
        mod.assert_prediction_alignment(metadata, predictions)


def test_true_label_alignment_prefers_model_indices_over_original_crop_codes():
    mod = load_module()
    metadata = pd.DataFrame(
        {
            "crop_id": [110, 150, 438],
            "true_label": [0, 1, 2],
        }
    )
    predictions = pd.DataFrame({"true_label": [0, 1, 2]})

    mod.assert_prediction_alignment(metadata, predictions)


def test_checkpoint_requires_matching_configuration_hash(tmp_path: Path):
    mod = load_module()
    store = mod.CheckpointStore(tmp_path)
    store.complete("audit", "hash-a", {"rows": 10})
    assert store.is_complete("audit", "hash-a")
    assert not store.is_complete("audit", "hash-b")


def test_duplicate_parcel_year_is_rejected():
    mod = load_module()
    frame = pd.DataFrame({"parcel_id": [7, 7], "year": [2023, 2023]})
    with pytest.raises(mod.IntegrityError, match=r"parcel_id \+ year"):
        mod.assert_unique_parcel_year(frame)


def test_haversine_and_adjacent_year_pair_contract():
    mod = load_module()
    assert mod.haversine_m(42.0, -4.0, 42.0, -4.0) == 0.0
    assert 80.0 < mod.haversine_m(42.0, -4.0, 42.0009, -4.0) < 120.0
    frame = pd.DataFrame(
        {"parcel_id": [1, 1, 1, 2, 2], "year": [2020, 2021, 2023, 2022, 2023]}
    )
    pairs = mod.adjacent_year_pairs(frame)
    assert list(pairs[["parcel_id", "year_from", "year_to"]].itertuples(index=False, name=None)) == [
        ("1", 2020, 2021),
        ("2", 2022, 2023),
    ]


def test_manifest_backed_loader_returns_only_selected_records(tmp_path: Path):
    mod = load_module()
    source_paths = {}
    for split, offset in (("train", 0), ("val", 10), ("test", 20)):
        source = pd.DataFrame(
            {
                "parcel_id": [offset + 1, offset + 2],
                "year": [2020, 2021],
                "label": [5, 8],
                "A01_mean_vec_alph": [0.1 + offset, 0.2 + offset],
            }
        )
        path = tmp_path / f"{split}.csv.gz"
        source.to_csv(path, index=False, compression="gzip")
        source_paths[split] = path
    manifest = pd.DataFrame(
        {
            "source_split": ["train", "test"],
            "source_row": [1, 0],
            "parcel_id": ["2", "21"],
            "year": [2021, 2020],
            "crop_id": [8, 5],
            "split": ["train", "train"],
        }
    )

    loaded = mod.load_control_split(
        source_paths,
        manifest,
        control_split="train",
        feature_columns=["A01_mean_vec_alph"],
    )

    assert loaded["parcel_id"].tolist() == ["2", "21"]
    assert loaded["A01_mean_vec_alph"].tolist() == [0.2, 20.1]


def test_late_fusion_weight_is_selected_only_from_validation():
    mod = load_module()
    y_val = np.array([0, 1, 0, 1])
    sent_val = np.array([[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]])
    alpha_val = 1.0 - sent_val
    weight, curve = mod.select_late_weight(sent_val, alpha_val, y_val, grid=[0.0, 0.5, 1.0])

    assert weight == 0.5 or weight == 1.0
    assert set(curve.columns) == {"sentinel_weight", "alphaearth_weight", "validation_macro_f1"}
    assert "test" not in " ".join(curve.columns).lower()


def test_decision_rules_are_predeclared_and_evidence_bounded():
    mod = load_module()
    result = mod.evaluate_decision_rules(
        disjoint_delta=0.012,
        disjoint_ci=(0.004, 0.020),
        current_delta=0.020,
        grapes_delta=-0.001,
        annual_delta=0.011,
        matched_delta=0.013,
        tolerance=0.003,
    )
    assert result["flags"]["robust_complementarity"] is True
    assert result["flags"]["grape_specific_attenuation"] is True
    assert "causal" in " ".join(result["claims_not_supported"]).lower()


def test_notebook_has_stable_cells_and_required_chapters():
    import json

    notebook = MODULE_PATH.parent / "01_parcel_disjoint_leakage_control.ipynb"
    payload = json.loads(notebook.read_text(encoding="utf-8"))
    assert payload["nbformat"] == 4
    assert payload["metadata"]["s4a_stage"] == "post_revision_control"
    assert payload["metadata"]["reviewer_point"] == 1
    assert payload["metadata"]["s4a_retrains_base_experts"] is True
    assert all(cell.get("id") for cell in payload["cells"])
    assert len({cell["id"] for cell in payload["cells"]}) == len(payload["cells"])
    source = "\n".join("".join(cell.get("source", [])) for cell in payload["cells"])
    for chapter in range(1, 19):
        assert f"## {chapter}." in source
    forbidden = ["C:/Users/", "C:\\\\Users\\\\", "/home/"]
    assert not any(value in source for value in forbidden)
