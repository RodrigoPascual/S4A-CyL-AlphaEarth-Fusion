from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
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


def frame(rows, split):
    result = pd.DataFrame(rows, columns=["parcel_id", "year", "label_original_meta_sent"])
    result["source_split"] = split
    result["source_row"] = np.arange(len(result), dtype=np.int64)
    return result


def test_scientific_constants_match_executed_e05(protocol):
    assert protocol.TARGET_COL == "label_original_meta_sent"
    assert protocol.SENTINEL_FEATURE_COUNT == 312
    assert protocol.ALPHA_FEATURE_COUNT == 128
    assert protocol.CLASS_ORDER["S1_Regional"] == (
        110, 150, 438, 120, 170, 160, 330, 770, 435, 510
    )
    assert protocol.CLASS_ORDER["S2_Spatial"] == (
        110, 150, 438, 120, 170, 160, 330, 435, 770, 510
    )
    assert protocol.CLASS_ORDER["S3_Temporal"] == protocol.CLASS_ORDER["S1_Regional"]
    assert protocol.CROP_DURATION[330] == "permanent"
    assert all(
        protocol.CROP_DURATION[crop] in {"annual", "permanent"}
        for crop in set().union(*map(set, protocol.CLASS_ORDER.values()))
    )


def test_fixed_test_manifest_is_deterministic_disjoint_and_preserves_test_order(protocol):
    train = frame(
        [("p1", 2020, 110), ("p1", 2021, 110), ("p2", 2020, 150),
         ("p3", 2020, 110), ("p4", 2020, 150), ("seen", 2021, 330)],
        "train",
    )
    val = frame(
        [("p5", 2021, 110), ("p6", 2021, 150), ("seen", 2022, 330)],
        "val",
    )
    test = frame(
        [("t2", 2024, 150), ("seen", 2024, 330), ("t1", 2024, 110)],
        "test",
    )

    first = protocol.build_fixed_test_manifest(
        train, val, test, scenario="S3_Temporal", val_fraction=0.4, seed=42
    )
    second = protocol.build_fixed_test_manifest(
        train, val, test, scenario="S3_Temporal", val_fraction=0.4, seed=42
    )
    pd.testing.assert_frame_equal(first, second)

    protocol.assert_manifest_contract(first, fixed_test=test)
    included = first[first["control_split"] != "excluded"]
    split_ids = {
        split: set(included.loc[included.control_split == split, "parcel_id"])
        for split in ("train", "val", "test")
    }
    assert not split_ids["train"] & split_ids["val"]
    assert not split_ids["train"] & split_ids["test"]
    assert not split_ids["val"] & split_ids["test"]
    assert first.query("control_split == 'test'")["parcel_id"].tolist() == ["t2", "seen", "t1"]
    assert first.query("control_split == 'test'")["year"].eq(2024).all()

    excluded = first.query("control_split == 'excluded'")
    assert set(excluded["parcel_id"]) == {"seen"}
    assert set(excluded["exclusion_reason"]) == {"parcel_present_in_fixed_test"}


def test_duplicate_parcel_year_is_rejected(protocol):
    train = frame([("p1", 2020, 110), ("p1", 2020, 110)], "train")
    val = frame([("p2", 2020, 110)], "val")
    test = frame([("p3", 2024, 110)], "test")
    with pytest.raises(protocol.ProtocolError, match=r"parcel_id \+ year"):
        protocol.build_fixed_test_manifest(
            train, val, test, scenario="S3_Temporal", val_fraction=0.5, seed=42
        )


def test_singleton_class_outside_e05_top10_does_not_block_manifest(protocol):
    train = frame(
        [("a", 2020, 110), ("b", 2020, 110), ("rare", 2020, 9999)],
        "train",
    )
    val = frame([("c", 2021, 110), ("d", 2021, 110)], "val")
    test = frame([("t", 2024, 110)], "test")
    manifest = protocol.build_fixed_test_manifest(
        train, val, test, scenario="S3_Temporal", val_fraction=0.5, seed=42
    )
    rare = manifest.query("parcel_id == 'rare'")
    assert rare["control_split"].item() in {"train", "val"}
    protocol.assert_manifest_contract(manifest, fixed_test=test)


def test_grouped_meta_split_has_no_parcel_overlap_and_class_coverage(protocol):
    context = pd.DataFrame(
        {
            "parcel_id": ["a", "a", "b", "b", "c", "c", "d", "d"],
            "year": [2020, 2021] * 4,
        }
    )
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    fit, select = protocol.grouped_meta_split_indices(
        context, labels, select_size=0.5, seed=42
    )
    assert set(context.iloc[fit].parcel_id).isdisjoint(set(context.iloc[select].parcel_id))
    assert set(labels[fit]) == {0, 1}
    assert set(labels[select]) == {0, 1}
    fit2, select2 = protocol.grouped_meta_split_indices(
        context, labels, select_size=0.5, seed=42
    )
    np.testing.assert_array_equal(fit, fit2)
    np.testing.assert_array_equal(select, select2)


def test_ordered_hashes_change_with_order_or_labels(protocol):
    original = pd.DataFrame(
        {
            "parcel_id": ["a", "b"],
            "year": [2024, 2024],
            "label_original_meta_sent": [110, 150],
        }
    )
    swapped = original.iloc[::-1].reset_index(drop=True)
    relabelled = original.assign(label_original_meta_sent=[150, 110])
    assert protocol.ordered_key_hash(original) != protocol.ordered_key_hash(swapped)
    assert protocol.ordered_label_hash(original) != protocol.ordered_label_hash(swapped)
    assert protocol.ordered_label_hash(original) != protocol.ordered_label_hash(relabelled)


def test_materialization_writes_e05_compatible_files(protocol, tmp_path):
    source_dir = tmp_path / "source"
    destination = tmp_path / "prepared"
    source_dir.mkdir()

    train = frame(
        [("a", 2020, 110), ("c", 2020, 110), ("d", 2020, 150), ("x", 2020, 330)],
        "train",
    )
    val = frame(
        [("b", 2021, 150), ("e", 2021, 150), ("f", 2021, 110), ("x", 2021, 330)],
        "val",
    )
    test = frame([("x", 2024, 330), ("t", 2024, 110)], "test")
    for split, data in {"train": train, "val": val, "test": test}.items():
        data.assign(feature=np.arange(len(data))).drop(columns=["source_split", "source_row"]).to_csv(
            source_dir / f"{split}_fused_clean.csv.gz", index=False, compression="gzip"
        )

    manifest = protocol.build_fixed_test_manifest(
        train, val, test, scenario="S3_Temporal", val_fraction=0.5, seed=7
    )
    outputs = protocol.materialize_control_splits(
        {split: source_dir / f"{split}_fused_clean.csv.gz" for split in ("train", "val", "test")},
        manifest,
        destination,
    )

    assert set(outputs) == {"train", "val", "test"}
    prepared_test = pd.read_csv(outputs["test"])
    assert prepared_test["parcel_id"].tolist() == ["x", "t"]
    prepared_train = pd.read_csv(outputs["train"])
    prepared_val = pd.read_csv(outputs["val"])
    assert "x" not in set(prepared_train.parcel_id) | set(prepared_val.parcel_id)
    assert set(prepared_train.parcel_id).isdisjoint(set(prepared_val.parcel_id))


def test_crop_duration_tables_preserve_missing_classes(protocol):
    rows = protocol.per_crop_gain_table(
        y_true=np.array([0, 0, 1, 1]),
        sentinel_pred=np.array([0, 1, 1, 0]),
        fusion_pred=np.array([0, 0, 1, 1]),
        class_order=(110, 330, 510),
    )
    assert rows["crop_id"].tolist() == [110, 330, 510]
    assert rows.loc[rows.crop_id == 330, "duration_group"].item() == "permanent"
    assert rows.loc[rows.crop_id == 330, "fusion_minus_sentinel_f1"].item() > 0
    assert np.isnan(rows.loc[rows.crop_id == 510, "sentinel_f1"].item())
    grouped = protocol.duration_group_summary(rows)
    assert set(grouped.duration_group) == {"annual", "permanent"}
