import csv
import gzip
from pathlib import Path

import pytest

from scripts.canonical_campaign_core import (
    CampaignIntegrityError,
    archive_experiment_tree,
    create_campaign_state,
    preflight_dataset,
)
from scripts.canonical_campaign_manifest import AMBIGUOUS_CLASS_IDS, EXPECTED_CLASS_IDS


SCENARIO_DIRS = (
    "Escenario_1_Regional",
    "Escenario_2_Spatial",
    "Escenario_3_Temporal",
)
SPLITS = ("train", "val", "test")


def _header():
    alpha_mean = [f"A{i:02d}_mean_vec_alph" for i in range(1, 65)]
    alpha_std = [f"A{i:02d}_std_vec_alph" for i in range(1, 65)]
    sentinel_mean = [f"B02_{month:02d}_mean_vec_sent" for month in range(1, 13)]
    sentinel_std = [f"B02_{month:02d}_std_vec_sent" for month in range(1, 13)]
    return [
        "parcel_id",
        "year",
        "label_original_meta_sent",
        *alpha_mean,
        *alpha_std,
        *sentinel_mean,
        *sentinel_std,
    ]


def _write_dataset(root: Path, *, duplicate_across_splits=False, extra_class=None):
    data_root = root / "data" / "02_processed_v3_clean_taxonomy"
    header = _header()
    for scenario_index, scenario in enumerate(SCENARIO_DIRS):
        scenario_root = data_root / scenario
        scenario_root.mkdir(parents=True, exist_ok=True)
        for split_index, split in enumerate(SPLITS):
            path = scenario_root / f"{split}_fused_clean.csv.gz"
            with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(header)
                classes = list(EXPECTED_CLASS_IDS) * 2
                if extra_class is not None and scenario_index == 0 and split_index == 0:
                    classes.append(extra_class)
                for row_index, class_id in enumerate(classes):
                    parcel = scenario_index * 100000 + split_index * 1000 + row_index
                    if duplicate_across_splits and scenario_index == 0 and row_index == 0:
                        parcel = 999
                    values = [parcel, 2020 + scenario_index, class_id]
                    values.extend([0.1] * (len(header) - 3))
                    writer.writerow(values)
    return data_root


def test_archive_moves_whole_experiment_tree_once(tmp_path):
    experiments = tmp_path / "output" / "experiments"
    legacy_file = experiments / "legacy" / "result.csv"
    legacy_file.parent.mkdir(parents=True)
    legacy_file.write_text("x\n1\n", encoding="utf-8")
    state = create_campaign_state(tmp_path, "canonical_test", ())

    archive_experiment_tree(tmp_path, state)

    archived = (
        tmp_path
        / "output"
        / "archive"
        / "pre_canonical_test"
        / "experiments"
        / "legacy"
        / "result.csv"
    )
    assert archived.exists()
    assert experiments.is_dir()
    assert list(experiments.iterdir()) == []

    archive_experiment_tree(tmp_path, state)
    assert archived.exists()


def test_preflight_accepts_expected_clean_taxonomy(tmp_path):
    _write_dataset(tmp_path)
    manifest = preflight_dataset(tmp_path, EXPECTED_CLASS_IDS)
    assert len(manifest["files"]) == 9
    assert manifest["class_ids"] == list(EXPECTED_CLASS_IDS)
    assert manifest["overlap_counts"] == {
        "S1_Regional": {"train_val": 0, "train_test": 0, "val_test": 0},
        "S2_Spatial": {"train_val": 0, "train_test": 0, "val_test": 0},
        "S3_Temporal": {"train_val": 0, "train_test": 0, "val_test": 0},
    }


def test_preflight_rejects_missing_split(tmp_path):
    data_root = _write_dataset(tmp_path)
    (data_root / "Escenario_3_Temporal" / "test_fused_clean.csv.gz").unlink()
    with pytest.raises(CampaignIntegrityError, match="Missing canonical input"):
        preflight_dataset(tmp_path, EXPECTED_CLASS_IDS)


def test_preflight_accepts_additional_nonambiguous_classes(tmp_path):
    _write_dataset(tmp_path, extra_class=140)
    manifest = preflight_dataset(tmp_path, EXPECTED_CLASS_IDS)
    assert 140 in manifest["observed_class_ids"]


def test_preflight_rejects_ambiguous_class(tmp_path):
    _write_dataset(tmp_path, extra_class=AMBIGUOUS_CLASS_IDS[0])
    with pytest.raises(CampaignIntegrityError, match="Forbidden ambiguous class IDs"):
        preflight_dataset(tmp_path, EXPECTED_CLASS_IDS)


def test_preflight_rejects_parcel_year_overlap(tmp_path):
    _write_dataset(tmp_path, duplicate_across_splits=True)
    with pytest.raises(CampaignIntegrityError, match="parcel_id\\+year overlap"):
        preflight_dataset(tmp_path, EXPECTED_CLASS_IDS)
