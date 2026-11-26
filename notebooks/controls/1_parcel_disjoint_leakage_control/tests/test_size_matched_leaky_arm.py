"""Tests for arm B, the size-matched leaky comparator, and the decomposition.

Arm B exists so that the difference between the canonical campaign and the
parcel-disjoint control can be attributed.  Its two defining properties are
therefore what these tests pin down: it must be the *same size* as arm C, and it
must keep the leakage channel *open*.  A bug in either direction would not crash
anything downstream -- it would quietly produce a wrong leakage estimate.
"""

from __future__ import annotations

import importlib.util
import json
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


def scenario_data(shared_per_class: int = 4, fresh_per_class: int = 4):
    """A pool in which many development parcels also appear in the 2024 test.

    ``shared`` parcels carry pre-2024 rows and a 2024 test row, which is the real
    recurrence pattern; ``fresh`` parcels exist only in development.  Both are
    generated per class, because the grouped split needs at least two parcel
    groups in every retained class on both sides of the purge.
    """

    classes = (110, 150, 438, 120, 170, 160, 330, 770, 435, 510)
    dev_rows, test_rows = [], []
    for crop in classes:
        for k in range(shared_per_class):
            pid = f"shared_{crop}_{k}"
            dev_rows += [(pid, 2021, crop), (pid, 2023, crop)]
            test_rows.append((pid, 2024, crop))
        for k in range(fresh_per_class):
            pid = f"fresh_{crop}_{k}"
            dev_rows += [(pid, 2021, crop), (pid, 2023, crop)]
        # One test-only parcel per class keeps test coverage independent of the
        # purge, so the class-coverage contract cannot fail for the wrong reason.
        test_rows.append((f"testonly_{crop}", 2024, crop))
    split = len(dev_rows) * 2 // 3
    return (
        frame(dev_rows[:split], "train"),
        frame(dev_rows[split:], "val"),
        frame(test_rows, "test"),
    )


def build_both(protocol, seed=42):
    train, val, test = scenario_data()
    val_fraction = len(val) / (len(train) + len(val))
    disjoint = protocol.build_fixed_test_manifest(
        train, val, test, scenario="S3_Temporal", val_fraction=val_fraction, seed=seed
    )
    leaky, audit = protocol.build_size_matched_leaky_manifest(
        train, val, test, disjoint, scenario="S3_Temporal", seed=seed
    )
    return disjoint, leaky, audit, test


def test_leaky_arm_matches_the_disjoint_development_size(protocol):
    disjoint, leaky, audit, _ = build_both(protocol)
    dev = lambda m: m.loc[m.control_split.isin(["train", "val"])]
    assert len(dev(leaky)) == len(dev(disjoint))
    # Matching is per (year, crop) cell, not only in total.
    cell = lambda m: (
        dev(m).groupby(["year", protocol.TARGET_COL]).size().sort_index()
    )
    pd.testing.assert_series_equal(cell(leaky), cell(disjoint), check_names=False)
    assert audit.shortfall_rows.sum() == 0


def test_leaky_arm_actually_leaks_and_disjoint_arm_does_not(protocol):
    disjoint, leaky, _, _ = build_both(protocol)

    def dev_test_overlap(manifest):
        ids = lambda split: set(
            manifest.loc[manifest.control_split.isin(split), "parcel_id"].astype(str)
        )
        return ids({"train", "val"}) & ids({"test"})

    assert dev_test_overlap(disjoint) == set()
    assert dev_test_overlap(leaky), "arm B must keep the leakage channel open"


def test_leaky_arm_keeps_train_and_val_parcel_disjoint(protocol):
    _, leaky, _, _ = build_both(protocol)
    train_ids = set(leaky.loc[leaky.control_split == "train", "parcel_id"].astype(str))
    val_ids = set(leaky.loc[leaky.control_split == "val", "parcel_id"].astype(str))
    assert not (train_ids & val_ids)


def test_leaky_arm_preserves_the_fixed_test_exactly(protocol):
    disjoint, leaky, _, test = build_both(protocol)
    key = lambda m: m.loc[m.control_split == "test", ["parcel_id", "year", protocol.TARGET_COL]]
    assert protocol.ordered_key_hash(key(leaky)) == protocol.ordered_key_hash(key(disjoint))
    assert protocol.ordered_label_hash(key(leaky)) == protocol.ordered_label_hash(key(disjoint))


def test_leaky_arm_is_deterministic(protocol):
    first, _, _, _ = build_both(protocol, seed=7)
    second, _, _, _ = build_both(protocol, seed=7)
    pd.testing.assert_frame_equal(first, second)


def test_contract_rejects_a_leaky_arm_that_does_not_leak(protocol):
    """A sample that happened to avoid every test parcel is a silent failure."""

    _, leaky, _, _ = build_both(protocol)
    test_ids = set(leaky.loc[leaky.control_split == "test", "parcel_id"].astype(str))
    sanitized = leaky.copy()
    reused = sanitized.control_split.isin(["train", "val"]) & sanitized.parcel_id.astype(
        str
    ).isin(test_ids)
    sanitized.loc[reused, "control_split"] = "excluded"
    with pytest.raises(protocol.ProtocolError, match="closed by the sampling"):
        protocol.assert_manifest_contract(sanitized, allow_test_parcel_reuse=True,
                                          require_test_parcel_reuse=True)


def test_size_match_quality_reports_the_intended_difference(protocol):
    disjoint, leaky, _, _ = build_both(protocol)
    quality = protocol.size_match_quality(disjoint, leaky, scenario="S3_Temporal")
    assert bool(quality.development_rows_match.all())
    by_arm = quality.set_index("arm")
    assert by_arm.loc["parcel_disjoint", "dev_parcels_also_in_test"] == 0
    assert by_arm.loc["size_matched_leaky", "dev_parcels_also_in_test"] > 0


def decomposition_input(original, leaky, disjoint):
    rows = []
    for arm, value in (
        ("original", original),
        ("size_matched_leaky", leaky),
        ("parcel_disjoint", disjoint),
    ):
        rows.append(
            {
                "scenario": "S3_Temporal",
                "model_family": "e05",
                "crop_id": 330,
                "arm": arm,
                "fusion_minus_sentinel_f1": value,
            }
        )
    return pd.DataFrame(rows)


def test_decomposition_separates_size_from_leakage(protocol):
    # Gain falls from 0.043 to 0.031, but 0.008 of that is the smaller training
    # set: only 0.004 is leakage.
    table = protocol.leakage_decomposition(
        decomposition_input(original=0.043, leaky=0.035, disjoint=0.031)
    )
    row = table.iloc[0]
    assert row.size_effect == pytest.approx(-0.008)
    assert row.leakage_effect == pytest.approx(-0.004)
    assert row.naive_two_arm_effect == pytest.approx(-0.012)
    assert row.confounded_share == pytest.approx(2 / 3)


def test_decomposition_flags_a_purely_size_driven_drop(protocol):
    table = protocol.leakage_decomposition(
        decomposition_input(original=0.043, leaky=0.031, disjoint=0.031)
    )
    row = table.iloc[0]
    assert row.leakage_effect == pytest.approx(0.0)
    assert row.confounded_share == pytest.approx(1.0)


def test_decomposition_requires_all_three_arms(protocol):
    table = decomposition_input(0.04, 0.03, 0.02)
    with pytest.raises(protocol.ProtocolError, match="all three arms"):
        protocol.leakage_decomposition(table[table.arm != "size_matched_leaky"])


def test_decomposition_rejects_unpaired_keys(protocol):
    table = decomposition_input(0.04, 0.03, 0.02)
    extra = table.iloc[[0]].copy()
    extra["crop_id"] = 110
    with pytest.raises(protocol.ProtocolError, match="not paired"):
        protocol.leakage_decomposition(pd.concat([table, extra], ignore_index=True))


def test_a_protocol_without_recurrence_is_reported_not_rejected(protocol):
    """No parcel shared between development and test is a result, not a fault.

    S2 Spatial is close to this in the real data: holding out whole tiles makes
    the protocol nearly parcel-disjoint already. If the builder refused such a
    scenario, the experiment would abort on exactly the protocol whose answer to
    the reviewer is "there was no leakage here to begin with".
    """

    classes = (110, 150, 438, 120, 170, 160, 330, 770, 435, 510)
    dev_rows, test_rows = [], []
    for crop in classes:
        for k in range(4):
            pid = f"dev_{crop}_{k}"
            dev_rows += [(pid, 2021, crop), (pid, 2023, crop)]
        for k in range(2):
            # Disjoint identifiers: these parcels never appear in development.
            test_rows.append((f"testonly_{crop}_{k}", 2024, crop))
    split = len(dev_rows) * 2 // 3
    train = frame(dev_rows[:split], "train")
    val = frame(dev_rows[split:], "val")
    test = frame(test_rows, "test")

    val_fraction = len(val) / (len(train) + len(val))
    disjoint = protocol.build_fixed_test_manifest(
        train, val, test, scenario="S3_Temporal", val_fraction=val_fraction, seed=42
    )
    leaky, audit = protocol.build_size_matched_leaky_manifest(
        train, val, test, disjoint, scenario="S3_Temporal", seed=42
    )

    assert (audit.leakage_channel == "absent_in_source").all()
    assert (audit.pool_recurrent_parcels == 0).all()
    assert leaky.leakage_channel.iloc[0] == "absent_in_source"

    # With no recurrence to exploit, the two arms hold the same development rows.
    dev = lambda m: m.loc[m.control_split.isin(["train", "val"])]
    assert len(dev(leaky)) == len(dev(disjoint))


def test_recurrent_source_still_records_an_open_channel(protocol):
    _, leaky, audit, _ = build_both(protocol)
    assert (audit.leakage_channel == "open").all()
    assert (audit.pool_recurrent_parcels > 0).all()
    assert leaky.leakage_channel.iloc[0] == "open"


def test_size_matching_covers_classes_outside_the_retained_ten(protocol):
    """The real v3 splits carry crops beyond the locked top ten.

    Arm C assigns train/val to every development row, those classes included.
    If arm B matched only the retained ten it would end up with a smaller and
    differently composed development set, and the arms would stop being a
    controlled comparison. This is exactly what the first full-data preflight
    caught, and the synthetic fixtures had missed because they used only
    retained classes.
    """

    classes = (110, 150, 438, 120, 170, 160, 330, 770, 435, 510)
    outside = (999, 888)          # present in development, never in the top ten
    dev_rows, test_rows = [], []
    for crop in classes:
        for k in range(4):
            pid = f"shared_{crop}_{k}"
            dev_rows += [(pid, 2021, crop), (pid, 2023, crop)]
            test_rows.append((pid, 2024, crop))
        for k in range(4):
            pid = f"fresh_{crop}_{k}"
            dev_rows += [(pid, 2021, crop), (pid, 2023, crop)]
        test_rows.append((f"testonly_{crop}", 2024, crop))
    for crop in outside:
        for k in range(3):
            pid = f"other_{crop}_{k}"
            dev_rows += [(pid, 2021, crop), (pid, 2023, crop)]

    split = len(dev_rows) * 2 // 3
    train = frame(dev_rows[:split], "train")
    val = frame(dev_rows[split:], "val")
    test = frame(test_rows, "test")

    val_fraction = len(val) / (len(train) + len(val))
    disjoint = protocol.build_fixed_test_manifest(
        train, val, test, scenario="S3_Temporal", val_fraction=val_fraction, seed=42
    )
    leaky, audit = protocol.build_size_matched_leaky_manifest(
        train, val, test, disjoint, scenario="S3_Temporal", seed=42
    )

    dev = lambda m: m.loc[m.control_split.isin(["train", "val"])]
    assert len(dev(leaky)) == len(dev(disjoint))
    assert audit.shortfall_rows.sum() == 0

    # The out-of-scope classes must survive in both arms, in equal numbers.
    for crop in outside:
        assert (dev(leaky)[protocol.TARGET_COL] == crop).sum() ==                (dev(disjoint)[protocol.TARGET_COL] == crop).sum() > 0

    quality = protocol.size_match_quality(disjoint, leaky, scenario="S3_Temporal")
    assert bool(quality.development_rows_match.all())


def test_materialization_survives_a_manifest_round_tripped_through_csv(protocol, tmp_path):
    """The notebook writes the manifest, then reads it back before materializing.

    That round trip is where the first full-data run failed: `pd.read_csv`
    infers a numeric `parcel_id`, the source chunks are normalized to strings,
    the join matches nothing and the split comes out empty. The in-memory path
    the other tests exercise never sees it, so this reproduces the notebook's
    actual sequence -- manifest to disk, manifest back from disk, materialize.
    """

    train, val, test = scenario_data()
    val_fraction = len(val) / (len(train) + len(val))
    manifest = protocol.build_fixed_test_manifest(
        train, val, test, scenario="S3_Temporal", val_fraction=val_fraction, seed=42
    )

    # Purely numeric identifiers, as in the real data, so read_csv infers int64.
    remap = {pid: str(1_000_000 + i)
             for i, pid in enumerate(sorted(set(manifest.parcel_id.astype(str))))}
    for frame_ in (train, val, test):
        frame_["parcel_id"] = frame_["parcel_id"].astype(str).map(remap)
    manifest = protocol.build_fixed_test_manifest(
        train, val, test, scenario="S3_Temporal", val_fraction=val_fraction, seed=42
    )

    source = tmp_path / "source"
    source.mkdir()
    feature_columns = {f"f{i:03d}_vec_sent": 0.0 for i in range(4)}
    source_paths = {}
    for split, frame_ in (("train", train), ("val", val), ("test", test)):
        path = source / f"{split}_fused_clean.csv.gz"
        frame_.assign(**feature_columns).to_csv(path, index=False, compression="gzip")
        source_paths[split] = path

    manifest_path = tmp_path / "manifest.csv.gz"
    manifest.to_csv(manifest_path, index=False, compression="gzip")
    reloaded = pd.read_csv(manifest_path)
    # The inference that broke it: the identifiers are no longer strings.
    assert reloaded["parcel_id"].dtype != object

    outputs = protocol.materialize_control_splits(
        source_paths, reloaded, tmp_path / "prepared"
    )

    written = {split: pd.read_csv(path) for split, path in outputs.items()}
    for split in ("train", "val"):
        assert len(written[split]) > 0, f"{split} came out empty"
    expected = manifest.control_split.value_counts()
    assert len(written["train"]) == expected["train"]
    assert len(written["val"]) == expected["val"]
    # The test split is copied verbatim, so it must match the source exactly.
    assert len(written["test"]) == len(test)


def test_materialization_accepts_the_leaky_arm_manifest(protocol, tmp_path):
    """Arm B reuses test parcels by design; the default contract rejects that."""

    train, val, test = scenario_data()
    val_fraction = len(val) / (len(train) + len(val))
    disjoint = protocol.build_fixed_test_manifest(
        train, val, test, scenario="S3_Temporal", val_fraction=val_fraction, seed=42
    )
    leaky, _ = protocol.build_size_matched_leaky_manifest(
        train, val, test, disjoint, scenario="S3_Temporal", seed=42
    )

    source = tmp_path / "source"
    source.mkdir()
    feature_columns = {f"f{i:03d}_vec_sent": 0.0 for i in range(4)}
    source_paths = {}
    for split, frame_ in (("train", train), ("val", val), ("test", test)):
        path = source / f"{split}_fused_clean.csv.gz"
        frame_.assign(**feature_columns).to_csv(path, index=False, compression="gzip")
        source_paths[split] = path

    with pytest.raises(protocol.ProtocolError, match="overlap"):
        protocol.materialize_control_splits(source_paths, leaky, tmp_path / "wrong")

    outputs = protocol.materialize_control_splits(
        source_paths, leaky, tmp_path / "right", allow_test_parcel_reuse=True
    )
    assert len(pd.read_csv(outputs["train"])) > 0


def _materialize_fixture(protocol, tmp_path):
    train, val, test = scenario_data()
    val_fraction = len(val) / (len(train) + len(val))
    manifest = protocol.build_fixed_test_manifest(
        train, val, test, scenario="S3_Temporal", val_fraction=val_fraction, seed=42
    )
    source = tmp_path / "source"
    source.mkdir()
    features = {f"f{i:03d}_vec_sent": 0.0 for i in range(4)}
    paths = {}
    for split, frame_ in (("train", train), ("val", val), ("test", test)):
        path = source / f"{split}_fused_clean.csv.gz"
        frame_.assign(**features).to_csv(path, index=False, compression="gzip")
        paths[split] = path
    return paths, manifest


def test_materialization_is_resumable_after_an_interruption(protocol, tmp_path):
    """Every interruption so far left partial files; a restart must not trust them."""

    paths, manifest = _materialize_fixture(protocol, tmp_path)
    destination = tmp_path / "prepared"

    assert not protocol.materialization_is_complete(destination)
    protocol.materialize_control_splits(paths, manifest, destination)
    assert protocol.materialization_is_complete(destination)

    # A truncated output, as an interrupted write leaves behind, must not pass.
    with open(destination / "train_fused_clean.csv.gz", "wb") as handle:
        handle.write(b"\x1f\x8b")
    assert not protocol.materialization_is_complete(destination)

    # Nor must a receipt from a different protocol version.
    protocol.materialize_control_splits(paths, manifest, destination)
    receipt = destination / "MATERIALIZED.json"
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    payload["protocol_version"] = "something-else"
    receipt.write_text(json.dumps(payload), encoding="utf-8")
    assert not protocol.materialization_is_complete(destination)


def test_lower_compression_level_still_round_trips(protocol, tmp_path):
    paths, manifest = _materialize_fixture(protocol, tmp_path)
    fast = protocol.materialize_control_splits(
        paths, manifest, tmp_path / "fast", compresslevel=1)
    slow = protocol.materialize_control_splits(
        paths, manifest, tmp_path / "slow", compresslevel=9)
    for split in ("train", "val"):
        pd.testing.assert_frame_equal(
            pd.read_csv(fast[split]), pd.read_csv(slow[split])
        )


def test_metadata_cache_avoids_a_second_decompression(protocol, tmp_path):
    """The preflight preamble is the cost of every restart on this machine.

    Reading a few identifier columns out of a .csv.gz still decompresses the
    whole file, so the cache is what turns a 52-minute resume into a short one.
    It must return the same frame and must invalidate itself when the source
    changes, or a manifest could be built from data that no longer exists.
    """

    import time

    source = tmp_path / "train_fused_clean.csv.gz"
    frame_ = frame([(f"p{i}", 2021, 110) for i in range(500)], "train")
    frame_.assign(**{f"f{i:03d}_vec_sent": 0.0 for i in range(60)}).to_csv(
        source, index=False, compression="gzip")
    cache = tmp_path / "cache"

    cold = protocol.load_split_metadata(source, "train", cache_dir=cache)
    written = list(cache.glob("*.pkl"))
    assert len(written) == 1, "the cold read should leave exactly one entry"

    warm = protocol.load_split_metadata(source, "train", cache_dir=cache)
    pd.testing.assert_frame_equal(cold, warm)

    # Uncached reads must still work and agree.
    pd.testing.assert_frame_equal(
        cold, protocol.load_split_metadata(source, "train"))

    # A regenerated source invalidates its own entry: same path, new mtime.
    time.sleep(0.01)
    frame_.assign(**{f"f{i:03d}_vec_sent": 1.0 for i in range(60)}).to_csv(
        source, index=False, compression="gzip")
    protocol.load_split_metadata(source, "train", cache_dir=cache)
    assert len(list(cache.glob("*.pkl"))) == 2, (
        "a changed source must produce a new entry rather than reuse the old one"
    )


def test_metadata_cache_survives_a_corrupt_entry(protocol, tmp_path):
    """A reboot mid-write must not poison the cache for every later run."""

    source = tmp_path / "val_fused_clean.csv.gz"
    frame([(f"p{i}", 2021, 150) for i in range(80)], "val").to_csv(
        source, index=False, compression="gzip")
    cache = tmp_path / "cache"

    expected = protocol.load_split_metadata(source, "val", cache_dir=cache)
    entry = next(cache.glob("*.pkl"))
    entry.write_bytes(b"not a pickle")

    recovered = protocol.load_split_metadata(source, "val", cache_dir=cache)
    pd.testing.assert_frame_equal(expected, recovered)
