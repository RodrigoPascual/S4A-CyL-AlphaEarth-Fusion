"""Auditable split and reporting helpers for the parcel-disjoint control.

This module deliberately contains no model architecture.  The model code comes
from narrow clones of the executed E05/E07 sources; this module owns only the
parcel-disjoint protocol, provenance checks, and post-hoc crop summaries.

Three arms, because two are not enough
--------------------------------------
Purging every test ``parcel_id`` from development does not only remove the
leakage channel: it also removes a large and *scenario-dependent* share of the
training data.  A two-arm comparison therefore changes two things at once and
cannot attribute the difference to leakage.  The design is instead:

``A`` ``original``            the canonical campaign, leakage intact, full development set.
``B`` ``size_matched_leaky``  leakage intact, development subsampled to the row
                              counts of arm ``C`` within every (year, crop) cell.
``C`` ``parcel_disjoint``     leakage removed, development purged of test parcels.

All three share the *same fixed test rows in the same order*, so they are paired
at the observation level.  The decomposition is then

    A - B   effect of training on fewer parcel-years, leakage held constant;
    B - C   effect of removing leakage, training size held constant;   <-- the answer
    A - C   what a two-arm control would have reported, confounding both.

Only ``B - C`` is an estimate of the leakage in question.

A protocol may have no leakage channel at all: if its development pool never
revisits a parcel that appears in test, arm B and arm C coincide and ``B - C``
is zero by construction. That is a finding about the protocol, not a failure,
and the manifests record it as ``leakage_channel = absent_in_source``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support


PROTOCOL_VERSION = "p1-parcel-disjoint-v2"
TARGET_COL = "label_original_meta_sent"
SENTINEL_FEATURE_COUNT = 312
ALPHA_FEATURE_COUNT = 128
SEED = 42

CLASS_ORDER: dict[str, tuple[int, ...]] = {
    "S1_Regional": (110, 150, 438, 120, 170, 160, 330, 770, 435, 510),
    "S2_Spatial": (110, 150, 438, 120, 170, 160, 330, 435, 770, 510),
    "S3_Temporal": (110, 150, 438, 120, 170, 160, 330, 770, 435, 510),
}

CROP_NAMES: dict[int, str] = {
    110: "Wheat",
    120: "Maize",
    150: "Barley",
    160: "Rye",
    170: "Oats",
    330: "Grapes",
    435: "Rapeseed",
    438: "Sunflower",
    510: "Potatoes",
    770: "Peas",
}

# FAOSTAT/ICC-style crop duration at the retained class level.  Grapevines are
# the only permanent crop among the ten E05 classes; all others are annual.
CROP_DURATION: dict[int, str] = {
    crop_id: ("permanent" if crop_id == 330 else "annual")
    for crop_id in set().union(*map(set, CLASS_ORDER.values()))
}


# Arm identifier -> (output suffix, whether test parcels may recur in development).
ARMS: dict[str, tuple[str, bool]] = {
    "original": ("", True),
    "size_matched_leaky": ("size_matched_leaky", True),
    "parcel_disjoint": ("paired_fixed_test", False),
}


class ProtocolError(RuntimeError):
    """Raised when a scientific or reproducibility contract is violated."""


def _normalise_parcel_id(values: pd.Series) -> pd.Series:
    result = values.astype("string").str.strip()
    result = result.str.replace(r"\.0$", "", regex=True)
    if result.isna().any() or (result == "").any():
        raise ProtocolError("parcel_id contains null or empty values")
    return result


def _row_keys(frame: pd.DataFrame) -> pd.Series:
    """The parcel-year identity of each row, as a joinable string.

    A record is a parcel in a year, and every split decision in this protocol is
    taken at that granularity. Joining on `parcel_id` alone is only equivalent
    when whole parcels move together, which holds for arm C and not for arm B.
    """

    return (
        _normalise_parcel_id(frame["parcel_id"])
        + "|"
        + frame["year"].astype(int).astype("string")
    )


def _prepare_metadata(frame: pd.DataFrame, split: str | None = None) -> pd.DataFrame:
    required = {"parcel_id", "year", TARGET_COL}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ProtocolError(f"Missing metadata columns: {missing}")
    result = frame.copy()
    result["parcel_id"] = _normalise_parcel_id(result["parcel_id"])
    result["year"] = pd.to_numeric(result["year"], errors="raise").astype(int)
    result[TARGET_COL] = pd.to_numeric(result[TARGET_COL], errors="raise").astype(int)
    if split is not None:
        result["source_split"] = split
    if "source_split" not in result:
        raise ProtocolError("source_split is required")
    result["source_split"] = result["source_split"].astype(str)
    if "source_row" not in result:
        result["source_row"] = result.groupby("source_split", sort=False).cumcount()
    result["source_row"] = pd.to_numeric(result["source_row"], errors="raise").astype(np.int64)
    return result.reset_index(drop=True)


def load_split_metadata(
    path: Path | str,
    split: str,
    *,
    cache_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Load only the columns needed to build a parcel manifest.

    Reading three to seven columns out of a ``.csv.gz`` still costs a full
    decompression of the file, so the preflight spends about fifty minutes
    inflating 53 GB to obtain a few hundred megabytes of identifiers. That is
    paid again on every restart, and this machine has restarted four times in a
    week, so ``cache_dir`` keeps the extracted frame beside the manifests.

    The cache key is the source path together with its size and modification
    time: a regenerated v3 file invalidates its own entry, and a stale cache
    cannot silently feed a manifest built from different data.
    """

    path = Path(path)
    stat = path.stat()
    cache_path = None
    if cache_dir is not None:
        fingerprint = hashlib.sha256(
            f"{PROTOCOL_VERSION}|{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|{split}"
            .encode("utf-8")
        ).hexdigest()[:20]
        cache_path = Path(cache_dir) / f"{path.stem}_{split}_{fingerprint}.pkl"
        if cache_path.exists():
            try:
                return pd.read_pickle(cache_path)
            except Exception:
                cache_path.unlink(missing_ok=True)

    columns = pd.read_csv(path, nrows=0).columns.tolist()
    optional = [
        "tile_id_meta_sent",
        "patch_name_meta_sent",
        "final_split_meta_recon",
        "total_pixels_reconstructed_meta_recon",
    ]
    usecols = ["parcel_id", "year", TARGET_COL] + [c for c in optional if c in columns]
    data = pd.read_csv(path, usecols=usecols)
    prepared = _prepare_metadata(data, split=split)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_suffix(".pkl.partial")
        prepared.to_pickle(temporary)
        temporary.replace(cache_path)   # atomic: a reboot cannot leave a half file
    return prepared


def _assert_unique_parcel_year(frame: pd.DataFrame, *, include_excluded: bool = True) -> None:
    check = frame if include_excluded else frame.loc[frame["control_split"] != "excluded"]
    duplicated = check.duplicated(["parcel_id", "year"], keep=False)
    if duplicated.any():
        example = check.loc[duplicated, ["parcel_id", "year", "source_split"]].head(5)
        raise ProtocolError(
            "Duplicate parcel_id + year keys detected:\n" + example.to_string(index=False)
        )


def _stable_score(parcel_id: str, seed: int) -> int:
    payload = f"{PROTOCOL_VERSION}|{seed}|{parcel_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)


def _parcel_strata(frame: pd.DataFrame) -> pd.DataFrame:
    counts = (
        frame.groupby(["parcel_id", TARGET_COL], sort=True)
        .size()
        .rename("n")
        .reset_index()
        .sort_values(["parcel_id", "n", TARGET_COL], ascending=[True, False, True])
    )
    return counts.drop_duplicates("parcel_id", keep="first")[["parcel_id", TARGET_COL]]


def _two_way_group_assignment(
    frame: pd.DataFrame,
    *,
    select_fraction: float,
    seed: int,
    fit_name: str,
    select_name: str,
) -> dict[str, str]:
    if not 0.0 < select_fraction < 1.0:
        raise ProtocolError("select_fraction must be strictly between 0 and 1")
    strata = _parcel_strata(frame)
    assignments: dict[str, str] = {}
    for _, class_groups in strata.groupby(TARGET_COL, sort=True):
        parcel_ids = class_groups["parcel_id"].tolist()
        parcel_ids.sort(key=lambda value: (_stable_score(value, seed), value))
        if len(parcel_ids) < 2:
            raise ProtocolError(
                f"Class {class_groups[TARGET_COL].iloc[0]} has fewer than two parcel groups"
            )
        n_select = int(round(len(parcel_ids) * select_fraction))
        n_select = min(max(n_select, 1), len(parcel_ids) - 1)
        select_ids = set(parcel_ids[:n_select])
        for parcel_id in parcel_ids:
            assignments[parcel_id] = select_name if parcel_id in select_ids else fit_name
    return assignments


def build_fixed_test_manifest(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    *,
    scenario: str,
    val_fraction: float,
    seed: int = SEED,
) -> pd.DataFrame:
    """Keep test fixed, purge its parcel IDs, and regroup development parcels."""

    if scenario not in CLASS_ORDER:
        raise ProtocolError(f"Unknown scenario: {scenario}")
    prepared = [
        _prepare_metadata(train, "train"),
        _prepare_metadata(val, "val"),
        _prepare_metadata(test, "test"),
    ]
    combined = pd.concat(prepared, ignore_index=True, sort=False)
    _assert_unique_parcel_year(combined)
    combined["manifest_order"] = np.arange(len(combined), dtype=np.int64)
    combined["scenario"] = scenario
    combined["protocol_version"] = PROTOCOL_VERSION
    combined["control_arm"] = "parcel_disjoint"
    combined["control_split"] = ""
    combined["exclusion_reason"] = ""

    test_ids = set(prepared[2]["parcel_id"])
    is_test = combined["source_split"].eq("test")
    purged = ~is_test & combined["parcel_id"].isin(test_ids)
    combined.loc[is_test, "control_split"] = "test"
    combined.loc[purged, "control_split"] = "excluded"
    combined.loc[purged, "exclusion_reason"] = "parcel_present_in_fixed_test"

    development = combined.loc[~is_test & ~purged].copy()
    # E05 trains only on its locked top-ten classes.  Stratify those classes
    # strictly; do not let a singleton out-of-scope class block the experiment.
    relevant_development = development.loc[
        development[TARGET_COL].isin(CLASS_ORDER[scenario])
    ]
    assignments = _two_way_group_assignment(
        relevant_development,
        select_fraction=val_fraction,
        seed=seed,
        fit_name="train",
        select_name="val",
    )
    threshold = int(val_fraction * (2**64 - 1))
    for parcel_id in development["parcel_id"].drop_duplicates():
        if parcel_id not in assignments:
            assignments[parcel_id] = (
                "val" if _stable_score(parcel_id, seed) <= threshold else "train"
            )
    combined.loc[development.index, "control_split"] = development["parcel_id"].map(assignments)

    if scenario == "S3_Temporal" and not combined.loc[is_test, "year"].eq(2024).all():
        raise ProtocolError("S3_Temporal fixed test must contain only year 2024")
    if (combined["control_split"] == "").any():
        raise ProtocolError("Unassigned rows remain in the manifest")

    assert_manifest_contract(combined, fixed_test=prepared[2])
    return combined.reset_index(drop=True)


def build_size_matched_leaky_manifest(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    disjoint_manifest: pd.DataFrame,
    *,
    scenario: str,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build arm B: leakage intact, development shrunk to arm C's size.

    Development is drawn from the *unpurged* train+val pool so that test parcels
    may recur, and is subsampled to match the row count of ``disjoint_manifest``
    within every (year, crop) cell.  Matching per cell rather than in total keeps
    the class prior and the year composition of the two arms identical, so the
    only difference that survives is whether test parcels were seen in training.

    Returns the manifest and a per-cell audit of the matching, because a cell in
    which the pool cannot supply the target would quietly bias the comparison.
    """

    if scenario not in CLASS_ORDER:
        raise ProtocolError(f"Unknown scenario: {scenario}")
    prepared_train = _prepare_metadata(train, "train")
    prepared_val = _prepare_metadata(val, "val")
    prepared_test = _prepare_metadata(test, "test")
    combined = pd.concat(
        [prepared_train, prepared_val, prepared_test], ignore_index=True, sort=False
    )
    _assert_unique_parcel_year(combined)
    combined["manifest_order"] = np.arange(len(combined), dtype=np.int64)
    combined["scenario"] = scenario
    combined["protocol_version"] = PROTOCOL_VERSION
    combined["control_arm"] = "size_matched_leaky"
    combined["control_split"] = ""
    combined["exclusion_reason"] = ""

    is_test = combined["source_split"].eq("test")
    combined.loc[is_test, "control_split"] = "test"

    # Target sizes come from arm C's development set, over *every* class and not
    # only the retained ten.  Arm C assigns train/val to all development rows,
    # including classes outside the top ten, so matching only the retained ones
    # would leave arm B with a different development set: fewer rows, and a
    # different class mix.  The experts fit only the ten, but the preprocessing
    # they share is estimated on the training partition before that restriction,
    # so an unmatched remainder is not guaranteed to be inert.
    target = disjoint_manifest.loc[
        disjoint_manifest["control_split"].isin(["train", "val"])
    ]
    targets = (
        target.groupby(["year", TARGET_COL], observed=True).size().rename("target_rows")
    )
    retained = set(map(int, CLASS_ORDER[scenario]))

    pool = combined.loc[~is_test].copy()
    # How much recurrence the source actually offers. A protocol whose
    # development pool never revisits a test parcel has no leakage to measure,
    # so arm B coincides with arm C there by construction rather than by error.
    test_ids = set(prepared_test["parcel_id"])
    pool_recurrent = sorted(set(pool["parcel_id"]) & test_ids)
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    audit_rows = []
    for (year, crop_id), target_rows in targets.items():
        candidates = pool.index[
            pool["year"].eq(year) & pool[TARGET_COL].astype(int).eq(int(crop_id))
        ].to_numpy()
        take = min(int(target_rows), len(candidates))
        if take:
            selected.extend(
                rng.choice(candidates, size=take, replace=False).tolist()
            )
        audit_rows.append(
            {
                "scenario": scenario,
                "year": int(year),
                TARGET_COL: int(crop_id),
                "target_rows": int(target_rows),
                "available_rows": int(len(candidates)),
                "selected_rows": int(take),
                "shortfall_rows": int(target_rows) - int(take),
            }
        )
    matching_audit = pd.DataFrame(audit_rows)
    matching_audit["pool_recurrent_parcels"] = len(pool_recurrent)
    matching_audit["leakage_channel"] = "open" if pool_recurrent else "absent_in_source"

    development = combined.loc[sorted(set(selected))]
    unselected = combined.index.difference(development.index).difference(
        combined.index[is_test]
    )
    combined.loc[unselected, "control_split"] = "excluded"
    combined.loc[unselected, "exclusion_reason"] = "not_drawn_by_size_matching"

    # Train/val is still grouped by parcel: this arm isolates test leakage only.
    relevant = development.loc[development[TARGET_COL].astype(int).isin(retained)]
    original_dev_rows = len(prepared_train) + len(prepared_val)
    val_fraction = len(prepared_val) / original_dev_rows
    assignments = _two_way_group_assignment(
        relevant, select_fraction=val_fraction, seed=seed, fit_name="train", select_name="val"
    )
    threshold = int(val_fraction * (2**64 - 1))
    for parcel_id in development["parcel_id"].drop_duplicates():
        if parcel_id not in assignments:
            assignments[parcel_id] = (
                "val" if _stable_score(parcel_id, seed) <= threshold else "train"
            )
    combined.loc[development.index, "control_split"] = development["parcel_id"].map(
        assignments
    )

    if scenario == "S3_Temporal" and not combined.loc[is_test, "year"].eq(2024).all():
        raise ProtocolError("S3_Temporal fixed test must contain only year 2024")
    if (combined["control_split"] == "").any():
        raise ProtocolError("Unassigned rows remain in the size-matched manifest")

    assert_manifest_contract(
        combined,
        fixed_test=prepared_test,
        expected_class_order=CLASS_ORDER[scenario],
        allow_test_parcel_reuse=True,
        require_test_parcel_reuse=bool(pool_recurrent),
    )
    combined["leakage_channel"] = matching_audit["leakage_channel"].iloc[0]
    return combined.reset_index(drop=True), matching_audit


def size_match_quality(
    disjoint_manifest: pd.DataFrame,
    leaky_manifest: pd.DataFrame,
    *,
    scenario: str,
) -> pd.DataFrame:
    """Compare the two development sets that arm B is supposed to have matched.

    The decomposition is only trustworthy if arm B really is the same size and
    the same class mixture as arm C.  This reports both, plus the parcel reuse
    that is the intended difference.
    """

    rows = []
    for name, manifest in (("parcel_disjoint", disjoint_manifest), ("size_matched_leaky", leaky_manifest)):
        dev = manifest.loc[manifest["control_split"].isin(["train", "val"])]
        test_ids = set(
            _normalise_parcel_id(
                manifest.loc[manifest["control_split"] == "test", "parcel_id"]
            )
        )
        dev_ids = set(_normalise_parcel_id(dev["parcel_id"]))
        rows.append(
            {
                "scenario": scenario,
                "arm": name,
                "development_rows": int(len(dev)),
                "development_parcels": int(len(dev_ids)),
                "train_rows": int((manifest["control_split"] == "train").sum()),
                "val_rows": int((manifest["control_split"] == "val").sum()),
                "classes": int(dev[TARGET_COL].nunique()),
                "dev_parcels_also_in_test": int(len(dev_ids & test_ids)),
            }
        )
    table = pd.DataFrame(rows)
    matched = table["development_rows"].nunique() == 1
    table["development_rows_match"] = matched
    return table


def build_fresh_group_manifest(
    frame: pd.DataFrame,
    *,
    split_fractions: Mapping[str, float],
    seed: int = SEED,
) -> pd.DataFrame:
    """Build a fully fresh group split; intended only for the S1 sensitivity."""

    required = {"train", "val", "test"}
    if set(split_fractions) != required or not np.isclose(sum(split_fractions.values()), 1.0):
        raise ProtocolError("split_fractions must define train/val/test and sum to one")
    data = _prepare_metadata(frame)
    _assert_unique_parcel_year(data)
    strata = _parcel_strata(data)
    assignment: dict[str, str] = {}
    train_cut = split_fractions["train"]
    val_cut = train_cut + split_fractions["val"]
    for _, groups in strata.groupby(TARGET_COL, sort=True):
        parcel_ids = groups["parcel_id"].tolist()
        if len(parcel_ids) < 3:
            raise ProtocolError("Every class needs at least three parcels for a three-way split")
        parcel_ids.sort(key=lambda value: (_stable_score(value, seed), value))
        n = len(parcel_ids)
        n_train = min(max(int(round(n * train_cut)), 1), n - 2)
        n_val_end = min(max(int(round(n * val_cut)), n_train + 1), n - 1)
        for i, parcel_id in enumerate(parcel_ids):
            assignment[parcel_id] = "train" if i < n_train else ("val" if i < n_val_end else "test")
    data["control_split"] = data["parcel_id"].map(assignment)
    data["exclusion_reason"] = ""
    data["manifest_order"] = np.arange(len(data), dtype=np.int64)
    data["protocol_version"] = PROTOCOL_VERSION
    assert_manifest_contract(data)
    return data


def assert_manifest_contract(
    manifest: pd.DataFrame,
    *,
    fixed_test: pd.DataFrame | None = None,
    expected_class_order: Sequence[int] | None = None,
    allow_test_parcel_reuse: bool = False,
    require_test_parcel_reuse: bool = False,
) -> None:
    """Check a manifest.

    ``allow_test_parcel_reuse`` is set only for the size-matched leaky arm, whose
    whole purpose is to keep the leakage channel open.  Even there, train and val
    must remain parcel-disjoint from each other: the arm isolates *test* leakage,
    so an unrelated train/val leak would confound it in turn.

    ``require_test_parcel_reuse`` asks additionally that the arm *did* reuse a
    test parcel.  It must be set from the source pool, not assumed: a scenario
    whose development pool shares no parcel with its test set has no leakage to
    measure, so arm B legitimately coincides with arm C there.  Demanding reuse
    unconditionally would abort the experiment on exactly the protocol that is
    already parcel-disjoint, which is a result and not a fault.
    """

    required = {"parcel_id", "year", TARGET_COL, "control_split"}
    missing = sorted(required - set(manifest.columns))
    if missing:
        raise ProtocolError(f"Manifest missing columns: {missing}")
    data = manifest.copy()
    data["parcel_id"] = _normalise_parcel_id(data["parcel_id"])
    included = data.loc[data["control_split"].isin(["train", "val", "test"])].copy()
    unknown = set(data["control_split"]) - {"train", "val", "test", "excluded"}
    if unknown:
        raise ProtocolError(f"Unknown control_split values: {sorted(unknown)}")
    _assert_unique_parcel_year(included)
    parcel_sets = {
        split: set(included.loc[included["control_split"] == split, "parcel_id"])
        for split in ("train", "val", "test")
    }
    pairs = [("train", "val")]
    if not allow_test_parcel_reuse:
        pairs += [("train", "test"), ("val", "test")]
    for left, right in pairs:
        overlap = parcel_sets[left] & parcel_sets[right]
        if overlap:
            raise ProtocolError(f"parcel_id overlap for {left}/{right}: {len(overlap)}")
    if allow_test_parcel_reuse and require_test_parcel_reuse:
        # Only checked when the source pool actually offered recurrent parcels.
        # Then a sample that reused none of them is a sampling bug, and it would
        # silently turn arm B into a second copy of arm C, making the
        # decomposition read zero leakage for the wrong reason.
        reused = (parcel_sets["train"] | parcel_sets["val"]) & parcel_sets["test"]
        if not reused:
            raise ProtocolError(
                "size-matched leaky arm shares no parcel with test although the "
                "development pool contains recurrent parcels; the leakage channel "
                "it is supposed to keep open was closed by the sampling"
            )
    if fixed_test is not None:
        expected = _prepare_metadata(fixed_test, "test")
        observed = included.loc[included["control_split"] == "test"]
        expected_pairs = list(zip(expected["parcel_id"], expected["year"], expected[TARGET_COL]))
        observed_pairs = list(zip(observed["parcel_id"], observed["year"], observed[TARGET_COL]))
        if observed_pairs != expected_pairs:
            raise ProtocolError("Fixed test order, keys, or labels changed")
    if expected_class_order is not None:
        expected = set(map(int, expected_class_order))
        for split in ("train", "val", "test"):
            present = set(included.loc[included.control_split == split, TARGET_COL].astype(int))
            missing_classes = sorted(expected - present)
            if missing_classes:
                raise ProtocolError(f"{split} is missing retained classes: {missing_classes}")


def _ordered_hash(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    hasher = hashlib.sha256()
    for row in frame.loc[:, list(columns)].itertuples(index=False, name=None):
        hasher.update("\x1f".join(map(str, row)).encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def ordered_key_hash(frame: pd.DataFrame) -> str:
    prepared = frame.copy()
    prepared["parcel_id"] = _normalise_parcel_id(prepared["parcel_id"])
    return _ordered_hash(prepared, ("parcel_id", "year"))


def ordered_label_hash(frame: pd.DataFrame) -> str:
    return _ordered_hash(frame, (TARGET_COL,))


def grouped_meta_split_indices(
    context: pd.DataFrame,
    labels: Sequence[int],
    *,
    select_size: float,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Split validation indices by parcel while retaining every class."""

    if "parcel_id" not in context:
        raise ProtocolError("Grouped meta split requires parcel_id in context")
    y = np.asarray(labels, dtype=int)
    if len(context) != len(y):
        raise ProtocolError("Context and label lengths differ")
    working = pd.DataFrame(
        {
            "parcel_id": _normalise_parcel_id(context["parcel_id"]),
            TARGET_COL: y,
        }
    )
    assignment = _two_way_group_assignment(
        working,
        select_fraction=select_size,
        seed=seed,
        fit_name="meta_fit",
        select_name="meta_select",
    )
    roles = working["parcel_id"].map(assignment)
    fit = np.flatnonzero(roles.eq("meta_fit").to_numpy())
    select = np.flatnonzero(roles.eq("meta_select").to_numpy())
    if set(y[fit]) != set(y) or set(y[select]) != set(y):
        raise ProtocolError("Grouped meta split does not preserve all classes")
    if set(working.iloc[fit].parcel_id) & set(working.iloc[select].parcel_id):
        raise ProtocolError("Grouped meta split leaked parcel IDs")
    return fit, select


def materialize_control_splits(
    source_paths: Mapping[str, Path | str],
    manifest: pd.DataFrame,
    destination_dir: Path | str,
    *,
    chunksize: int = 200_000,
    allow_test_parcel_reuse: bool = False,
    compresslevel: int = 1,
) -> dict[str, Path]:
    """Write E05-compatible gzip CSVs without loading the feature tables at once.

    ``allow_test_parcel_reuse`` must be set for the size-matched leaky arm, whose
    manifest reuses test parcels by design; the default contract would reject it.

    ``compresslevel`` defaults to 1 rather than gzip's 9.  These tables are an
    intermediate the experts read once and nothing archives, so trading roughly a
    fifth more disk for several times faster writing is the right way round; at
    level 9 the first full-data attempt was heading for seven hours.

    One pass, one gzip stream per output.  The previous version read each source
    file once per target split and reopened the destination in append mode for
    every chunk, which starts a fresh gzip member each time: correct, because
    concatenated members decompress transparently, but it doubled the reading and
    produced badly compressed files.  With 440 columns and millions of rows that
    was the difference between minutes and an hour per scenario.
    """

    assert_manifest_contract(manifest, allow_test_parcel_reuse=allow_test_parcel_reuse)
    destination = Path(destination_dir)
    destination.mkdir(parents=True, exist_ok=True)
    outputs = {
        split: destination / f"{split}_fused_clean.csv.gz"
        for split in ("train", "val", "test")
    }

    # Every arm retains the original test rows in the original order, so copying
    # the compressed source is the strongest possible identity guarantee.  Skip
    # the copy when it is demonstrably already there: six scenario-arm pairs move
    # tens of gigabytes that never change.
    source_test = Path(source_paths["test"])
    if not (outputs["test"].exists()
            and outputs["test"].stat().st_size == source_test.stat().st_size):
        shutil.copy2(source_test, outputs["test"])

    # Normalize both sides of the join. A manifest that has been round-tripped
    # through CSV comes back with parcel_id inferred as a number, while the
    # source chunks are normalized to strings, so the map would match nothing
    # and every target split would come out empty -- which is exactly how this
    # failed on the first full-data run.
    # Key on parcel-year, not on parcel. Arm C purges whole parcels, so for it
    # the two are identical; arm B draws individual parcel-year rows to match
    # arm C's size, and a parcel-level map also writes every *other* year of
    # each drawn parcel. That inflated arm B by the recurrence factor -- 1.64x
    # in S1, 2.09x in S3, 1.00x in S2 where parcels do not recur -- so B-C
    # measured leakage plus size instead of leakage alone.
    roles = manifest.loc[
        manifest["control_split"].isin(["train", "val"]),
        ["parcel_id", "year", "control_split"],
    ].copy()
    row_role = dict(zip(_row_keys(roles), roles["control_split"]))
    if not row_role:
        raise ProtocolError("Manifest assigns no parcel to train or val")
    expected = roles["control_split"].value_counts().to_dict()

    written = {"train": 0, "val": 0}
    with gzip.open(outputs["train"], "wt", newline="",
                   compresslevel=compresslevel) as train_out, \
            gzip.open(outputs["val"], "wt", newline="",
                      compresslevel=compresslevel) as val_out:
        handles = {"train": train_out, "val": val_out}
        for source_split in ("train", "val"):
            for chunk in pd.read_csv(source_paths[source_split], chunksize=chunksize):
                role = _row_keys(chunk).map(row_role)
                for target_split in ("train", "val"):
                    selected = chunk.loc[role.eq(target_split)]
                    if selected.empty:
                        continue
                    selected.to_csv(
                        handles[target_split],
                        header=written[target_split] == 0,
                        index=False,
                    )
                    written[target_split] += len(selected)

    for target_split in ("train", "val"):
        if written[target_split] == 0:
            raise ProtocolError(f"Materialized {target_split} would be empty")
        # What reached disk must be what the manifest decided. Without this the
        # only symptom of a granularity mismatch is a number in a results table
        # that looks plausible, and the comparison it feeds is silently wrong.
        if written[target_split] != expected.get(target_split, 0):
            raise ProtocolError(
                f"Materialized {target_split} has {written[target_split]} rows but "
                f"the manifest assigns {expected.get(target_split, 0)}"
            )

    # A receipt so a restart can skip this pair instead of rewriting gigabytes.
    # It records what was written, not merely that something was: a truncated
    # file left by an interrupted run must not be mistaken for a finished one.
    write_json(
        {
            "protocol_version": PROTOCOL_VERSION,
            "rows": written,
            "sizes": {k: v.stat().st_size for k, v in outputs.items()},
        },
        destination / "MATERIALIZED.json",
    )
    return outputs


def materialization_is_complete(destination_dir: Path | str) -> bool:
    """True when a previous run finished this scenario-arm pair intact.

    Checked against the receipt's recorded sizes rather than mere existence,
    because every interruption so far has left partial gzip files behind.
    """

    destination = Path(destination_dir)
    receipt = destination / "MATERIALIZED.json"
    if not receipt.exists():
        return False
    try:
        payload = json.loads(receipt.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    if payload.get("protocol_version") != PROTOCOL_VERSION:
        return False
    for name, size in payload.get("sizes", {}).items():
        path = destination / f"{name}_fused_clean.csv.gz"
        if not path.exists() or path.stat().st_size != size:
            return False
    return True


def sha256_file(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def build_run_manifest(
    *,
    scenario: str,
    source_notebook: Path | str,
    experiment_code: Path | str,
    split_manifest: pd.DataFrame,
    parameters: Mapping[str, Any],
) -> dict[str, Any]:
    included = split_manifest.loc[split_manifest.control_split != "excluded"]
    split_counts = (
        included.groupby("control_split")
        .agg(rows=("parcel_id", "size"), parcels=("parcel_id", "nunique"))
        .reset_index()
        .to_dict("records")
    )
    return {
        "protocol_version": PROTOCOL_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scenario": scenario,
        "target_col": TARGET_COL,
        "class_order": list(CLASS_ORDER[scenario]),
        "sentinel_feature_count": SENTINEL_FEATURE_COUNT,
        "alpha_feature_count": ALPHA_FEATURE_COUNT,
        "source_notebook": str(source_notebook),
        "source_notebook_sha256": sha256_file(source_notebook),
        "experiment_code": str(experiment_code),
        "experiment_code_sha256": sha256_file(experiment_code),
        "test_key_sha256": ordered_key_hash(included.query("control_split == 'test'")),
        "test_label_sha256": ordered_label_hash(included.query("control_split == 'test'")),
        "split_counts": split_counts,
        "parameters": dict(parameters),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }


def write_json(payload: Mapping[str, Any], path: Path | str) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return output


def per_crop_gain_table(
    *,
    y_true: Sequence[int],
    sentinel_pred: Sequence[int],
    fusion_pred: Sequence[int],
    class_order: Sequence[int],
) -> pd.DataFrame:
    """Return crop metrics using model indices and an explicit crop-code order."""

    y_true = np.asarray(y_true, dtype=int)
    sentinel_pred = np.asarray(sentinel_pred, dtype=int)
    fusion_pred = np.asarray(fusion_pred, dtype=int)
    labels = np.arange(len(class_order), dtype=int)
    support = np.bincount(y_true, minlength=len(class_order))
    sent_p, sent_r, sent_f, _ = precision_recall_fscore_support(
        y_true, sentinel_pred, labels=labels, zero_division=0
    )
    fus_p, fus_r, fus_f, _ = precision_recall_fscore_support(
        y_true, fusion_pred, labels=labels, zero_division=0
    )
    rows: list[dict[str, Any]] = []
    for index, crop_id in enumerate(map(int, class_order)):
        observed = int(support[index]) > 0
        rows.append(
            {
                "class_index": index,
                "crop_id": crop_id,
                "crop_name": CROP_NAMES[crop_id],
                "duration_group": CROP_DURATION[crop_id],
                "support": int(support[index]),
                "sentinel_precision": float(sent_p[index]) if observed else np.nan,
                "sentinel_recall": float(sent_r[index]) if observed else np.nan,
                "sentinel_f1": float(sent_f[index]) if observed else np.nan,
                "fusion_precision": float(fus_p[index]) if observed else np.nan,
                "fusion_recall": float(fus_r[index]) if observed else np.nan,
                "fusion_f1": float(fus_f[index]) if observed else np.nan,
                "fusion_minus_sentinel_f1": float(fus_f[index] - sent_f[index]) if observed else np.nan,
            }
        )
    return pd.DataFrame(rows)


def leakage_decomposition(
    per_crop: pd.DataFrame,
    *,
    value_column: str = "fusion_minus_sentinel_f1",
    arm_column: str = "arm",
    key_columns: Sequence[str] = ("scenario", "model_family", "crop_id"),
) -> pd.DataFrame:
    """Split the two-arm difference into a size effect and a leakage effect.

    ``per_crop`` must carry one row per key and arm, with the three arm names of
    :data:`ARMS`.  The returned columns are

    ``size_effect``            B - A, the cost of training on fewer parcel-years;
    ``leakage_effect``         C - B, the cost of closing the leakage channel;
    ``naive_two_arm_effect``   C - A, which a two-arm control would have reported;
    ``confounded_share``       |size_effect| / (|size_effect| + |leakage_effect|),
                               how much of the naive number was never leakage.

    Signs follow the arms: a negative ``leakage_effect`` means the gain shrinks
    once test parcels are withheld, which is the direction of concern
    about.  ``confounded_share`` is undefined, and returned as NaN, when both
    effects are zero.
    """

    keys = list(key_columns)
    missing_arms = set(ARMS) - set(per_crop[arm_column].unique())
    if missing_arms:
        raise ProtocolError(f"leakage_decomposition needs all three arms; missing {sorted(missing_arms)}")
    wide = per_crop.pivot_table(
        index=keys, columns=arm_column, values=value_column, aggfunc="first"
    )
    incomplete = wide.isna().any(axis=1)
    if incomplete.any():
        raise ProtocolError(
            f"{int(incomplete.sum())} keys lack a value in at least one arm; "
            "the arms are not paired and the decomposition would be meaningless"
        )
    out = wide.reset_index()
    out["size_effect"] = out["size_matched_leaky"] - out["original"]
    out["leakage_effect"] = out["parcel_disjoint"] - out["size_matched_leaky"]
    out["naive_two_arm_effect"] = out["parcel_disjoint"] - out["original"]
    denominator = out["size_effect"].abs() + out["leakage_effect"].abs()
    out["confounded_share"] = np.where(
        denominator > 0, out["size_effect"].abs() / denominator, np.nan
    )
    out["value_column"] = value_column
    return out


def candidate_benchmark(
    *,
    y_true: Sequence[int],
    candidate_predictions: Mapping[str, Sequence[int]],
    sentinel_key: str = "sentinel_expert",
) -> pd.DataFrame:
    """Macro-F1 and RER for every candidate, on one arm and one scenario.

    This reproduces the manuscript's main table under a single arm.  Running it
    per arm is what turns "the gain went down" into "this is where the gain went
    down", because a stacker and a router can lose their advantage for quite
    different reasons.

    ``RER`` follows the manuscript definition, the share of the Sentinel expert's
    remaining Macro-F1 error that a candidate removes.  It is undefined when the
    reference is perfect, and is returned as NaN there.
    """

    y_true = np.asarray(y_true, dtype=int)
    if sentinel_key not in candidate_predictions:
        raise ProtocolError(f"candidate_benchmark needs the reference {sentinel_key!r}")
    labels = np.unique(y_true)

    def macro_f1(pred):
        pred = np.asarray(pred, dtype=int)
        if len(pred) != len(y_true):
            raise ProtocolError("candidate prediction length differs from y_true")
        _, _, f1, _ = precision_recall_fscore_support(
            y_true, pred, labels=labels, zero_division=0
        )
        return float(np.mean(f1))

    reference = macro_f1(candidate_predictions[sentinel_key])
    rows = []
    for name, pred in candidate_predictions.items():
        value = macro_f1(pred)
        delta = value - reference
        rows.append(
            {
                "candidate": name,
                "macro_f1": value,
                "delta_vs_sentinel": delta,
                "rer_percent": 100 * delta / (1 - reference) if reference < 1 else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)


def complementarity(
    *,
    y_true: Sequence[int],
    sentinel_pred: Sequence[int],
    alpha_pred: Sequence[int],
    fused_pred: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, float]:
    """How much was there to gain, and how much of it was taken.

    Splitting the test set by which expert is right separates two questions that
    a single Macro-F1 number confounds.  If the parcel-disjoint arm shows a
    smaller gain, it matters enormously whether the *rescuable* share shrank --
    AlphaEarth stopped being complementary -- or whether the rescuable share held
    and the fusion simply stopped converting it.  Only the first would mean the
    reported complementarity was leakage.

    Shares are percentages of test parcel-years.  ``fused_pred`` optionally adds,
    per fusion mechanism, how much of the rescuable mass it actually converted
    and how much of the safe mass it lost.
    """

    y_true = np.asarray(y_true, dtype=int)
    sentinel_pred = np.asarray(sentinel_pred, dtype=int)
    alpha_pred = np.asarray(alpha_pred, dtype=int)
    if not len(y_true) == len(sentinel_pred) == len(alpha_pred):
        raise ProtocolError("complementarity inputs have different lengths")

    n = len(y_true)
    s_ok, a_ok = sentinel_pred == y_true, alpha_pred == y_true
    rescuable = ~s_ok & a_ok          # only AlphaEarth right: the headroom
    at_risk = s_ok & ~a_ok            # only Sentinel right: what fusion may lose

    # An oracle hard selector picks whichever expert is right, so it is correct
    # wherever either is.  Reported as Macro-F1 to match the endpoint.
    oracle = np.where(s_ok | a_ok, y_true, sentinel_pred)
    labels = np.unique(y_true)
    _, _, f1, _ = precision_recall_fscore_support(
        y_true, oracle, labels=labels, zero_division=0
    )

    out = {
        "n": int(n),
        "rescuable_percent": float(100 * rescuable.sum() / n),
        "at_risk_percent": float(100 * at_risk.sum() / n),
        "both_right_percent": float(100 * (s_ok & a_ok).sum() / n),
        "neither_right_percent": float(100 * (~s_ok & ~a_ok).sum() / n),
        "oracle_macro_f1": float(np.mean(f1)),
    }
    for name, pred in (fused_pred or {}).items():
        pred = np.asarray(pred, dtype=int)
        f_ok = pred == y_true

        # Two different quantities, and they must not be conflated.
        #
        # "fixed"   every Sentinel error the fusion turned into a hit;
        # "rescued" the subset of those where AlphaEarth was itself right.
        #
        # Their difference is a fix the auxiliary expert cannot account for,
        # because it was wrong there too.  That residue is recalibration of the
        # primary expert -- better per-class thresholds learned by a nonlinear
        # combiner -- and it is precisely the quantity the single-expert control
        # is meant to isolate.  Only "rescued" is attributable to AlphaEarth.
        fixed = ((~s_ok) & f_ok).sum()
        rescued = (rescuable & f_ok).sum()
        out[f"{name}_fixed_percent"] = float(100 * fixed / n)
        out[f"{name}_rescued_percent"] = float(100 * rescued / n)
        out[f"{name}_recalibration_percent"] = float(100 * (fixed - rescued) / n)
        out[f"{name}_recalibration_share_of_fixes_percent"] = (
            float(100 * (fixed - rescued) / fixed) if fixed else np.nan
        )
        out[f"{name}_harmed_percent"] = float(100 * (at_risk & ~f_ok).sum() / n)
        out[f"{name}_share_of_ceiling_percent"] = (
            float(100 * rescued / rescuable.sum()) if rescuable.sum() else np.nan
        )
    return out


def duration_group_summary(per_crop: pd.DataFrame) -> pd.DataFrame:
    required = {"duration_group", "sentinel_f1", "fusion_f1", "fusion_minus_sentinel_f1"}
    missing = sorted(required - set(per_crop.columns))
    if missing:
        raise ProtocolError(f"Per-crop table missing columns: {missing}")
    return (
        per_crop.groupby("duration_group", sort=True, dropna=False)
        .agg(
            n_crops=("crop_id", "size"),
            n_observed_crops=("sentinel_f1", "count"),
            sentinel_macro_f1=("sentinel_f1", "mean"),
            fusion_macro_f1=("fusion_f1", "mean"),
            mean_crop_f1_gain=("fusion_minus_sentinel_f1", "mean"),
        )
        .reset_index()
    )


def discover_project_root(start: Path | str) -> Path:
    """Find the repository-like root without assuming notebook working directory."""

    current = Path(start).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / "notebooks").is_dir() and (candidate / "scripts").is_dir() and (candidate / "data").is_dir():
            return candidate
    env_root = os.environ.get("S4A_FUSION_ROOT")
    if env_root:
        candidate = Path(env_root).resolve()
        if (candidate / "notebooks").is_dir():
            return candidate
    raise ProtocolError(f"Cannot discover S4A_Fusion_Analysis root from {start}")
