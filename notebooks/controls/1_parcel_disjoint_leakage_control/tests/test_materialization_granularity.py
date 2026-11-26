"""Materialization must honour the manifest row by row, not parcel by parcel.

Arm C purges whole parcels, so for it a parcel-level join and a parcel-year join
give the same answer. Arm B does not: it draws individual parcel-year records to
match arm C's development size, and a parcel-level join then also writes every
other year of each drawn parcel.

On the real data that inflated arm B by exactly the recurrence factor -- 1.64x
in S1 (70.7% parcel recurrence), 2.09x in S3 (94.4%), and 1.00x in S2 (0.81%),
where parcels do not recur and the bug was invisible. The consequence was not a
crash: arm B simply trained on more data than arm C, so the B-C contrast
measured leakage *plus* training-set size, which is the one thing that arm exists
to separate.
"""

from __future__ import annotations

import gzip
import importlib.util
from pathlib import Path

import pandas as pd

LABEL = "label_original_meta_sent"
HERE = Path(__file__).resolve().parent
EXPERIMENT_DIR = HERE.parent

# One parcel recurring across three years, one appearing once. The train and val
# sources are disjoint, as the real tables are.
RECURRENT_YEARS = (2020, 2021, 2022)
SOURCE_ROWS = {
    "train": [("P_RECURRENT", year) for year in RECURRENT_YEARS],
    "val": [("P_SINGLE", 2020)],
    "test": [("P_TEST", 2020)],
}


def load_protocol():
    spec = importlib.util.spec_from_file_location(
        "parcel_disjoint_protocol", EXPERIMENT_DIR / "parcel_disjoint_protocol.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _frame(pairs) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"parcel_id": parcel, "year": year, LABEL: 1, "feature": 1.0}
            for parcel, year in pairs
        ]
    )


def _write_sources(tmp_path: Path) -> dict[str, str]:
    paths = {}
    for split, pairs in SOURCE_ROWS.items():
        path = tmp_path / f"{split}_fused_clean.csv.gz"
        with gzip.open(path, "wt", newline="") as handle:
            _frame(pairs).to_csv(handle, index=False)
        paths[split] = str(path)
    return paths


def _manifest(train_pairs) -> pd.DataFrame:
    """Put `train_pairs` into train, the single-year parcel into val, rest out."""

    train_pairs = set(train_pairs)
    rows = []
    for split, pairs in SOURCE_ROWS.items():
        for parcel, year in pairs:
            if split == "test":
                control = "test"
            elif (parcel, year) in train_pairs:
                control = "train"
            elif parcel == "P_SINGLE":
                control = "val"
            else:
                control = "excluded"
            rows.append(
                {
                    "parcel_id": parcel,
                    "year": year,
                    LABEL: 1,
                    "control_split": control,
                }
            )
    return pd.DataFrame(rows)


def _materialize(tmp_path, train_pairs):
    protocol = load_protocol()
    destination = tmp_path / "out"
    manifest = _manifest(train_pairs)
    protocol.materialize_control_splits(_write_sources(tmp_path), manifest, destination)
    return manifest, destination


def test_one_year_of_a_recurrent_parcel_writes_one_row(tmp_path):
    """Selecting a single parcel-year must not drag in the parcel's other years."""

    _, destination = _materialize(tmp_path, [("P_RECURRENT", 2021)])

    written = pd.read_csv(destination / "train_fused_clean.csv.gz")
    assert len(written) == 1, (
        "a parcel-level join writes all three years of P_RECURRENT; "
        f"got {len(written)} rows: {written.to_dict('records')}"
    )
    assert written.iloc[0]["year"] == 2021


def test_materialized_row_counts_equal_the_manifest(tmp_path):
    """The receipt must be able to prove the write matched the decision."""

    manifest, destination = _materialize(
        tmp_path, [("P_RECURRENT", 2020), ("P_RECURRENT", 2022)]
    )

    expected = manifest["control_split"].value_counts().to_dict()
    receipt = pd.read_json(destination / "MATERIALIZED.json")
    for split in ("train", "val"):
        assert receipt["rows"][split] == expected.get(split, 0)


def test_whole_parcel_selection_is_unchanged(tmp_path):
    """Arm C's case must behave exactly as before: whole parcels, all years."""

    _, destination = _materialize(
        tmp_path, [("P_RECURRENT", year) for year in RECURRENT_YEARS]
    )

    written = pd.read_csv(destination / "train_fused_clean.csv.gz")
    assert sorted(written["year"]) == list(RECURRENT_YEARS)
