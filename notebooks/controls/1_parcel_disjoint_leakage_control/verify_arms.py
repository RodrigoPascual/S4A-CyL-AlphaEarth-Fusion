"""Check that every available arm can feed the three-way comparison.

The analysis notebook refuses to run on incomplete or misaligned inputs, but it
only runs at the very end, after two arms have been trained. This script answers
the same questions *before* any GPU time is spent, and it answers them one arm at
a time, so the canonical campaign can be validated while the other
two arms do not exist yet.

For every arm and scenario it checks, in order:

1. the four artefacts the analysis reads are present and non-empty;
2. they carry the exact columns it indexes by name;
3. the four tables have the same number of rows;
4. the labels agree across Sentinel, fusion, context and router;
5. the ordered key hash of the router matches the E05 context.

Then, across arms, it checks that every arm scores the *same test rows in the
same order* -- which is what makes the three columns of the decomposition
comparable observation by observation. A mismatch here is the one failure that
would silently invalidate the whole experiment, because every table would still
be produced and every number would still look plausible.

Run it with no arguments to check whatever exists:

    python verify_arms.py

    python verify_arms.py --arms original          # today, before training
    python verify_arms.py --json receipt.json      # keep the receipt
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent


def load_protocol():
    spec = importlib.util.spec_from_file_location(
        "parcel_disjoint_protocol", HERE / "parcel_disjoint_protocol.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


P = load_protocol()

# Arm -> (E05 experiment directory, E07 experiment directory).
ARM_ROOTS = {
    "original": (
        "E05_contextual_meta_learner_benchmark_clean_taxonomy",
        "E07_regularized_dynamic_ensembler_clean_taxonomy",
    ),
    "size_matched_leaky": (
        "P1_E05_size_matched_leaky_control",
        "P1_E07_router_size_matched_leaky",
    ),
    "parcel_disjoint": (
        "P1_E05_parcel_disjoint_control",
        "P1_E07_router_parcel_disjoint",
    ),
}

E05_FILES = {
    "sentinel": "predictions/preds_sentinel_test.csv",
    "fusion": "predictions/preds_meta_fusion_test.csv",
    "context": "diagnostics/e05_test_meta_context.csv.gz",
}
E07_FILE = "predictions/e07_selected_test_routing.csv.gz"

ROUTER_COLUMNS = {
    "parcel_id", "year", "true_label", "sentinel_prediction", "selected_router_prediction",
}
CONTEXT_COLUMNS = ["parcel_id", "year", P.TARGET_COL, "true_label"]


class ArmCheckError(RuntimeError):
    pass


def check_scenario(experiments: Path, arm: str, scenario: str) -> dict:
    """Return one row of findings for an (arm, scenario), or raise."""

    e05_dir, e07_dir = ARM_ROOTS[arm]
    run = experiments / e05_dir / scenario
    paths = {name: run / rel for name, rel in E05_FILES.items()}
    paths["router"] = experiments / e07_dir / scenario / E07_FILE

    missing = [str(p) for p in paths.values() if not p.exists() or p.stat().st_size == 0]
    if missing:
        raise ArmCheckError("missing or empty:\n    " + "\n    ".join(missing))

    sentinel = pd.read_csv(paths["sentinel"])
    prob_cols = sorted(
        [c for c in sentinel.columns if c.startswith("prob_sentinel_class_")],
        key=lambda c: int(c.rsplit("_", 1)[1]),
    )
    if len(prob_cols) != len(P.CLASS_ORDER[scenario]):
        raise ArmCheckError(
            f"expected {len(P.CLASS_ORDER[scenario])} prob_sentinel_class_* columns, "
            f"found {len(prob_cols)}"
        )
    if "true_label" not in sentinel.columns:
        raise ArmCheckError("preds_sentinel_test.csv has no true_label column")

    fusion = pd.read_csv(paths["fusion"])
    for column in ("true_label", "pred_meta_fusion"):
        if column not in fusion.columns:
            raise ArmCheckError(f"preds_meta_fusion_test.csv has no {column} column")

    try:
        context = pd.read_csv(paths["context"], usecols=CONTEXT_COLUMNS)
    except ValueError as error:
        raise ArmCheckError(f"context file lacks a required column: {error}") from error

    router = pd.read_csv(paths["router"])
    missing_router = sorted(ROUTER_COLUMNS - set(router.columns))
    if missing_router:
        raise ArmCheckError(f"router file lacks columns {missing_router}")

    counts = {
        "sentinel": len(sentinel), "fusion": len(fusion),
        "context": len(context), "router": len(router),
    }
    if len(set(counts.values())) != 1:
        raise ArmCheckError(f"row counts differ between tables: {counts}")

    if not (sentinel.true_label.to_numpy() == fusion.true_label.to_numpy()).all():
        raise ArmCheckError("Sentinel and fusion disagree on true_label")
    if not (sentinel.true_label.to_numpy() == context.true_label.to_numpy()).all():
        raise ArmCheckError("Sentinel and context disagree on true_label")
    if not (router.true_label.to_numpy() == context.true_label.to_numpy()).all():
        raise ArmCheckError("router and context disagree on true_label")

    key_hash = P.ordered_key_hash(context)
    if P.ordered_key_hash(router) != key_hash:
        raise ArmCheckError("router keys are not in the E05 context order")

    return {
        "arm": arm,
        "scenario": scenario,
        "rows": len(context),
        "classes_in_test": int(context[P.TARGET_COL].nunique()),
        "ordered_key_sha256": key_hash,
        "ordered_label_sha256": P.ordered_label_hash(context),
        "status": "PASS",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiments",
        default=str(HERE.parents[2] / "output" / "experiments"),
        help="path to output/experiments",
    )
    parser.add_argument("--arms", nargs="*", default=list(ARM_ROOTS))
    parser.add_argument("--json", help="write the receipt here")
    args = parser.parse_args()

    experiments = Path(args.experiments).resolve()
    print(f"experiments root: {experiments}\n")

    rows, failures, absent = [], [], []
    for arm in args.arms:
        if arm not in ARM_ROOTS:
            print(f"unknown arm: {arm}", file=sys.stderr)
            return 2
        e05_dir, _ = ARM_ROOTS[arm]
        if not (experiments / e05_dir).exists():
            absent.append(arm)
            print(f"-- {arm}: not present yet (skipped)")
            continue
        print(f"-- {arm}")
        for scenario in P.CLASS_ORDER:
            try:
                row = check_scenario(experiments, arm, scenario)
            except ArmCheckError as error:
                failures.append(f"{arm}/{scenario}: {error}")
                print(f"   FAIL  {scenario}: {error}")
                continue
            rows.append(row)
            print(
                f"   PASS  {scenario:12s} rows={row['rows']:>9,}  "
                f"classes={row['classes_in_test']:2d}  key={row['ordered_key_sha256'][:16]}..."
            )
        print()

    # The cross-arm check is the one that matters: the arms are only comparable
    # if they scored identical test rows in identical order.
    pairing = []
    if rows:
        table = pd.DataFrame(rows)
        print("-- cross-arm pairing (identical test rows, identical order)")
        for scenario, group in table.groupby("scenario", sort=False):
            keys = group.ordered_key_sha256.nunique()
            labels = group.ordered_label_sha256.nunique()
            ok = keys == 1 and labels == 1
            arms_seen = ", ".join(group.arm)
            if len(group) == 1:
                print(f"   ----  {scenario:12s} only one arm present ({arms_seen})")
            elif ok:
                print(f"   PASS  {scenario:12s} {len(group)} arms agree ({arms_seen})")
            else:
                msg = f"{scenario}: arms disagree on the test rows ({arms_seen})"
                failures.append(msg)
                print(f"   FAIL  {msg}")
            pairing.append(
                {
                    "scenario": scenario,
                    "arms": list(group.arm),
                    "distinct_key_hashes": int(keys),
                    "distinct_label_hashes": int(labels),
                    "paired": bool(ok) if len(group) > 1 else None,
                }
            )

    receipt = {
        "protocol_version": P.PROTOCOL_VERSION,
        "experiments_root": str(experiments),
        "arms_checked": [a for a in args.arms if a not in absent],
        "arms_absent": absent,
        "scenarios": rows,
        "pairing": pairing,
        "failures": failures,
        "status": "FAIL" if failures else "PASS",
    }
    if args.json:
        Path(args.json).write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print(f"\nreceipt written to {args.json}")

    print()
    if failures:
        print(f"FAIL: {len(failures)} problem(s). Do not build the comparison on this.")
        return 1
    if len(receipt["arms_checked"]) < len(ARM_ROOTS):
        # "absent" is what was asked for and is not there yet; anything simply
        # not requested is not missing, and saying so was confusing.
        not_requested = [a for a in ARM_ROOTS if a not in args.arms]
        tail = []
        if absent:
            tail.append(f"not present yet: {', '.join(absent)}")
        if not_requested:
            tail.append(f"not requested: {', '.join(not_requested)}")
        print(f"PASS for {', '.join(receipt['arms_checked'])}."
              + (f" ({'; '.join(tail)})" if tail else ""))
        return 0
    print("PASS: all three arms are present, aligned and comparable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
