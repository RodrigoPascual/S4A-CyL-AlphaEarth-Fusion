"""Characterise one arm completely, from its stored predictions.

Reads every candidate an E05 run persisted -- the two experts, the convex late
fusion and the twelve meta-learners in the candidate archive -- plus the selected
router from E07, and reports two things per scenario:

* the full benchmark: Macro-F1, delta and RER for all sixteen candidates;
* the complementarity split, including the part of each fusion's fixes that the
  auxiliary expert cannot explain, which is recalibration of the primary expert.

Run it on the canonical campaign today, and on each new arm as it finishes; the
CSVs it writes are what the three-arm comparison is assembled from.

    python report_arm.py --arm original
    python report_arm.py --arm original --scenario S1_Regional
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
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

ARM_ROOTS = {
    "original": (
        "E05_contextual_meta_learner_benchmark_clean_taxonomy",
        "E07_regularized_dynamic_ensembler_clean_taxonomy",
    ),
    "size_matched_leaky": (
        "P1_E05_size_matched_leaky_control", "P1_E07_router_size_matched_leaky",
    ),
    "parcel_disjoint": (
        "P1_E05_parcel_disjoint_control", "P1_E07_router_parcel_disjoint",
    ),
}


def arm_roots(arm: str, replicate: str = "") -> tuple[str, str]:
    """Output roots of an arm; a replicate (r2, r3, ...) lives beside it with a suffix."""
    e05_dir, e07_dir = ARM_ROOTS[arm]
    if replicate:
        if arm == "original":
            raise SystemExit("replicates exist only for the two control arms")
        return f"{e05_dir}_{replicate}", f"{e07_dir}_{replicate}"
    return e05_dir, e07_dir


def _argmax_csv(path: Path, prefix: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (hard prediction, true label) from a wide probability table."""
    frame = pd.read_csv(path)
    columns = sorted(
        [c for c in frame.columns if c.startswith(prefix)],
        key=lambda c: int(c.rsplit("_", 1)[1]),
    )
    if not columns:
        raise SystemExit(f"{path}: no {prefix}* columns")
    return frame[columns].to_numpy().argmax(axis=1), frame["true_label"].to_numpy()


def scenario_report(experiments: Path, arm: str, scenario: str, replicate: str = ""):
    e05_dir, e07_dir = arm_roots(arm, replicate)
    pred = experiments / e05_dir / scenario / "predictions"

    sentinel, y_true = _argmax_csv(pred / "preds_sentinel_test.csv", "prob_sentinel_class_")
    alpha, y_alpha = _argmax_csv(pred / "preds_alpha_test.csv", "prob_alpha_class_")
    if not np.array_equal(y_true, y_alpha):
        raise SystemExit(f"{arm}/{scenario}: Sentinel and AlphaEarth labels differ")

    candidates = {"sentinel_expert": sentinel, "alphaearth_expert": alpha}

    # The candidate archive holds every meta-learner plus the convex late fusion.
    # It carries no parcel_id, so its alignment rests on row order; y_true is
    # therefore compared explicitly rather than assumed.
    archive = pred / "meta_test_probabilities_all_candidates.npz"
    with np.load(archive) as data:
        if not np.array_equal(data["y_true"], y_true):
            raise SystemExit(f"{arm}/{scenario}: {archive.name} is not row-aligned")
        for key in data.files:
            if key != "y_true":
                candidates[key] = data[key].argmax(axis=1)

    # The router is produced by E07, one gate after E05, so a scenario that has
    # just finished training has everything except this. Reporting the other
    # fifteen candidates then is far more useful than refusing to report at all.
    routing_path = (
        experiments / e07_dir / scenario / "predictions/e07_selected_test_routing.csv.gz"
    )
    router = None
    if routing_path.is_file():
        routing = pd.read_csv(
            routing_path, usecols=["true_label", "selected_router_prediction"]
        )
        if not np.array_equal(routing.true_label.to_numpy(), y_true):
            raise SystemExit(f"{arm}/{scenario}: router labels differ from E05")
        router = routing.selected_router_prediction.to_numpy()
        candidates["selected_router"] = router
    else:
        print(
            f"  note: {arm}/{scenario} has no router yet (E07 has not run);"
            " reporting every other candidate."
        )

    benchmark = P.candidate_benchmark(y_true=y_true, candidate_predictions=candidates)
    benchmark.insert(0, "scenario", scenario)
    benchmark.insert(0, "arm", arm)
    benchmark.insert(1, "replicate", replicate or "r1")

    stacker = pd.read_csv(
        pred / "preds_meta_fusion_test.csv", usecols=["pred_meta_fusion"]
    ).pred_meta_fusion.to_numpy()
    fused = {"late_fusion": candidates["global_late_fusion"], "stacker": stacker}
    if router is not None:
        fused["router"] = router
    split = P.complementarity(
        y_true=y_true, sentinel_pred=sentinel, alpha_pred=alpha, fused_pred=fused,
    )
    split = {"arm": arm, "replicate": replicate or "r1", "scenario": scenario, **split}
    return benchmark, pd.DataFrame([split])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", default="original", choices=list(ARM_ROOTS))
    parser.add_argument("--scenario", default=None, help="default: all three")
    parser.add_argument(
        "--experiments", default=str(HERE.parents[2] / "output" / "experiments")
    )
    parser.add_argument("--out", default=None, help="directory for the CSVs")
    parser.add_argument("--replicate", default="", help="r2, r3, ... (control arms only)")
    args = parser.parse_args()

    experiments = Path(args.experiments).resolve()
    scenarios = [args.scenario] if args.scenario else list(P.CLASS_ORDER)
    pd.set_option("display.width", 160)

    benchmarks, splits = [], []
    for scenario in scenarios:
        if args.replicate and not (experiments / arm_roots(args.arm, args.replicate)[0] / scenario).is_dir():
            print(f"  {args.arm} {args.replicate} has no {scenario}; skipped")
            continue
        benchmark, split = scenario_report(experiments, args.arm, scenario, args.replicate)
        benchmarks.append(benchmark)
        splits.append(split)

        print("=" * 78)
        print(f"{args.arm}{' ' + args.replicate if args.replicate else ''} / {scenario}   ({split.n.iloc[0]:,} test parcel-years)")
        print("=" * 78)
        print(benchmark.drop(columns=["arm", "replicate", "scenario"]).to_string(
            index=False, float_format=lambda v: f"{v:.4f}"))
        row = split.iloc[0]
        print(
            f"\n  both right {row.both_right_percent:6.2f}%   "
            f"only Sentinel (at risk) {row.at_risk_percent:6.2f}%   "
            f"only AlphaEarth (rescuable) {row.rescuable_percent:6.2f}%   "
            f"neither {row.neither_right_percent:6.2f}%"
        )
        print(f"  oracle hard selector would reach Macro-F1 {row.oracle_macro_f1:.4f}")
        print(f"\n  {'mechanism':<12} {'fixes':>8} {'of which AE':>12} "
              f"{'recalibration':>14} {'share':>7} {'harms':>8} {'of ceiling':>11}")
        # The router is missing until E07 has run for this arm and scenario.
        mechanisms = [
            name
            for name in ("late_fusion", "stacker", "router")
            if f"{name}_fixed_percent" in row.index
        ]
        for name in mechanisms:
            print(
                f"  {name:<12} {row[f'{name}_fixed_percent']:7.2f}% "
                f"{row[f'{name}_rescued_percent']:11.2f}% "
                f"{row[f'{name}_recalibration_percent']:13.2f}% "
                f"{row[f'{name}_recalibration_share_of_fixes_percent']:6.1f}% "
                f"{row[f'{name}_harmed_percent']:7.2f}% "
                f"{row[f'{name}_share_of_ceiling_percent']:10.1f}%"
            )
        print()

    if args.out:
        tag = f"_{args.replicate}" if args.replicate else ""
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        pd.concat(benchmarks, ignore_index=True).to_csv(
            out / f"arm_{args.arm}{tag}_candidate_benchmark.csv", index=False)
        pd.concat(splits, ignore_index=True).to_csv(
            out / f"arm_{args.arm}{tag}_complementarity.csv", index=False)
        print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
