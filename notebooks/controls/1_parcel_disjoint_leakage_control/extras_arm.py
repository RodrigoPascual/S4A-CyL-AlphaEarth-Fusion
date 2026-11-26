"""Per-crop scores and paired, parcel-clustered bootstrap intervals for one arm.

Two answers the review still needs, both computed from stored predictions and
therefore CPU-only:

* **Per-crop F1 by arm** (per-crop view). The parcel-fingerprint
  hypothesis predicts that leakage should help most where the label does not
  rotate, i.e. on the permanent crop. Grapes (code 330) is the only permanent
  class of the ten, so comparing its gain across arms A, B and C is the direct
  test.
* **95 % intervals for every Macro-F1 and every gain over Sentinel-2** (point 3). Rows are not independent: a physical parcel contributes one row per
  year, so the resampling unit is the parcel, not the row. The bootstrap is
  paired -- the same resample scores the expert and the fusion -- so the
  interval is for the gain itself, not for two marginal scores.

A Poisson bootstrap is used: each parcel draws a weight from Poisson(1), and a
row inherits the weight of its parcel. It is equivalent in the limit to the
multinomial resample and turns every replicate into a weighted confusion matrix,
which keeps a thousand replicates over a million rows to seconds per model.

    python extras_arm.py --arm original --out artifacts/p1_extras
    python extras_arm.py --arm parcel_disjoint --out artifacts/p1_extras
    python extras_arm.py --arm size_matched_leaky --out artifacts/p1_extras
"""

from __future__ import annotations

import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

CROP_NAMES = {
    110: "Wheat", 150: "Barley", 438: "Sunflower", 120: "Maize", 170: "Oats",
    160: "Rye", 330: "Grapes", 770: "Peas", 435: "Rapeseed", 510: "Potatoes",
}
PERMANENT = {330}
SCENARIOS = ("S1_Regional", "S2_Spatial", "S3_Temporal")


def load_report_arm():
    spec = importlib.util.spec_from_file_location("report_arm", HERE / "report_arm.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


R = load_report_arm()


def scenario_predictions(experiments: Path, arm: str, scenario: str, replicate: str = ""):
    """Every candidate's hard prediction, the labels, parcels and crop names."""
    e05_dir, e07_dir = R.arm_roots(arm, replicate)
    root = experiments / e05_dir / scenario
    pred = root / "predictions"
    sentinel, y = R._argmax_csv(pred / "preds_sentinel_test.csv", "prob_sentinel_class_")
    alpha, y_alpha = R._argmax_csv(pred / "preds_alpha_test.csv", "prob_alpha_class_")
    if not np.array_equal(y, y_alpha):
        raise SystemExit(f"{arm}/{scenario}: expert labels differ")
    models = {"sentinel_expert": sentinel, "alphaearth_expert": alpha}
    with np.load(pred / "meta_test_probabilities_all_candidates.npz") as data:
        if not np.array_equal(data["y_true"], y):
            raise SystemExit(f"{arm}/{scenario}: candidate archive is not row-aligned")
        for key in data.files:
            if key != "y_true":
                models[key] = data[key].argmax(axis=1)
    selected = pd.read_csv(pred / "preds_meta_fusion_test.csv", usecols=["pred_meta_fusion"])
    models["selected_stacker"] = selected.pred_meta_fusion.to_numpy()
    routing = experiments / e07_dir / scenario / "predictions/e07_selected_test_routing.csv.gz"
    if routing.is_file():
        frame = pd.read_csv(routing, usecols=["true_label", "selected_router_prediction"])
        if not np.array_equal(frame.true_label.to_numpy(), y):
            raise SystemExit(f"{arm}/{scenario}: router labels differ")
        models["selected_router"] = frame.selected_router_prediction.to_numpy()
    context = pd.read_csv(
        root / "diagnostics/e05_test_meta_context.csv.gz", usecols=["parcel_id", "true_label"]
    )
    if not np.array_equal(context.true_label.to_numpy(), y):
        raise SystemExit(f"{arm}/{scenario}: context is not row-aligned")
    parcels = pd.factorize(context.parcel_id.astype(str))[0]
    mapping = pd.read_csv(root / "reports/class_index_mapping.csv").sort_values("class_index")
    codes = mapping.class_original.astype(int).tolist()
    return y, models, parcels, codes


def f1_per_class(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm)
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, 2 * tp / denom, 0.0)


def confusion(y: np.ndarray, p: np.ndarray, k: int, w: np.ndarray | None = None) -> np.ndarray:
    return np.bincount(y * k + p, weights=w, minlength=k * k).reshape(k, k)


def per_class_table(arm, scenario, y, models, codes):
    k = len(codes)
    support = np.bincount(y, minlength=k)
    base = f1_per_class(confusion(y, models["sentinel_expert"], k))
    rows = []
    for name, p in models.items():
        f1 = f1_per_class(confusion(y, p, k))
        for i, code in enumerate(codes):
            rows.append({
                "arm": arm, "scenario": scenario, "model": name,
                "crop_code": code, "crop": CROP_NAMES.get(code, str(code)),
                "permanent": code in PERMANENT, "support": int(support[i]),
                "f1": f1[i], "f1_gain_vs_sentinel": f1[i] - base[i],
            })
    return rows


def bootstrap_table(arm, scenario, y, models, parcels, k, n_boot, seed):
    rng = np.random.default_rng(seed)
    n_parcels = parcels.max() + 1
    names = list(models)
    point = {m: f1_per_class(confusion(y, models[m], k)).mean() for m in names}
    draws = {m: np.empty(n_boot) for m in names}
    for b in range(n_boot):
        w = rng.poisson(1.0, n_parcels)[parcels].astype(np.float64)
        for m in names:
            draws[m][b] = f1_per_class(confusion(y, models[m], k, w)).mean()
    base = draws["sentinel_expert"]
    rows = []
    for m in names:
        gain = draws[m] - base
        right_s = models["sentinel_expert"] == y
        right_m = models[m] == y
        rows.append({
            "arm": arm, "scenario": scenario, "model": m,
            "macro_f1": point[m],
            "macro_f1_lo": np.percentile(draws[m], 2.5), "macro_f1_hi": np.percentile(draws[m], 97.5),
            "gain": point[m] - point["sentinel_expert"],
            "gain_lo": np.percentile(gain, 2.5), "gain_hi": np.percentile(gain, 97.5),
            "gain_bootstrap_sd": gain.std(ddof=1),
            "share_replicates_gain_positive": float((gain > 0).mean()),
            # McNemar's discordant pairs against the Sentinel-2 expert.
            "fixed_rows": int((~right_s & right_m).sum()),
            "broken_rows": int((right_s & ~right_m).sum()),
            "n_rows": int(len(y)), "n_parcels": int(n_parcels), "n_boot": n_boot,
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", required=True, choices=list(R.ARM_ROOTS))
    parser.add_argument("--scenario", default=None, help="default: all three")
    parser.add_argument("--experiments", default=str(HERE.parents[2] / "output" / "experiments"))
    parser.add_argument("--out", default=str(HERE / "artifacts" / "p1_extras"))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260930)
    parser.add_argument("--replicate", default="", help="r2, r3, ... (control arms only)")
    args = parser.parse_args()

    experiments = Path(args.experiments).resolve()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per_class, boot = [], []
    for scenario in ([args.scenario] if args.scenario else SCENARIOS):
        if args.replicate and not (experiments / R.arm_roots(args.arm, args.replicate)[0] / scenario).is_dir():
            print(f"{args.arm} {args.replicate} has no {scenario}; skipped")
            continue
        t0 = time.time()
        y, models, parcels, codes = scenario_predictions(experiments, args.arm, scenario, args.replicate)
        per_class += per_class_table(args.arm, scenario, y, models, codes)
        boot += bootstrap_table(args.arm, scenario, y, models, parcels, len(codes), args.n_boot, args.seed)
        grapes = [r for r in per_class if r["scenario"] == scenario and r["crop_code"] == 330
                  and r["model"] in ("selected_stacker", "selected_router", "global_late_fusion")]
        print(f"{args.arm}/{scenario}: {len(models)} models, {len(y):,} rows, "
              f"{parcels.max() + 1:,} parcels, {time.time() - t0:.0f}s")
        for r in grapes:
            print(f"   grapes F1 gain  {r['model']:<20s} {r['f1_gain_vs_sentinel']:+.4f}")
    suffix = (f"_{args.replicate}" if args.replicate else "") + (f"_{args.scenario}" if args.scenario else "")
    pd.DataFrame(per_class).to_csv(out / f"arm_{args.arm}_per_class{suffix}.csv", index=False)
    pd.DataFrame(boot).to_csv(out / f"arm_{args.arm}_bootstrap{suffix}.csv", index=False)
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
