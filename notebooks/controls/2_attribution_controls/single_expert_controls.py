"""Attribution control (ii): how much of the stacking gain is recalibration of Sentinel-2.

Macro-F1 is very sensitive to per-class decision thresholds, so a stacker can raise it
by recalibrating the Sentinel-2 expert alone, without any information from AlphaEarth.
These controls measure that share. All of them are fitted on the validation set the E05
stacker sees, with the same split (70 % fit, 30 % select, stratified, seed 42):

* ``sentinel_temperature_bias``  a temperature and a per-class bias on the Sentinel-2
  log-probabilities, fitted by log loss (the textbook post-hoc calibration);
* ``sentinel_threshold_bias``    a per-class bias tuned directly for Macro-F1 by
  coordinate ascent, i.e. the decision thresholds a stacker could learn;
* ``hgb_sentinel_only``          the E05 HGB stacker, same grid and same selection, on
  the Sentinel-2 block alone.

``hgb_probs_check`` refits the two-expert HGB stacker with the configuration E05
selected. It must reproduce E05's ``hgb_probs`` test score; if it does, every number
here is directly comparable with the E05 benchmark.

The share of the stacking gain that needs AlphaEarth is then
``hgb_probs - hgb_sentinel_only``, with a paired, parcel-clustered bootstrap interval.

    python single_expert_controls.py                      # arm A, three scenarios
    python single_expert_controls.py --scenario S1_Regional
    python single_expert_controls.py --arm parcel_disjoint
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils import resample

HERE = Path(__file__).resolve().parent
P1_DIR = HERE.parent / "1_parcel_disjoint_leakage_control"
SCENARIOS = ("S1_Regional", "S2_Spatial", "S3_Temporal")
EPS = 1e-12

# E05 settings (03_E05_contextual_meta_learner_benchmark_clean_taxonomy.ipynb).
META_SELECT_SIZE = 0.30
META_RANDOM_STATE = 42
HGB_TUNE_MAX_FIT_ROWS = 800_000
HGB_GRID = [
    {"learning_rate": lr, "max_iter": it, "max_leaf_nodes": lv, "min_samples_leaf": ml, "l2_regularization": l2}
    for lr, it, lv, ml, l2 in [
        (0.03, 220, 31, 20, 0.0), (0.05, 180, 31, 20, 0.1), (0.06, 160, 63, 20, 0.1),
        (0.08, 130, 31, 30, 0.5), (0.04, 220, 63, 30, 1.0), (0.06, 180, 127, 40, 1.0),
        (0.08, 140, 63, 50, 2.0), (0.03, 260, 127, 50, 2.0),
    ]
]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


EXTRAS = _load("extras_arm", P1_DIR / "extras_arm.py")
R = EXTRAS.R


# ---------------------------------------------------------------- features, as in E05
def prob_matrix(path: Path, prefix: str) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_csv(path)
    cols = sorted([c for c in frame.columns if c.startswith(prefix)], key=lambda c: int(c.rsplit("_", 1)[-1]))
    return frame[cols].to_numpy(dtype=np.float64), frame["true_label"].to_numpy(dtype=int)


def prob_diag(probs: np.ndarray):
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    top2 = np.partition(probs, -2, axis=1)[:, -2:]
    margin = top2[:, 1] - top2[:, 0]
    entropy = -(probs * np.log(probs + EPS)).sum(axis=1) / np.log(probs.shape[1])
    return pred, conf, margin, entropy


def two_expert_frame(ps: np.ndarray, pa: np.ndarray) -> pd.DataFrame:
    """E05 ``build_meta_frame(..., include_context=False)``, column for column."""
    pred_s, conf_s, margin_s, ent_s = prob_diag(ps)
    pred_a, conf_a, margin_a, ent_a = prob_diag(pa)
    data = {}
    for k in range(ps.shape[1]):
        data[f"sent_prob_{k}"] = ps[:, k]
        data[f"alpha_prob_{k}"] = pa[:, k]
        data[f"prob_diff_{k}"] = pa[:, k] - ps[:, k]
    data.update({
        "sent_conf": conf_s, "alpha_conf": conf_a,
        "sent_margin": margin_s, "alpha_margin": margin_a,
        "sent_entropy": ent_s, "alpha_entropy": ent_a,
        "conf_gap_alpha_minus_sent": conf_a - conf_s,
        "entropy_gap_alpha_minus_sent": ent_a - ent_s,
        "experts_agree": (pred_s == pred_a).astype(float),
    })
    return pd.DataFrame(data)


def sentinel_frame(ps: np.ndarray) -> pd.DataFrame:
    """The Sentinel-2 block of the same frame: its probabilities and their summaries."""
    _, conf, margin, ent = prob_diag(ps)
    data = {f"sent_prob_{k}": ps[:, k] for k in range(ps.shape[1])}
    data.update({"sent_conf": conf, "sent_margin": margin, "sent_entropy": ent})
    return pd.DataFrame(data)


def stratified_ids(y: np.ndarray, cap: int, seed: int) -> np.ndarray:
    ids = np.arange(len(y))
    if cap and len(ids) > cap:
        ids = resample(ids, replace=False, n_samples=cap, random_state=seed, stratify=y)
    return np.asarray(ids)


def macro_f1(y: np.ndarray, pred: np.ndarray, k: int) -> float:
    return float(EXTRAS.f1_per_class(EXTRAS.confusion(y, pred, k)).mean())


# ---------------------------------------------------------------- calibration controls
def fit_temperature_bias(logp: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Minimise the log loss of softmax(logp / T + b) over T > 0 and b (b_0 fixed at 0)."""
    k = logp.shape[1]
    rows = np.arange(len(y))

    def loss(theta):
        t = np.exp(theta[0])
        b = np.concatenate([[0.0], theta[1:]])
        z = logp / t + b
        ls = log_softmax(z, axis=1)
        p = np.exp(ls)
        nll = -ls[rows, y].mean()
        # gradients
        g = p.copy()
        g[rows, y] -= 1.0
        g /= len(y)
        grad_b = g.sum(axis=0)[1:]
        grad_logt = -(g * logp).sum() / t
        return nll, np.concatenate([[grad_logt], grad_b])

    res = minimize(loss, np.zeros(k), jac=True, method="L-BFGS-B")
    return float(np.exp(res.x[0])), np.concatenate([[0.0], res.x[1:]])


def tune_threshold_bias(logp: np.ndarray, y: np.ndarray, sweeps: int = 3) -> np.ndarray:
    """Per-class additive bias on log-probabilities, coordinate ascent on Macro-F1."""
    n, k = logp.shape
    rows = np.arange(n)
    b = np.zeros(k)
    grid = np.round(np.arange(-3.0, 3.0001, 0.05), 4)
    best = macro_f1(y, (logp + b).argmax(axis=1), k)
    for _ in range(sweeps):
        improved = False
        for c in range(k):
            # Only b_c moves: the decision is class c against the best of the others.
            z = logp + b
            z[:, c] = -np.inf
            other = z.argmax(axis=1)
            other_score = z[rows, other]
            keep = b[c]
            for v in grid:
                score = macro_f1(y, np.where(logp[:, c] + v > other_score, c, other), k)
                if score > best + 1e-9:
                    best, keep, improved = score, v, True
            b[c] = keep
        if not improved:
            break
    return b


# ---------------------------------------------------------------- HGB, as in E05
def hgb(params: dict) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(loss="log_loss", random_state=META_RANDOM_STATE, **params)


def tune_hgb(X_val, y_val, idx_fit, idx_select, k):
    fit_ids = idx_fit[stratified_ids(y_val[idx_fit], HGB_TUNE_MAX_FIT_ROWS, META_RANDOM_STATE)]
    best, rows = None, []
    for cid, params in enumerate(HGB_GRID, start=1):
        model = hgb(params).fit(X_val.iloc[fit_ids], y_val[fit_ids])
        score = macro_f1(y_val[idx_select], model.predict(X_val.iloc[idx_select]), k)
        rows.append({"config_id": cid, "val_select_macro_f1": score, **params})
        if best is None or score > best[0]:
            best = (score, params)
    return best, rows


# ---------------------------------------------------------------- one scenario
def run_scenario(experiments: Path, arm: str, scenario: str, n_boot: int, replicate: str = ""):
    t0 = time.time()
    e05_dir, _ = R.arm_roots(arm, replicate)
    root = experiments / e05_dir / scenario
    pred = root / "predictions"
    ps_val, y_val = prob_matrix(pred / "preds_sentinel_val.csv", "prob_sentinel_class_")
    pa_val, y_val_a = prob_matrix(pred / "preds_alpha_val.csv", "prob_alpha_class_")
    ps_test, y_test = prob_matrix(pred / "preds_sentinel_test.csv", "prob_sentinel_class_")
    pa_test, y_test_a = prob_matrix(pred / "preds_alpha_test.csv", "prob_alpha_class_")
    assert np.array_equal(y_val, y_val_a) and np.array_equal(y_test, y_test_a)
    k = ps_val.shape[1]
    idx_fit, idx_select = train_test_split(
        np.arange(len(y_val)), test_size=META_SELECT_SIZE, random_state=META_RANDOM_STATE, stratify=y_val)
    print(f"{arm}/{scenario}: val {len(y_val):,} (fit {len(idx_fit):,}, select {len(idx_select):,}), test {len(y_test):,}")

    rows, preds = [], {}

    def record(name, val_select, test_pred, extra=None):
        preds[name] = test_pred
        rows.append({"arm": arm, "scenario": scenario, "candidate": name,
                     "val_select_macro_f1": val_select, "macro_f1_test": macro_f1(y_test, test_pred, k),
                     **(extra or {})})
        print(f"   {name:<28s} select {val_select:.4f}   test {rows[-1]['macro_f1_test']:.6f}   ({time.time() - t0:.0f}s)")

    logp_val, logp_test = np.log(ps_val + EPS), np.log(ps_test + EPS)
    record("sentinel_expert", macro_f1(y_val[idx_select], ps_val[idx_select].argmax(1), k), ps_test.argmax(1))

    # temperature and per-class bias, by log loss
    t_fit, b_fit = fit_temperature_bias(logp_val[idx_fit], y_val[idx_fit])
    sel = macro_f1(y_val[idx_select], (logp_val[idx_select] / t_fit + b_fit).argmax(1), k)
    t_all, b_all = fit_temperature_bias(logp_val, y_val)
    record("sentinel_temperature_bias", sel, (logp_test / t_all + b_all).argmax(1),
           {"temperature": t_all, "bias": json.dumps(np.round(b_all, 4).tolist())})

    # per-class decision bias, tuned for Macro-F1
    b_fit = tune_threshold_bias(logp_val[idx_fit], y_val[idx_fit])
    sel = macro_f1(y_val[idx_select], (logp_val[idx_select] + b_fit).argmax(1), k)
    b_all = tune_threshold_bias(logp_val, y_val)
    record("sentinel_threshold_bias", sel, (logp_test + b_all).argmax(1),
           {"bias": json.dumps(np.round(b_all, 4).tolist())})

    # the E05 HGB stacker on the Sentinel-2 block alone, full grid and selection
    Xs_val, Xs_test = sentinel_frame(ps_val), sentinel_frame(ps_test)
    (sel, params), grid_rows = tune_hgb(Xs_val, y_val, idx_fit, idx_select, k)
    model = hgb(params).fit(Xs_val, y_val)
    record("hgb_sentinel_only", sel, model.predict(Xs_test), {"selected_config": json.dumps(params, sort_keys=True)})

    # reproduction check: the two-expert HGB stacker with E05's selected configuration
    chosen = json.loads((root / "reports" / "hgb_selected_hyperparameters.json").read_text())["probs"]
    X2_val, X2_test = two_expert_frame(ps_val, pa_val), two_expert_frame(ps_test, pa_test)
    model2 = hgb(chosen).fit(X2_val, y_val)
    canonical = pd.read_csv(root / "reports" / "meta_model_test_metrics.csv").set_index("candidate")
    e05_score = float(canonical.loc["hgb_probs", "macro_f1_test"])
    record("hgb_probs_check", np.nan, model2.predict(X2_test),
           {"selected_config": json.dumps(chosen, sort_keys=True), "e05_macro_f1_test": e05_score})
    print(f"   reproduction of E05 hgb_probs: {rows[-1]['macro_f1_test']:.6f} vs {e05_score:.6f}")

    # paired, parcel-clustered bootstrap of every gain over Sentinel-2 and of the
    # AlphaEarth share (two-expert minus Sentinel-only stacker)
    context = pd.read_csv(root / "diagnostics/e05_test_meta_context.csv.gz", usecols=["parcel_id", "true_label"])
    assert np.array_equal(context.true_label.to_numpy(), y_test)
    parcels = pd.factorize(context.parcel_id.astype(str))[0]
    boot_models = {"sentinel_expert": preds["sentinel_expert"], **{m: p for m, p in preds.items() if m != "sentinel_expert"}}
    boot = pd.DataFrame(EXTRAS.bootstrap_table(arm, scenario, y_test, boot_models, parcels, k, n_boot, 20261001))
    rng = np.random.default_rng(20261001)
    n_parcels = parcels.max() + 1
    diff = np.empty(n_boot)
    for b in range(n_boot):
        w = rng.poisson(1.0, n_parcels)[parcels].astype(np.float64)
        f2 = EXTRAS.f1_per_class(EXTRAS.confusion(y_test, preds["hgb_probs_check"], k, w)).mean()
        f1s = EXTRAS.f1_per_class(EXTRAS.confusion(y_test, preds["hgb_sentinel_only"], k, w)).mean()
        diff[b] = f2 - f1s
    point = macro_f1(y_test, preds["hgb_probs_check"], k) - macro_f1(y_test, preds["hgb_sentinel_only"], k)
    attribution = {
        "arm": arm, "scenario": scenario,
        "stacking_gain": macro_f1(y_test, preds["hgb_probs_check"], k) - macro_f1(y_test, preds["sentinel_expert"], k),
        "recalibration_gain": macro_f1(y_test, preds["hgb_sentinel_only"], k) - macro_f1(y_test, preds["sentinel_expert"], k),
        "alphaearth_gain": point,
        "alphaearth_gain_lo": float(np.percentile(diff, 2.5)), "alphaearth_gain_hi": float(np.percentile(diff, 97.5)),
        "n_boot": n_boot,
    }
    attribution["alphaearth_share_of_stacking_gain"] = point / attribution["stacking_gain"]
    print(f"   stacking gain {attribution['stacking_gain']:+.4f} = recalibration {attribution['recalibration_gain']:+.4f}"
          f" + AlphaEarth {point:+.4f} [{attribution['alphaearth_gain_lo']:+.4f}, {attribution['alphaearth_gain_hi']:+.4f}]")
    grid = pd.DataFrame(grid_rows).assign(arm=arm, scenario=scenario, candidate="hgb_sentinel_only")
    return pd.DataFrame(rows), boot, pd.DataFrame([attribution]), grid


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", default="original", choices=list(R.ARM_ROOTS))
    parser.add_argument("--scenario", default=None, help="default: all three")
    parser.add_argument("--replicate", default="")
    parser.add_argument("--experiments", default=str(HERE.parents[2] / "output" / "experiments"))
    parser.add_argument("--out", default=str(HERE / "artifacts"))
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    experiments = Path(args.experiments).resolve()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.arm + (f"_{args.replicate}" if args.replicate else "")
    for scenario in ([args.scenario] if args.scenario else SCENARIOS):
        scores, boot, attribution, grid = run_scenario(experiments, args.arm, scenario, args.n_boot, args.replicate)
        stem = f"single_expert_{tag}_{scenario}"
        scores.to_csv(out / f"{stem}_scores.csv", index=False)
        boot.to_csv(out / f"{stem}_bootstrap.csv", index=False)
        attribution.to_csv(out / f"{stem}_attribution.csv", index=False)
        grid.to_csv(out / f"{stem}_hgb_grid.csv", index=False)
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
