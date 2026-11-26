"""Attribution control (i): would an expert that only knows *where* and *when* do as well?

AlphaEarth encodes place, and in Castilla y Leon place alone predicts crop composition.
Each null auxiliary expert below replaces AlphaEarth with something that carries
location and nothing else, is built from the same training split, and is then fused
with the same Sentinel-2 expert by the same mechanisms:

* ``null_tile_freq``        the crop frequency of the parcel's Sentinel-2 tile in training,
                            smoothed towards the global prior; an unseen tile (S2) gets
                            the prior.
* ``null_location_year``    HGB classifier on location and campaign year only: the tile
                            (categorical) and the row and column of the 3.66 km patch the
                            parcel lies in, i.e. its position on a 3.7 km grid. Exact
                            centroids are not in the processed splits.
* ``null_parcel_history``   the crops the same parcel had in its training years, smoothed
                            towards its patch, tile and the prior. It is a pure parcel
                            fingerprint: it knows nothing but the identity of the field,
                            and it is only informative where a test parcel recurs.

Fusions are fitted on validation exactly as in E05 (70/30 split, seed 42): the convex
late fusion (weight grid) and the HGB stacker with the configuration E05 selected for
the two-expert probability block. AlphaEarth goes through the same code as reference,
and a three-expert stacker (Sentinel-2 + null + AlphaEarth) measures what AlphaEarth
still adds once the location expert is given.

Inputs: the stored E05 expert predictions and meta-context of the arm (they fix the
row order of val and test) and the training split of the same arm.

    python null_expert_controls.py                         # arm A, three scenarios
    python null_expert_controls.py --scenario S1_Regional
    python null_expert_controls.py --arm parcel_disjoint \\
        --data-root <P1_ROOT>/_prepared_data/paired_fixed_test

The router (E07) needs a GPU, so it is not run here. ``--write-e07-roots`` writes, for
every null expert, an E05-shaped output root (``P2_E05_<null>_<arm>``) in which the
AlphaEarth predictions and AlphaEarth context columns are replaced by the null expert's;
The unchanged E07 is then run on those roots.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

import single_expert_controls as S

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
SCENARIO_DIRS = {"S1_Regional": "Escenario_1_Regional", "S2_Spatial": "Escenario_2_Spatial", "S3_Temporal": "Escenario_3_Temporal"}
TARGET_COL = "label_original_meta_sent"
KEY_COLS = ["parcel_id", "year", "tile_id_meta_sent", "patch_name_meta_sent"]
PRIOR_WEIGHT = 20.0      # pseudo-counts pulling a tile towards the prior, a patch towards its tile
HISTORY_WEIGHT = 2.0     # pseudo-counts pulling a parcel's history towards its patch
LATE_WEIGHTS = np.arange(0.0, 1.001, 0.01)


# ---------------------------------------------------------------- inputs
def add_patch_position(frame: pd.DataFrame) -> pd.DataFrame:
    """Row and column of the parcel's patch in its tile, from ``YYYY_TILE_patch_RR_CC.nc``."""
    rc = frame.patch_name_meta_sent.astype(str).str.extract(r"_patch_(\d+)_(\d+)")
    frame["patch_row"] = pd.to_numeric(rc[0], errors="coerce")
    frame["patch_col"] = pd.to_numeric(rc[1], errors="coerce")
    frame["patch_key"] = frame.tile_id_meta_sent.astype(str) + "_" + rc[0].fillna("?") + "_" + rc[1].fillna("?")
    return frame


def training_rows(data_root: Path, scenario: str, class_index: dict) -> pd.DataFrame:
    path = data_root / SCENARIO_DIRS[scenario] / "train_fused_clean.csv.gz"
    frame = (pl.scan_csv(path, schema_overrides={"parcel_id": pl.Utf8})
             .select(KEY_COLS + [TARGET_COL])
             .filter(pl.col(TARGET_COL).is_in(list(class_index)))
             .collect(engine="streaming").to_pandas())
    frame["y"] = frame[TARGET_COL].map(class_index).astype(int)
    return add_patch_position(frame)


def split_keys(root: Path, split: str) -> pd.DataFrame:
    ctx = pd.read_csv(root / "diagnostics" / f"e05_{split}_meta_context.csv.gz",
                      usecols=KEY_COLS + ["true_label"], dtype={"parcel_id": str})
    return add_patch_position(ctx)


# ---------------------------------------------------------------- the null experts
def _freq_table(train: pd.DataFrame, key: str, k: int) -> pd.DataFrame:
    return pd.crosstab(train[key], train.y).reindex(columns=range(k), fill_value=0).astype(float)


def _smoothed_lookup(queries: pd.Series, counts: pd.DataFrame, fallback: np.ndarray, weight: float) -> np.ndarray:
    """(counts + weight * fallback) / (n + weight), row by row; unseen keys get the fallback."""
    c = counts.reindex(queries.to_numpy()).to_numpy()
    c = np.nan_to_num(c, nan=0.0)
    return (c + weight * fallback) / (c.sum(axis=1, keepdims=True) + weight)


def _hierarchy(train: pd.DataFrame, o: pd.DataFrame, k: int) -> tuple[np.ndarray, np.ndarray]:
    prior = np.bincount(train.y, minlength=k) / len(train)
    tile = _smoothed_lookup(o.tile_id_meta_sent.astype(str), _freq_table(train.assign(t=train.tile_id_meta_sent.astype(str)), "t", k),
                            prior[None, :], PRIOR_WEIGHT)
    patch = _smoothed_lookup(o.patch_key, _freq_table(train, "patch_key", k), tile, PRIOR_WEIGHT)
    return tile, patch


def null_tile_freq(train, others, k):
    tiles = set(train.tile_id_meta_sent.astype(str))
    outs = [_hierarchy(train, o, k)[0] for o in others]
    info = {"tiles": len(tiles), "unseen_tile_share_test": float((~others[1].tile_id_meta_sent.astype(str).isin(tiles)).mean())}
    return outs, info


def null_location_year(train, others, k):
    cats = pd.Index(sorted(train.tile_id_meta_sent.astype(str).unique()))

    def features(f):
        code = cats.get_indexer(f.tile_id_meta_sent.astype(str)).astype(float)
        code[code < 0] = np.nan          # unseen tile -> missing
        return np.column_stack([code, f.patch_row, f.patch_col, f.year]).astype(float)

    model = HistGradientBoostingClassifier(loss="log_loss", learning_rate=0.1, max_iter=300, max_leaf_nodes=63,
                                           min_samples_leaf=50, categorical_features=[0],
                                           random_state=S.META_RANDOM_STATE)
    model.fit(features(train), train.y.to_numpy())
    return [model.predict_proba(features(o)) for o in others], {"n_iter": int(model.n_iter_)}


def null_parcel_history(train, others, k):
    history = _freq_table(train, "parcel_id", k)
    outs, seen = [], []
    for o in others:
        _, patch = _hierarchy(train, o, k)
        outs.append(_smoothed_lookup(o.parcel_id, history, patch, HISTORY_WEIGHT))
        seen.append(float(o.parcel_id.isin(history.index).mean()))
    return outs, {"rows_with_history_val": seen[0], "rows_with_history_test": seen[1]}


NULLS = {"null_tile_freq": null_tile_freq, "null_location_year": null_location_year,
         "null_parcel_history": null_parcel_history}


# ---------------------------------------------------------------- E05-shaped roots for E07
ALPHA_CONTEXT = ("alpha_pred", "alpha_conf", "alpha_margin", "alpha_entropy")
ALPHA_STD = ("alph_std_mean_all", "alph_std_max_all")


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copyfile(src, dst)


def write_e07_root(src: Path, dst: Path, probs: dict) -> None:
    """Copy of an E05 scenario root with the auxiliary expert replaced.

    E07 reads eight files. The Sentinel-2 predictions, the E05 candidate archive and
    the E05 benchmark are linked unchanged; the AlphaEarth predictions become the null
    expert's, and so do the AlphaEarth columns of the meta-context. The AlphaEarth
    within-parcel STD columns are zeroed, so no AlphaEarth information reaches the
    router through its context.
    """
    for rel in ("predictions/preds_sentinel_val.csv", "predictions/preds_sentinel_test.csv",
                "predictions/meta_test_probabilities_all_candidates.npz",
                "reports/benchmark_summary_test.csv", "reports/class_index_mapping.csv"):
        _link_or_copy(src / rel, dst / rel)
    for split, p in probs.items():
        ctx = pd.read_csv(src / "diagnostics" / f"e05_{split}_meta_context.csv.gz")
        frame = pd.DataFrame(p.astype(np.float32), columns=[f"prob_alpha_class_{c}" for c in range(p.shape[1])])
        frame["true_label"] = ctx.true_label.to_numpy()
        (dst / "predictions").mkdir(parents=True, exist_ok=True)
        frame.to_csv(dst / "predictions" / f"preds_alpha_{split}.csv", index=False)
        pred, conf, margin, ent = S.prob_diag(p)
        for col, values in zip(ALPHA_CONTEXT, (pred, conf, margin, ent)):
            if col in ctx.columns:
                ctx[col] = values
        for col in ALPHA_STD:
            if col in ctx.columns:
                ctx[col] = 0.0
        (dst / "diagnostics").mkdir(parents=True, exist_ok=True)
        ctx.to_csv(dst / "diagnostics" / f"e05_{split}_meta_context.csv.gz", index=False, compression="gzip")
    (dst / "P2_NULL_ROOT.json").write_text(json.dumps({"source": str(src), "replaced": "alphaearth"}, indent=1))


# ---------------------------------------------------------------- fusions
def late_fusion(ps_val, pa_val, ps_test, pa_test, y_val, idx_fit, idx_select, k):
    def best(ps, pa, y):
        scores = [S.macro_f1(y, (ps * w + pa * (1 - w)).argmax(1), k) for w in LATE_WEIGHTS]
        return float(LATE_WEIGHTS[int(np.argmax(scores))])
    w_fit = best(ps_val[idx_fit], pa_val[idx_fit], y_val[idx_fit])
    sel = S.macro_f1(y_val[idx_select], (ps_val[idx_select] * w_fit + pa_val[idx_select] * (1 - w_fit)).argmax(1), k)
    w_all = best(ps_val, pa_val, y_val)
    return sel, (ps_test * w_all + pa_test * (1 - w_all)).argmax(1), w_all


def with_third(frame: pd.DataFrame, pn: np.ndarray) -> pd.DataFrame:
    _, conf, margin, ent = S.prob_diag(pn)
    extra = {f"null_prob_{c}": pn[:, c] for c in range(pn.shape[1])}
    extra.update({"null_conf": conf, "null_margin": margin, "null_entropy": ent})
    return pd.concat([frame, pd.DataFrame(extra)], axis=1)


def run_scenario(args, scenario: str):
    t0 = time.time()
    e05_dir, _ = S.R.arm_roots(args.arm, args.replicate)
    root = Path(args.experiments).resolve() / e05_dir / scenario
    pred = root / "predictions"
    ps_val, y_val = S.prob_matrix(pred / "preds_sentinel_val.csv", "prob_sentinel_class_")
    pa_val, _ = S.prob_matrix(pred / "preds_alpha_val.csv", "prob_alpha_class_")
    ps_test, y_test = S.prob_matrix(pred / "preds_sentinel_test.csv", "prob_sentinel_class_")
    pa_test, _ = S.prob_matrix(pred / "preds_alpha_test.csv", "prob_alpha_class_")
    k = ps_val.shape[1]
    mapping = pd.read_csv(root / "reports" / "class_index_mapping.csv")
    class_index = dict(zip(mapping.class_original.astype(int), mapping.class_index.astype(int)))

    keys_val, keys_test = split_keys(root, "val"), split_keys(root, "test")
    assert np.array_equal(keys_val.true_label.to_numpy(), y_val) and np.array_equal(keys_test.true_label.to_numpy(), y_test)
    if args.smoke_rows:                  # code-path check only; the numbers mean nothing
        n = args.smoke_rows
        ps_val, pa_val, y_val, keys_val = ps_val[:n], pa_val[:n], y_val[:n], keys_val.iloc[:n].reset_index(drop=True)
        ps_test, pa_test, y_test, keys_test = ps_test[:n], pa_test[:n], y_test[:n], keys_test.iloc[:n].reset_index(drop=True)
    train = training_rows(Path(args.data_root), scenario, class_index)
    shared = keys_test.parcel_id.isin(set(train.parcel_id)).mean()
    print(f"{args.arm}/{scenario}: train {len(train):,}, val {len(y_val):,}, test {len(y_test):,}; "
          f"test rows whose parcel is in training {shared:.1%}; patch parsed {train.patch_row.notna().mean():.1%}"
          f"  ({time.time() - t0:.0f}s)")

    idx_fit, idx_select = train_test_split(np.arange(len(y_val)), test_size=S.META_SELECT_SIZE,
                                           random_state=S.META_RANDOM_STATE, stratify=y_val)
    chosen = json.loads((root / "reports" / "hgb_selected_hyperparameters.json").read_text())["probs"]
    base = S.macro_f1(y_test, ps_test.argmax(1), k)
    rows, preds = [], {"sentinel_expert": ps_test.argmax(1)}

    def record(aux, mechanism, sel, test_pred, extra=None):
        preds[f"{mechanism}__{aux}"] = test_pred
        score = S.macro_f1(y_test, test_pred, k)
        rows.append({"arm": args.arm, "scenario": scenario, "auxiliary": aux, "mechanism": mechanism,
                     "val_select_macro_f1": sel, "macro_f1_test": score, "gain_vs_sentinel": score - base,
                     **(extra or {})})
        print(f"   {mechanism:<28s} {aux:<20s} test {score:.6f}  gain {score - base:+.4f}  ({time.time() - t0:.0f}s)")

    X_sa_val, X_sa_test = S.two_expert_frame(ps_val, pa_val), S.two_expert_frame(ps_test, pa_test)
    auxiliaries = {"alphaearth": (pa_val, pa_test, {})}
    for name, fn in NULLS.items():
        (pn_val, pn_test), info = fn(train, [keys_val, keys_test], k)
        auxiliaries[name] = (pn_val, pn_test, info)
        print(f"   built {name} {info}  ({time.time() - t0:.0f}s)")
        if args.write_e07_roots:
            dst = Path(args.experiments).resolve() / f"P2_E05_{name}_{args.arm}" / scenario
            write_e07_root(root, dst, {"val": pn_val, "test": pn_test})
            print(f"   wrote E07 input root {dst}")

    for aux, (pv, pt, info) in auxiliaries.items():
        record(aux, "alone", S.macro_f1(y_val[idx_select], pv[idx_select].argmax(1), k), pt.argmax(1),
               {"info": json.dumps(info)})
        sel, lf_pred, w = late_fusion(ps_val, pv, ps_test, pt, y_val, idx_fit, idx_select, k)
        record(aux, "late_fusion", sel, lf_pred, {"w_sentinel": w})
        if args.skip_stackers:
            continue
        Xv, Xt = S.two_expert_frame(ps_val, pv), S.two_expert_frame(ps_test, pt)
        model = S.hgb(chosen).fit(Xv.iloc[idx_fit], y_val[idx_fit])
        sel = S.macro_f1(y_val[idx_select], model.predict(Xv.iloc[idx_select]), k)
        record(aux, "hgb_stacker", sel, S.hgb(chosen).fit(Xv, y_val).predict(Xt))
        if aux != "alphaearth":
            Xv3, Xt3 = with_third(X_sa_val, pv), with_third(X_sa_test, pt)
            model = S.hgb(chosen).fit(Xv3.iloc[idx_fit], y_val[idx_fit])
            sel = S.macro_f1(y_val[idx_select], model.predict(Xv3.iloc[idx_select]), k)
            record(aux, "hgb_stacker_plus_alphaearth", sel, S.hgb(chosen).fit(Xv3, y_val).predict(Xt3))

    parcels = pd.factorize(keys_test.parcel_id)[0]
    boot = pd.DataFrame(S.EXTRAS.bootstrap_table(args.arm, scenario, y_test, preds, parcels, k, args.n_boot, 20261001))
    return pd.DataFrame(rows), boot


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", default="original", choices=list(S.R.ARM_ROOTS))
    parser.add_argument("--scenario", default=None)
    parser.add_argument("--replicate", default="")
    parser.add_argument("--experiments", default=str(PROJECT / "output" / "experiments"))
    parser.add_argument("--data-root", default=str(PROJECT / "data" / "02_processed_v3_clean_taxonomy"),
                        help="folder holding Escenario_*/train_fused_clean.csv.gz of this arm")
    parser.add_argument("--out", default=str(HERE / "artifacts"))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--skip-stackers", action="store_true", help="experts and late fusion only (quick check)")
    parser.add_argument("--write-e07-roots", action="store_true", help="write E05-shaped roots for the router run")
    parser.add_argument("--smoke-rows", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.arm + (f"_{args.replicate}" if args.replicate else "")
    for scenario in ([args.scenario] if args.scenario else S.SCENARIOS):
        scores, boot = run_scenario(args, scenario)
        scores.to_csv(out / f"null_expert_{tag}_{scenario}_scores.csv", index=False)
        boot.to_csv(out / f"null_expert_{tag}_{scenario}_bootstrap.csv", index=False)
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
