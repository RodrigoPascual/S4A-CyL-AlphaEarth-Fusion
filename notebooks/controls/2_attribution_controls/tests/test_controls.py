"""Small synthetic checks of the attribution controls; no campaign data needed."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import null_expert_controls as N  # noqa: E402
import single_expert_controls as S  # noqa: E402


def _miscalibrated(n=20000, k=4, temperature=2.5, seed=0):
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, 2, (n, k))
    true_logp = log_softmax(logits, axis=1)
    # labels drawn from the calibrated distribution, so the right temperature is known
    u = rng.random(n)[:, None]
    y = (np.exp(true_logp).cumsum(axis=1) < u).sum(axis=1).clip(0, k - 1)
    return true_logp * temperature, y   # an over-confident expert


def test_temperature_is_recovered():
    logp, y = _miscalibrated()
    t, b = S.fit_temperature_bias(logp, y)
    assert abs(t - 2.5) < 0.15
    assert np.all(np.abs(b) < 0.1)


def test_threshold_bias_never_lowers_macro_f1_on_its_own_data():
    logp, y = _miscalibrated()
    logp[:, 0] += 1.5                      # a biased decision towards class 0
    k = logp.shape[1]
    before = S.macro_f1(y, logp.argmax(1), k)
    b = S.tune_threshold_bias(logp, y)
    after = S.macro_f1(y, (logp + b).argmax(1), k)
    assert after >= before
    assert b[0] < 0                        # it learns to pull class 0 back


def test_threshold_fast_path_matches_full_argmax():
    logp, y = _miscalibrated(n=3000)
    b = S.tune_threshold_bias(logp, y, sweeps=1)
    pred = (logp + b).argmax(1)
    assert S.macro_f1(y, pred, logp.shape[1]) >= S.macro_f1(y, logp.argmax(1), logp.shape[1])


def test_patch_position_is_parsed():
    f = pd.DataFrame({"tile_id_meta_sent": ["30TVM", "30TUM"],
                      "patch_name_meta_sent": ["2020_30TVM_patch_06_25.nc", "2022_30TUM_patch_24_02.nc"]})
    out = N.add_patch_position(f)
    assert out.patch_row.tolist() == [6, 24]
    assert out.patch_col.tolist() == [25, 2]
    assert out.patch_key.tolist() == ["30TVM_06_25", "30TUM_24_02"]


def test_parcel_history_falls_back_and_memorises():
    k = 3
    train = pd.DataFrame({
        "parcel_id": ["a", "a", "a", "b"], "year": [2020, 2021, 2022, 2020],
        "tile_id_meta_sent": ["T1"] * 4,
        "patch_name_meta_sent": ["2020_T1_patch_01_01.nc"] * 3 + ["2020_T1_patch_02_02.nc"],
        "y": [2, 2, 2, 0],
    })
    train = N.add_patch_position(train)
    query = N.add_patch_position(pd.DataFrame({
        "parcel_id": ["a", "z"], "year": [2023, 2023], "tile_id_meta_sent": ["T1", "T9"],
        "patch_name_meta_sent": ["2023_T1_patch_01_01.nc", "2023_T9_patch_05_05.nc"],
    }))
    outs, info = N.null_parcel_history(train, [query, query], k)
    p = outs[0]
    assert np.allclose(p.sum(axis=1), 1.0)
    assert p[0].argmax() == 2                         # parcel a was always class 2
    prior = np.bincount(train.y, minlength=k) / len(train)
    assert np.allclose(p[1], prior)                   # unseen parcel, tile and patch -> prior


def test_e07_root_replaces_only_the_auxiliary_expert(tmp_path):
    src, dst = tmp_path / "e05" / "S1_Regional", tmp_path / "null" / "S1_Regional"
    for sub in ("predictions", "diagnostics", "reports"):
        (src / sub).mkdir(parents=True)
    y = np.array([0, 1, 1])
    for split in ("val", "test"):
        pd.DataFrame({"prob_sentinel_class_0": [.9, .2, .1], "prob_sentinel_class_1": [.1, .8, .9], "true_label": y}) \
            .to_csv(src / "predictions" / f"preds_sentinel_{split}.csv", index=False)
        pd.DataFrame({"true_label": y, "alpha_conf": [.7, .7, .7], "alph_std_mean_all": [3., 3., 3.], "sent_conf": [.9, .8, .9]}) \
            .to_csv(src / "diagnostics" / f"e05_{split}_meta_context.csv.gz", index=False, compression="gzip")
    np.savez(src / "predictions" / "meta_test_probabilities_all_candidates.npz", y_true=y)
    for name in ("benchmark_summary_test.csv", "class_index_mapping.csv"):
        (src / "reports" / name).write_text("a\n1\n")
    p = np.array([[.6, .4], [.3, .7], [.5, .5]])
    N.write_e07_root(src, dst, {"val": p, "test": p})
    alpha = pd.read_csv(dst / "predictions" / "preds_alpha_test.csv")
    assert np.allclose(alpha[["prob_alpha_class_0", "prob_alpha_class_1"]].to_numpy(), p)
    ctx = pd.read_csv(dst / "diagnostics" / "e05_test_meta_context.csv.gz")
    assert np.allclose(ctx.alpha_conf, p.max(axis=1))
    assert (ctx.alph_std_mean_all == 0).all()
    assert np.allclose(ctx.sent_conf, [.9, .8, .9])               # Sentinel-2 context untouched
    assert (dst / "predictions" / "preds_sentinel_val.csv").read_text() == (src / "predictions" / "preds_sentinel_val.csv").read_text()
