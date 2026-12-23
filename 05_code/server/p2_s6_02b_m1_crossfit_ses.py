# p2_s6_02b_m1_crossfit_ses.py
# VERSION_TAG: P2_S6_02B_V1 (2026-12-14)
# COPY of the registered p2_s6_02_m1_crossfit.py (SHA-256 6b360ec2...) for the registered SES
# sensitivity models (trained after registration). Only differences: (1) --in_dir and --out_root
# arguments override IN_DIR and OUT_ROOT; (2) VARIANT_DROP has the keys sesHisced and escs (no drop);
# (3) VERSION_TAG and script name. Model, tuning, seeds and predictions are unchanged.
# Project pisa_idn_xai, P2 (p2_crosscycle), stage S6, part 2: source models of 2022.
# Model: M1 of P1 (registered OSF zkcja, LightGBM ordinal by cumulative decomposition). The
# blocks "preprocessing", "METRIC LIBRARY" and "M1 LIBRARY" are copied byte for byte from
# p1_withincycle/05_code/server/s6_03_p1_m1_lgbm_ordinal.py (VERSION_TAG S6_03_V3).
# Design (research_notes P2 section 6, D47): per country and domain, cross-fitting with 5
# folds by school (fold files from p2_s6_01), repeat r = 1 primary, r = 2..5 split sensitivity.
# Per (country, repeat, outer fold): preprocessing state fitted on the 2022 outer training
# schools; M1 tuning per domain with the inner 3-fold school CV on the 10 stacked PVs (P1
# protocol); final binary models per PV on the whole outer training fold; predictions for the
# 2022 test fold (out-of-fold) and, with the same fitted state and models, for all 2025
# students (features only). All models are saved; SHA-256 hashes of every file.
# BLIND TO 2025 LABELS (D33): this script never opens a 2025 file with plausible values; it
# reads only p2_features25_<CNT>.parquet (built from the no-PV extract). The summary mode
# computes metrics for 2022 only and hashes the 2025 prediction files without summarising them.
# Sensitivity variants (D37): --drop removes raw features before preprocessing and --tag
# writes to a separate folder (noG: ST004D01T; noSch: school features; noGSch: both).
# Modes:
#   worker:    --country IDN --repeat r --fold f [--pvs 1,...,10] [--drop ...] [--tag ...]
#   summarize: --summarize --country IDN --repeat r [--tag ...]
# Run example: /opt/conda/bin/python p2_s6_02_m1_crossfit.py --country IDN --repeat 1 --fold 0 --threads 8
import os
import sys
import json
import time
import hashlib
import argparse
import platform
import numpy as np
import pandas as pd
import scipy
from scipy import stats
import lightgbm as lgb

IN_DIR = "/home/jovyan/0_azm/PISA/code/out/p2_s6_01"
OUT_ROOT = "/home/jovyan/0_azm/PISA/code/out/p2_s6_02"
VERSION_TAG = "P2_S6_02B_V1"
DOMAINS = ["READ", "MATH"]
M_PV = 10
N_FOLDS = 5
SCH_FEATS = ["SC001Q01TA", "SC013Q01TA", "EDULEAD", "ENCOURPG", "NEGSCLIM", "STDTEST", "TDTEST",
             "ALLACTIV", "DIGPREP", "STAFFSHORT", "EDUSHORT", "SC003Q01TA"]
VARIANT_DROP = {"": [], "noG": ["ST004D01T"], "noSch": SCH_FEATS, "noGSch": ["ST004D01T"] + SCH_FEATS,
                "sesHisced": [], "escs": []}

# ---- preprocessing (verbatim from s6_01_p1_data_folds.py) ----
NOMINAL = {"ISCEDP": ["244", "344", "354"],
           "HOMELANG": ["indonesian", "local", "other"],
           "SC013Q01TA": ["1", "2"],
           "ST004D01T": ["2", "1"]}
MISS_IND_THRESHOLD = 0.01


def fit_prep(X, tr, nominal, standardize):
    """X: DataFrame of raw features (numeric as float with NaN; nominal as str with NaN).
    tr: boolean mask of training rows. Returns a state dict; nothing from test rows is used."""
    Xt = X.loc[tr]
    state = {"num": [], "median": {}, "miss_ind": [], "nom": {}, "mean": {}, "sd": {},
             "standardize": bool(standardize)}
    for c in X.columns:
        if c in nominal:
            levels = list(nominal[c])
            col = Xt[c]
            if col.isna().any():
                levels = levels + ["missing"]
            present = [lv for lv in levels if ((col.fillna("missing") == lv).sum() > 0)]
            ref = present[0]
            state["nom"][c] = {"ref": ref, "dummies": [lv for lv in present if lv != ref]}
        else:
            state["num"].append(c)
            v = Xt[c].to_numpy(dtype=float)
            med = float(np.nanmedian(v)) if np.isfinite(v).any() else 0.0
            state["median"][c] = med
            if np.mean(np.isnan(v)) > MISS_IND_THRESHOLD:
                state["miss_ind"].append(c)
            vi = np.where(np.isnan(v), med, v)
            state["mean"][c] = float(vi.mean())
            sd = float(vi.std(ddof=1))
            state["sd"][c] = sd if sd > 0 else 1.0
    return state


def apply_prep(X, state):
    cols = []
    names = []
    for c in state["num"]:
        v = X[c].to_numpy(dtype=float)
        vi = np.where(np.isnan(v), state["median"][c], v)
        if state["standardize"]:
            vi = (vi - state["mean"][c]) / state["sd"][c]
        cols.append(vi)
        names.append(c)
    for c in state["miss_ind"]:
        cols.append(np.isnan(X[c].to_numpy(dtype=float)).astype(float))
        names.append(c + "__miss")
    for c, info in state["nom"].items():
        col = X[c].fillna("missing").to_numpy()
        for lv in info["dummies"]:
            cols.append((col == lv).astype(float))
            names.append(c + "__" + lv)
    return np.column_stack(cols).astype(np.float32 if not state["standardize"] else np.float64), names

# ---- metric library (verbatim from s6_02_p1_metrics.py) ----
# ======================= BEGIN METRIC LIBRARY =======================
G_REP = 80
FAY_K = 0.5
N_CLASS = 5
RISK_MAX_CLASS = 2
NU_COM = 80.0       # complete-data df for Barnard-Rubin: number of BRR replicates (variance zones)
ECE_BINS = 10


def fay_var(theta):
    """theta: array (..., G + 1); column 0 full-sample estimate. Fay BRR variance.
    Replicates with NaN are dropped; divisor uses the number of valid replicates.
    Returns (variance, n_dropped)."""
    theta = np.asarray(theta, dtype=float)
    full = theta[..., 0]
    rep = theta[..., 1:]
    ok = np.isfinite(rep)
    nvalid = ok.sum(axis=-1)
    dev = np.where(ok, (rep - full[..., None]) ** 2, 0.0)
    var = dev.sum(axis=-1) / (np.maximum(nvalid, 1) * (1.0 - FAY_K) ** 2)
    var = np.where(np.isfinite(full) & (nvalid > 0), var, np.nan)
    return var, rep.shape[-1] - nvalid


def barnard_rubin_df(U, B, M, nu_com=NU_COM):
    T = U + (1.0 + 1.0 / M) * B
    lam = np.where(T > 0, (1.0 + 1.0 / M) * B / np.where(T > 0, T, 1.0), 0.0)
    lam = np.clip(lam, 1e-12, 1.0)
    nu_old = (M - 1.0) / lam ** 2
    nu_obs = (nu_com + 1.0) / (nu_com + 3.0) * nu_com * (1.0 - lam)
    return nu_old * nu_obs / (nu_old + nu_obs)


def pool(theta_rmg, level=0.95):
    """theta_rmg: array (R, M, G + 1) of a scalar metric over repeats r, PVs m, weights g.
    Returns dict: est (mean over r, m), U (mean Fay variance over r, m), B (between-PV
    variance averaged over r), V_train (variance over r of the PV-averaged estimate; NaN if R = 1),
    T = U + (1 + 1/M) B (registered CI variance, conditional on the fitted models),
    shares of U, (1 + 1/M) B, V_train in U + (1 + 1/M) B + V_train, fmi, Barnard-Rubin df, CI."""
    th = np.asarray(theta_rmg, dtype=float)
    if th.ndim == 2:
        th = th[None]
    R, M, _ = th.shape
    full = th[..., 0]
    var, ndrop = fay_var(th)
    U = float(np.nanmean(var))
    B = float(np.mean(np.var(full, axis=1, ddof=1))) if M > 1 else 0.0
    per_r = full.mean(axis=1)
    V_train = float(np.var(per_r, ddof=1)) if R > 1 else np.nan
    Bm = (1.0 + 1.0 / M) * B
    T = U + Bm
    df = float(barnard_rubin_df(U, B, M))
    tq = stats.t.ppf(0.5 + level / 2.0, df)
    est = float(full.mean())
    se = float(np.sqrt(T))
    tot = U + Bm + (V_train if R > 1 else 0.0)
    return {"est": est, "se": se, "U": U, "B": B, "B_adj": Bm, "V_train": V_train,
            "share_U": U / tot if tot > 0 else np.nan, "share_B": Bm / tot if tot > 0 else np.nan,
            "share_train": (V_train / tot if (R > 1 and tot > 0) else np.nan),
            "fmi": Bm / T if T > 0 else np.nan, "df": df,
            "ci_lo": est - tq * se, "ci_hi": est + tq * se, "level": level,
            "n_dropped_replicates": int(np.sum(ndrop)), "R": R, "M": M}


def tost(est, se, df, margin, alpha=0.05):
    """Two one-sided tests against (-margin, +margin). Returns p-value (max of the two)."""
    p_low = 1.0 - stats.t.cdf((est + margin) / se, df)
    p_up = stats.t.cdf((est - margin) / se, df)
    return float(max(p_low, p_up))


def tost_decision(est, se, df, margin, alpha):
    """CI at level 1 - 2 alpha; equivalent if inside, non-equivalent if entirely outside."""
    tq = stats.t.ppf(1.0 - alpha, df)
    lo, hi = est - tq * se, est + tq * se
    if lo > -margin and hi < margin:
        dec = "equivalent"
    elif lo >= margin or hi <= -margin:
        dec = "non-equivalent"
    else:
        dec = "inconclusive"
    return dec, lo, hi


def holm(pvals, alpha=0.05):
    """Holm step-down. Returns list of (adjusted alpha used, reject) in input order."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    out = [None] * m
    stop = False
    for i, j in enumerate(order):
        a = alpha / (m - i)
        rej = (not stop) and (p[j] <= a)
        if not rej:
            stop = True
        out[j] = (a, rej)
    return out


def pred_class(P, rule="argmax"):
    P = np.asarray(P, dtype=float)
    if rule == "argmax":
        return P.argmax(axis=1)
    if rule == "median":
        return (np.cumsum(P, axis=1) < 0.5).sum(axis=1).clip(0, P.shape[1] - 1)
    raise ValueError(rule)


def w_qwk(y, yhat, W, k=N_CLASS):
    """Weighted quadratic weighted kappa for every weight column. y, yhat int (n,)."""
    W = np.asarray(W, dtype=float)
    if W.ndim == 1:
        W = W[:, None]
    idx = y.astype(int) * k + yhat.astype(int)
    O = np.zeros((k * k, W.shape[1]))
    np.add.at(O, idx, W)
    O = O.reshape(k, k, -1)
    O = O / O.sum(axis=(0, 1), keepdims=True)
    E = O.sum(axis=1)[:, None, :] * O.sum(axis=0)[None, :, :]
    a = np.arange(k)
    Wt = ((a[:, None] - a[None, :]) ** 2 / float((k - 1) ** 2))[:, :, None]
    return 1.0 - (Wt * O).sum(axis=(0, 1)) / (Wt * E).sum(axis=(0, 1))


def w_mean(v, W):
    W = np.asarray(W, dtype=float)
    if W.ndim == 1:
        W = W[:, None]
    return (v @ W) / W.sum(axis=0)


def w_rps(y, P, W):
    """Ranked probability score normalised by (K - 1); lower is better."""
    k = P.shape[1]
    F = np.cumsum(P, axis=1)[:, :k - 1]
    O = (y[:, None] <= np.arange(k - 1)[None, :]).astype(float)
    r = ((F - O) ** 2).sum(axis=1) / (k - 1)
    return w_mean(r, W)


def ece_edges(p, w0, nbins=ECE_BINS):
    """Equal-weighted-mass bin edges from the full-sample weight; held fixed for replicates."""
    o = np.argsort(p)
    cw = np.cumsum(w0[o]) / w0.sum()
    edges = [p[o][np.searchsorted(cw, q)] for q in np.arange(1, nbins) / nbins]
    return np.unique(np.array(edges))


def w_ece(p, obs, W, edges):
    W = np.asarray(W, dtype=float)
    if W.ndim == 1:
        W = W[:, None]
    b = np.searchsorted(edges, p, side="right")
    nb = len(edges) + 1
    sw = np.zeros((nb, W.shape[1]))
    sp = np.zeros((nb, W.shape[1]))
    so = np.zeros((nb, W.shape[1]))
    np.add.at(sw, b, W)
    np.add.at(sp, b, W * p[:, None])
    np.add.at(so, b, W * obs[:, None])
    tot = sw.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = np.where(sw > 0, np.abs(sp / np.where(sw > 0, sw, 1) - so / np.where(sw > 0, sw, 1)), 0.0)
    return (sw * gap).sum(axis=0) / tot


def w_cal_slope(p, obs, W, iters=50):
    """Weighted logistic recalibration obs ~ a + b * logit(p), Newton per weight column.
    Returns (intercept, slope) arrays of length G + 1."""
    W = np.asarray(W, dtype=float)
    if W.ndim == 1:
        W = W[:, None]
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    x = np.log(pc / (1 - pc))
    Gc = W.shape[1]
    a = np.zeros(Gc)
    b = np.ones(Gc)
    for _ in range(iters):
        eta = a[None, :] + x[:, None] * b[None, :]
        mu = 1.0 / (1.0 + np.exp(-eta))
        r = W * (obs[:, None] - mu)
        v = W * mu * (1 - mu)
        g0, g1 = r.sum(0), (r * x[:, None]).sum(0)
        h00, h01, h11 = v.sum(0), (v * x[:, None]).sum(0), (v * x[:, None] ** 2).sum(0)
        det = h00 * h11 - h01 ** 2
        da = (h11 * g0 - h01 * g1) / det
        db = (-h01 * g0 + h00 * g1) / det
        a, b = a + da, b + db
        if np.max(np.abs(np.concatenate([da, db]))) < 1e-10:
            break
    return a, b


def w_auc(score, pos, W):
    """Weighted AUC (ties count one half) for every weight column."""
    W = np.asarray(W, dtype=float)
    if W.ndim == 1:
        W = W[:, None]
    u, inv = np.unique(score, return_inverse=True)
    out = np.empty(W.shape[1])
    pos = pos.astype(bool)
    for g in range(W.shape[1]):
        wp = np.bincount(inv[pos], weights=W[pos, g], minlength=len(u))
        wn = np.bincount(inv[~pos], weights=W[~pos, g], minlength=len(u))
        cn = np.cumsum(wn) - wn
        num = (wp * (cn + 0.5 * wn)).sum()
        den = wp.sum() * wn.sum()
        out[g] = num / den if den > 0 else np.nan
    return out


def risk_prob(P):
    return P[:, :RISK_MAX_CLASS + 1].sum(axis=1)


def core_metrics(y, P, W, edges_by_k=None, rule="argmax"):
    """All registered model metrics for one (repeat, PV, model, domain).
    Returns dict name -> array (G + 1,), and the ECE edges used."""
    k = P.shape[1]
    out = {}
    yh = pred_class(P, rule)
    out["qwk"] = w_qwk(y, yh, W, k)
    out["rps"] = w_rps(y, P, W)
    F = np.cumsum(P, axis=1)
    if edges_by_k is None:
        edges_by_k = {j: ece_edges(F[:, j], W[:, 0]) for j in range(k - 1)}
    eces = []
    slopes = []
    for j in range(k - 1):
        obs = (y <= j).astype(float)
        e = w_ece(F[:, j], obs, W, edges_by_k[j])
        a, b = w_cal_slope(F[:, j], obs, W)
        out["ece_cum_le%d" % j] = e
        out["cal_slope_le%d" % j] = b
        out["cal_int_le%d" % j] = a
        eces.append(e)
        slopes.append(b)
    out["ece_cum_mean"] = np.mean(eces, axis=0)
    pr = risk_prob(P)
    yr = (y <= RISK_MAX_CLASS).astype(float)
    out["prop_below_L2_pred"] = w_mean(pr, W)
    out["prop_below_L2_obs"] = w_mean(yr, W)
    out["prop_below_L2_err"] = out["prop_below_L2_pred"] - out["prop_below_L2_obs"]
    out["auc_risk"] = w_auc(pr, yr, W)
    out["brier_risk"] = w_mean((pr - yr) ** 2, W)
    return out, edges_by_k


def group_rates(y, P, W, mask, threshold=0.5):
    """Within-group FNR and calibration error of the risk category.
    FNR = weighted share of truly at-risk (y <= 2) predicted not at risk (P(risk) < threshold).
    cal = weighted mean predicted risk minus weighted observed risk proportion."""
    W = np.asarray(W, dtype=float)
    mk = mask.astype(float)[:, None]
    pr = risk_prob(P)
    yr = (y <= RISK_MAX_CLASS).astype(float)
    miss = ((pr < threshold) & (yr == 1)).astype(float)
    den_fnr = (W * mk * yr[:, None]).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        fnr = np.where(den_fnr > 0, (W * mk * miss[:, None]).sum(0) / np.where(den_fnr > 0, den_fnr, 1), np.nan)
        den = (W * mk).sum(0)
        cal = np.where(den > 0, (W * mk * (pr - yr)[:, None]).sum(0) / np.where(den > 0, den, 1), np.nan)
    return {"fnr": fnr, "cal": cal}


def group_gaps(y, P, W, attr, group, ref, threshold=0.5):
    """Gap = metric(group) - metric(reference). attr: array of group labels (NaN allowed)."""
    a = pd.Series(attr).astype(object).to_numpy()
    g = group_rates(y, P, W, a == group, threshold)
    r = group_rates(y, P, W, a == ref, threshold)
    return {"fnr_gap": g["fnr"] - r["fnr"], "cal_gap": g["cal"] - r["cal"],
            "fnr_group": g["fnr"], "fnr_ref": r["fnr"], "cal_group": g["cal"], "cal_ref": r["cal"]}


def naive_gaps(y_pv1, P, attr, group, ref, threshold=0.5):
    """Naive estimator (registered RQ5): PV1 label, unweighted, iid SE.
    FNR gap: binomial SE sqrt(p1 (1 - p1) / n1 + p0 (1 - p0) / n0), n = truly at-risk students.
    Calibration gap: iid SE of the difference of two means of d = P(risk) - 1(y <= 2)."""
    a = pd.Series(attr).astype(object).to_numpy()
    pr = risk_prob(P)
    yr = (y_pv1 <= RISK_MAX_CLASS)
    res = {}
    vals = {}
    for nm, mk in [("g", a == group), ("r", a == ref)]:
        pos = mk & yr
        n_pos = pos.sum()
        f = np.mean(pr[pos] < threshold) if n_pos > 0 else np.nan
        dd = pr[mk] - yr[mk].astype(float)
        vals[nm] = (f, n_pos, dd.mean(), dd.var(ddof=1) / mk.sum())
    fg, ng, cg, vg = vals["g"]
    fr, nr, cr, vr = vals["r"]
    res["fnr_gap"] = fg - fr
    res["fnr_gap_se"] = np.sqrt(fg * (1 - fg) / ng + fr * (1 - fr) / nr)
    res["cal_gap"] = cg - cr
    res["cal_gap_se"] = np.sqrt(vg + vr)
    return res


def kish_neff(w):
    w = np.asarray(w, dtype=float)
    return float(w.sum() ** 2 / (w ** 2).sum()) if len(w) else 0.0
# ======================= END METRIC LIBRARY =======================

# ======================= BEGIN M1 LIBRARY =======================
M1_K = 5
M1_BASE_PARAMS = {"objective": "binary", "learning_rate": 0.05, "lambda_l2": 1.0,
                  "bagging_fraction": 0.8, "bagging_freq": 1, "max_bin": 255,
                  "deterministic": True, "force_row_wise": True, "verbose": -1}
M1_MAX_ROUNDS = 3000
M1_PATIENCE = 100
# 12 configurations. min_child_samples is on the single-label scale; on stacked data
# (M copies of each student) it is multiplied by M so that a leaf needs the same number of students.
M1_GRID = [{"num_leaves": nl, "min_child_samples": mcs, "feature_fraction": ff}
           for nl in [7, 15, 31] for mcs in [20, 100] for ff in [0.5, 0.9]]


def m1_cum_to_class(Q):
    """Q: (n, K - 1) estimates of P(Y > k). Rearranged to be non-increasing in k.
    Returns (P (n, K), share of students whose raw estimates crossed)."""
    Q = np.clip(np.asarray(Q, dtype=float), 0.0, 1.0)
    crossed = float(np.mean(np.any(np.diff(Q, axis=1) > 0, axis=1)))
    Qs = -np.sort(-Q, axis=1)
    n, km1 = Qs.shape
    P = np.empty((n, km1 + 1))
    P[:, 0] = 1.0 - Qs[:, 0]
    P[:, 1:km1] = Qs[:, :-1] - Qs[:, 1:]
    P[:, km1] = Qs[:, -1]
    return P, crossed


def m1_params(cfg, seed, threads, stack_m=1):
    p = dict(M1_BASE_PARAMS)
    p.update({"num_leaves": cfg["num_leaves"], "min_child_samples": int(cfg["min_child_samples"] * stack_m),
              "feature_fraction": cfg["feature_fraction"], "seed": int(seed), "num_threads": int(threads)})
    return p


def m1_dataset(X, w):
    return lgb.Dataset(X, weight=w, params={"feature_pre_filter": False, "max_bin": M1_BASE_PARAMS["max_bin"],
                                            "verbose": -1}, free_raw_data=False).construct()


def m1_tune(X, Ylist, w, inner, seed, threads, grid=None, k_classes=M1_K):
    """X: (n, p) training features of the outer training fold; Ylist: list of M label vectors
    (classes 0..K-1) for the same rows; w: weights normalised within the outer training fold;
    inner: inner fold id per row (0..2). Stacks the M label sets (weights / M).
    Returns (table of configs x inner folds, selected config, rounds per k)."""
    grid = M1_GRID if grid is None else grid
    Mloc = len(Ylist)
    Xs = np.tile(X, (Mloc, 1))
    ys = np.concatenate(Ylist).astype(int)
    ws = np.tile(w, Mloc) / Mloc
    ins = np.tile(inner, Mloc)
    rows = []
    for v in sorted(np.unique(inner)):
        tr, va = ins != v, ins == v
        dtr = m1_dataset(Xs[tr], ws[tr])
        dva = lgb.Dataset(Xs[va], weight=ws[va], reference=dtr, free_raw_data=False).construct()
        for ci, cfg in enumerate(grid):
            p = m1_params(cfg, seed, threads, stack_m=Mloc)
            Q = np.zeros((va.sum(), k_classes - 1))
            best = []
            t0 = time.time()
            for k in range(k_classes - 1):
                dtr.set_label((ys[tr] > k).astype(float))
                dva.set_label((ys[va] > k).astype(float))
                b = lgb.train(p, dtr, num_boost_round=M1_MAX_ROUNDS, valid_sets=[dva],
                              callbacks=[lgb.early_stopping(M1_PATIENCE, verbose=False)])
                bi = int(b.best_iteration) if b.best_iteration else M1_MAX_ROUNDS
                best.append(bi)
                Q[:, k] = b.predict(Xs[va], num_iteration=bi)
            P, crossed = m1_cum_to_class(Q)
            rps = float(w_rps(ys[va], P, ws[va])[0])
            rows.append({"config": ci, "inner_fold": int(v), "rps_val": rps, "crossed_share": crossed,
                         "best_iter_k0": best[0], "best_iter_k1": best[1], "best_iter_k2": best[2],
                         "best_iter_k3": best[3], "seconds": time.time() - t0, **cfg})
        del dtr, dva
    tab = pd.DataFrame(rows)
    agg = tab.groupby("config")["rps_val"].mean()
    sel = int(agg.idxmin())
    rounds = [max(1, int(round(tab.loc[tab.config == sel, "best_iter_k%d" % k].mean()))) for k in range(k_classes - 1)]
    return tab, dict(grid[sel], config=sel), rounds


def m1_fit_predict(Xtr, ytr, wtr, Xte, cfg, rounds, seed, threads, k_classes=M1_K, ds=None):
    """Final fit for one label set; returns (P_test (n_te, K), crossed share, raw Q)."""
    dtr = m1_dataset(Xtr, wtr) if ds is None else ds
    p = m1_params(cfg, seed, threads, stack_m=1)
    Q = np.zeros((Xte.shape[0], k_classes - 1))
    models = []
    for k in range(k_classes - 1):
        dtr.set_label((ytr > k).astype(float))
        b = lgb.train(p, dtr, num_boost_round=int(rounds[k]))
        Q[:, k] = b.predict(Xte)
        models.append(b)
    P, crossed = m1_cum_to_class(Q)
    return P, crossed, Q, models
# ======================= END M1 LIBRARY =======================

LINES = []


def log(msg):
    s = time.strftime("%H:%M:%S") + " " + str(msg)
    print(s, flush=True)
    LINES.append(s)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def out_dir(cnt, tag):
    return os.path.join(OUT_ROOT + ("_" + tag if tag else ""), cnt)


def load(cnt, tag):
    d = os.path.join(IN_DIR, cnt)
    F22 = pd.read_parquet(os.path.join(d, "p2_features22_%s.parquet" % cnt))
    F25 = pd.read_parquet(os.path.join(d, "p2_features25_%s.parquet" % cnt))
    lab = pd.read_parquet(os.path.join(d, "p2_labels22_%s.parquet" % cnt))
    des = pd.read_parquet(os.path.join(d, "p2_design22_%s.parquet" % cnt))
    outer = pd.read_csv(os.path.join(d, "p2_folds_outer_%s.csv" % cnt))
    inner = pd.read_csv(os.path.join(d, "p2_folds_inner_%s.csv" % cnt))
    assert (F22.CNTSTUID.to_numpy() == lab.CNTSTUID.to_numpy()).all()
    assert (F22.CNTSTUID.to_numpy() == des.CNTSTUID.to_numpy()).all()
    assert not [c for c in F25.columns if c.startswith("PV")]
    assert list(F22.columns) == list(F25.columns)
    drop = [c for c in VARIANT_DROP[tag] if c in F22.columns]
    F22 = F22.drop(columns=["CNTSTUID"] + drop)
    F25 = F25.drop(columns=["CNTSTUID"] + drop)
    return F22, F25, lab, des, outer, inner, drop


def worker(args):
    cnt, r, f, tag = args.country, args.repeat, args.fold, args.tag
    pvs = [int(x) for x in args.pvs.split(",")]
    od = os.path.join(out_dir(cnt, tag), "r%d" % r, "f%d" % f)
    os.makedirs(od, exist_ok=True)
    F22, F25, lab, des, outer, inner, drop = load(cnt, tag)
    versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "scipy": scipy.__version__, "lightgbm": lgb.__version__, "script": "p2_s6_02b_m1_crossfit_ses.py",
                "version_tag": VERSION_TAG, "country": cnt, "variant": tag, "dropped_features": drop,
                "seed_lightgbm": r, "threads": args.threads, "grid": M1_GRID, "base_params": M1_BASE_PARAMS,
                "max_rounds": M1_MAX_ROUNDS, "patience": M1_PATIENCE}
    log("worker %s r=%d f=%d pvs=%s variant '%s' dropped %s" % (cnt, r, f, pvs, tag, drop))
    fold_of = dict(zip(outer.CNTSCHID, outer["fold_r%d" % r]))
    fstu = des.CNTSCHID.map(fold_of).to_numpy()
    tr, te = fstu != f, fstu == f
    inn = inner[(inner.repeat == r) & (inner.outer_fold == f)]
    inner_of = dict(zip(inn.CNTSCHID, inn.inner_fold))
    inner_stu = des.loc[tr, "CNTSCHID"].map(inner_of).to_numpy()
    assert not np.isnan(inner_stu.astype(float)).any()
    st = fit_prep(F22, tr, NOMINAL, False)
    X, names = apply_prep(F22, st)
    X25, names25 = apply_prep(F25, st)
    assert names == names25
    X = X.astype(np.float32)
    X25 = X25.astype(np.float32)
    w0 = des["W_FSTUWT"].to_numpy(float)
    wtr = w0[tr] * tr.sum() / w0[tr].sum()
    timing = {"country": cnt, "variant": tag, "repeat": r, "fold": f, "n_train": int(tr.sum()),
              "n_test": int(te.sum()), "n_2025": int(X25.shape[0]), "n_features": X.shape[1]}
    sel_all = {}
    prev = None
    if args.reuse_tuning and os.path.exists(os.path.join(od, "selected.json")):
        with open(os.path.join(od, "selected.json")) as fh:
            prev = json.load(fh)
        log("reusing finished tuning from %s" % os.path.join(od, "selected.json"))
    for dom in DOMAINS:
        Ylist = [lab["Y_%s_PV%d" % (dom, m)].to_numpy()[tr].astype(int) for m in range(1, M_PV + 1)]
        t0 = time.time()
        if prev is not None:
            sel, rounds = prev[dom]["config"], prev[dom]["rounds"]
            tab = pd.read_csv(os.path.join(od, "tuning_%s.csv" % dom))
        else:
            tab, sel, rounds = m1_tune(X[tr], Ylist, wtr, inner_stu.astype(int), r, args.threads)
        timing["tune_sec_%s" % dom] = time.time() - t0
        timing["tuning_reused"] = prev is not None
        tab.to_csv(os.path.join(od, "tuning_%s.csv" % dom), index=False)
        sel_all[dom] = {"config": sel, "rounds": rounds}
        log("%s tuned in %.1f s; selected %s rounds %s; inner RPS by config %s" %
            (dom, timing["tune_sec_%s" % dom], sel, rounds,
             tab.groupby("config").rps_val.mean().round(5).to_dict()))
        ds = m1_dataset(X[tr], wtr)
        for m in pvs:
            t1 = time.time()
            ytr = lab["Y_%s_PV%d" % (dom, m)].to_numpy()[tr].astype(int)
            P, crossed, Q, models = m1_fit_predict(X[tr], ytr, wtr, X[te], sel, rounds, r, args.threads, ds=ds)
            timing["fit_sec_%s_pv%d" % (dom, m)] = time.time() - t1
            t2 = time.time()
            Q25 = np.column_stack([b.predict(X25) for b in models])
            P25, crossed25 = m1_cum_to_class(Q25)
            timing["pred25_sec_%s_pv%d" % (dom, m)] = time.time() - t2
            np.save(os.path.join(od, "P22_%s_pv%d.npy" % (dom, m)), P.astype(np.float32))
            np.save(os.path.join(od, "P25_%s_pv%d.npy" % (dom, m)), P25.astype(np.float32))
            timing["crossed22_%s_pv%d" % (dom, m)] = crossed
            timing["crossed25_%s_pv%d" % (dom, m)] = crossed25
            for k, b in enumerate(models):
                b.save_model(os.path.join(od, "model_%s_pv%d_k%d.txt" % (dom, m, k)))
        del ds
    np.save(os.path.join(od, "test_index.npy"), np.where(te)[0])
    with open(os.path.join(od, "prep_state.json"), "w") as fh:
        json.dump(st, fh, indent=1, sort_keys=True)
    with open(os.path.join(od, "selected.json"), "w") as fh:
        json.dump(sel_all, fh, indent=1)
    with open(os.path.join(od, "timing.json"), "w") as fh:
        json.dump(timing, fh, indent=1)
    with open(os.path.join(od, "versions.json"), "w") as fh:
        json.dump(versions, fh, indent=1, default=str)
    with open(os.path.join(od, "columns.txt"), "w") as fh:
        fh.write("\n".join(names) + "\n")
    log("timing %s" % {k: (round(v, 1) if isinstance(v, float) else v) for k, v in timing.items() if not k.startswith("crossed")})
    with open(os.path.join(od, "worker_log.txt"), "w") as fh:
        fh.write("\n".join(LINES) + "\n")


def summarize(args):
    cnt, r, tag = args.country, args.repeat, args.tag
    pvs = [int(x) for x in args.pvs.split(",")]
    base = out_dir(cnt, tag)
    F22, F25, lab, des, outer, inner, drop = load(cnt, tag)
    n = len(des)
    W = des[["W_FSTUWT"] + ["W_FSTURWT%d" % g for g in range(1, G_REP + 1)]].to_numpy(float)
    rows, tims = [], []
    for f in range(N_FOLDS):
        with open(os.path.join(base, "r%d" % r, "f%d" % f, "timing.json")) as fh:
            tims.append(json.load(fh))
    for dom in DOMAINS:
        for m in pvs:
            P = np.full((n, 5), np.nan)
            for f in range(N_FOLDS):
                od = os.path.join(base, "r%d" % r, "f%d" % f)
                idx = np.load(os.path.join(od, "test_index.npy"))
                P[idx] = np.load(os.path.join(od, "P22_%s_pv%d.npy" % (dom, m)))
            assert not np.isnan(P).any()
            y = lab["Y_%s_PV%d" % (dom, m)].to_numpy().astype(int)
            met, _ = core_metrics(y, P, W)
            row = {"country": cnt, "variant": tag, "repeat": r, "pv": m, "domain": dom}
            for k, v in met.items():
                row[k] = float(v[0])
                row[k + "_se_brr"] = float(np.sqrt(fay_var(v)[0]))
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(base, "summary22_r%d_metrics.csv" % r), index=False)
    pd.DataFrame(tims).to_csv(os.path.join(base, "summary_r%d_timing.csv" % r), index=False)
    # pooled 2022 OOF QWK (Rubin over PVs, Fay BRR; model held fixed) for the record
    pooled = []
    for dom in DOMAINS:
        th = []
        for m in pvs:
            P = np.full((n, 5), np.nan)
            for f in range(N_FOLDS):
                od = os.path.join(base, "r%d" % r, "f%d" % f)
                P[np.load(os.path.join(od, "test_index.npy"))] = np.load(os.path.join(od, "P22_%s_pv%d.npy" % (dom, m)))
            y = lab["Y_%s_PV%d" % (dom, m)].to_numpy().astype(int)
            met, _ = core_metrics(y, P, W)
            th.append(np.vstack([met["qwk"], met["prop_below_L2_err"]]))
        th = np.array(th)
        for j, nm in enumerate(["qwk", "prop_below_L2_err"]):
            pr = pool(th[None, :, j, :], level=0.90)
            pooled.append({"country": cnt, "variant": tag, "repeat": r, "domain": dom, "metric": nm, **pr})
    tp = pd.DataFrame(pooled)
    tp.to_csv(os.path.join(base, "summary22_r%d_pooled.csv" % r), index=False)
    log("2022 OOF pooled (Rubin + Fay BRR, 90%% CI):\n%s" %
        tp[["domain", "metric", "est", "se", "ci_lo", "ci_hi", "fmi"]].round(4).to_string(index=False))
    # manifest of every file of this repeat (models, 2022 and 2025 predictions, states)
    man = []
    for f in range(N_FOLDS):
        od = os.path.join(base, "r%d" % r, "f%d" % f)
        for fn in sorted(os.listdir(od)):
            if fn == "worker_log.txt":
                continue
            man.append({"file": "r%d/f%d/%s" % (r, f, fn), "bytes": os.path.getsize(os.path.join(od, fn)),
                        "sha256": sha256_file(os.path.join(od, fn))})
    tm = pd.DataFrame(man)
    mp = os.path.join(base, "manifest_r%d_sha256.csv" % r)
    tm.to_csv(mp, index=False)
    n_models = int(tm.file.str.contains("/model_").sum())
    n_p25 = int(tm.file.str.contains("/P25_").sum())
    log("manifest %s: %d files, %d model files, %d 2025 prediction files; manifest sha256 %s" %
        (mp, len(tm), n_models, n_p25, sha256_file(mp)))
    with open(os.path.join(base, "summary_r%d_log.txt" % r), "w") as fh:
        fh.write("\n".join(LINES) + "\n")


def main():
    global IN_DIR, OUT_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--country", type=str, required=True)
    ap.add_argument("--repeat", type=int, required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--pvs", type=str, default="1,2,3,4,5,6,7,8,9,10")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--reuse_tuning", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--in_dir", type=str, default=IN_DIR)
    ap.add_argument("--out_root", type=str, default=OUT_ROOT)
    args = ap.parse_args()
    IN_DIR, OUT_ROOT = args.in_dir, args.out_root
    assert args.tag in VARIANT_DROP, args.tag
    if args.summarize:
        summarize(args)
    else:
        worker(args)


if __name__ == "__main__":
    main()
