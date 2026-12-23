# p2_s6_03_rq1_rq2.py
# VERSION_TAG: P2_S6_03_V3 (2026-12-14; V2: column order of saved prep states restored in fake_insample;
#   V3: SES sensitivity variants sesHisced and escs via --in01 (feature folder of p2_s6_01b); EM prior and
#   1000-iteration rule as approved by the authors 2026-12-14, D65)
# Project pisa_idn_xai, P2 (p2_crosscycle), stage S6, part 3: RQ1 and RQ2 analysis code.
# Binding text: p2_crosscycle/04_research_notes/p2_preregistration_osf_draft.md V4 (registered
# on OSF 2026-12-13), Part 5; decisions D45, D47, D62.
# The blocks "preprocessing" and "METRIC LIBRARY" are copied byte for byte from
# p2_s6_02_m1_crossfit.py (which copies them from P1 s6_03 / s6_02).
#
# BLIND TO 2025 LABELS (D33): the modes fake_identity, fake_insample and shift_test never open
# a 2025 file with plausible values. Only mode "real" reads 2025 PVs, from the file written by
# the separate unblinding script p2_s6_04_extract_pv25.py, and it stops unless that script's
# unblinding record exists.
#
# RQ1 (per domain): delta = QWK_2025 - QWK_2022. QWK_2022 from out-of-fold (OOF) predictions of
#   all 2022 students; QWK_2025 per PV m = mean of the 5 fold-model QWKs on all 2025 students.
#   Each cycle pooled over 10 PVs with Rubin (T = U + (1 + 1/M) B, U = mean Fay BRR variance);
#   var = T_2022 + T_2025 + var_LE; df = Barnard-Rubin per cycle combined by Welch-Satterthwaite
#   (var_LE infinite df). var_LE: 200 draws s ~ N(0, LE^2), seed 20261213, 2025 cut scores + s,
#   variance over draws of the PV-averaged full-sample 2025 estimate. TOST margin 0.08 (90% CI),
#   Holm across the two domains (decision rule of P1 s6_09).
# RQ2 (per domain), e = weighted mean predicted P(risk) - weighted observed risk proportion 2025:
#   (a) unadjusted; (b) covariate shift: weighted logistic domain classifier (2022 = 0, 2025 = 1,
#   full-2022 preprocessing state, standardised, equal cycle totals), r(x) = odds, truncated at
#   the weighted 99th percentile of 2022 values; weighted logistic recalibration (intercept,
#   slope on logit P(risk)) of the 2022 OOF risk with weights W_FSTUWT x r(x), applied to the
#   2025 predictions; (c) prior shift: EM of Saerens et al. (2002) on the 5 class probabilities,
#   2025 survey weights, tolerance 1e-8, at most 1000 iterations; (d) labelled recalibration on
#   30% of 2025 schools drawn within explicit strata, 50 draws (seeds 1..50), error on the other
#   70%; mean over draws, between-draw variance added; (e) oracle: recalibration on all 2025
#   schools, reported for ECE and calibration slope of the risk category.
#   Adjustment parameters re-estimated for every replicate weight and PV; M1 models fixed.
#   H2: TOST on (a) with margin 0.03, Holm across domains; floor rule.
# Modes:
#   fake_identity : "2025" := 2022 students, each fold model's "2025" prediction := OOF prediction.
#                   Known answers: delta = 0, T_2025 = T_2022, e_a = OOF error 2022, e_b = 0,
#                   e_c = e_a, oracle e = 0 and slope = 1. Assertions stop the script otherwise.
#   fake_insample : "2025" := 2022 students, predictions recomputed from the saved fold models
#                   (in-sample for 4/5 of the students; checks the prediction path and the
#                   fold-model averaging). Also checks that the saved models reproduce the saved
#                   2022 OOF and 2025 prediction files (features only).
#   shift_test    : artificial shifts inside 2022 with known truth (registered check before the
#                   2025 labels are read): source = half of the 2022 schools, target = the other
#                   half after (i) resampling schools to change the risk prior by a known amount,
#                   (ii) pure label shift (class reweighting), (iii) covariate shift (reweighting
#                   by a function of x). OOF predictions only; full-sample weight only.
#   real          : 2022 versus 2025 (after unblinding only).
# Run: /opt/conda/bin/python p2_s6_03_rq1_rq2.py --mode fake_identity --country IDN [--tag noG] [--repeat 1]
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

IN01 = "/home/jovyan/0_azm/PISA/code/out/p2_s6_01"
IN02 = "/home/jovyan/0_azm/PISA/code/out/p2_s6_02"
IN22RAW = "/home/jovyan/0_azm/PISA/work/pisa2022_extract"
PV25_DIR = "/home/jovyan/0_azm/PISA/code/out/p2_s6_04_pv25"
OUT_ROOT = "/home/jovyan/0_azm/PISA/code/out/p2_s6_03"
VERSION_TAG = "P2_S6_03_V3"
DOMAINS = ["READ", "MATH"]
M_PV = 10
N_FOLDS = 5
SCH_FEATS = ["SC001Q01TA", "SC013Q01TA", "EDULEAD", "ENCOURPG", "NEGSCLIM", "STDTEST", "TDTEST",
             "ALLACTIV", "DIGPREP", "STAFFSHORT", "EDUSHORT", "SC003Q01TA"]
VARIANT_DROP = {"": [], "noG": ["ST004D01T"], "noSch": SCH_FEATS, "noGSch": ["ST004D01T"] + SCH_FEATS,
                "sesHisced": [], "escs": []}
CUTS = {"READ": [189.33, 262.04, 334.75, 407.47, 480.18, 552.89, 625.61, 698.32],
        "MATH": [233.17, 295.47, 357.77, 420.07, 482.38, 544.68, 606.99, 669.30]}
S5_MAP = np.array([0, 0, 1, 2, 3, 4, 4, 4, 4])
LINK_ERROR = {"READ": 1.094, "MATH": 1.220}     # NCES PISA 2025 Technical Notes Table 4 (D42)
LE_DRAWS = 200
LE_SEED = 20261213
MARGIN_QWK = 0.08
MARGIN_ERR = 0.03
ALPHA = 0.05
EM_TOL = 1e-8
EM_MAXIT = 1000
TRUNC_Q = 0.99
LAB_SHARE_TENTHS = 3          # 30% of schools labelled
LAB_DRAWS = 50
DC_RIDGE = 1e-6               # ridge on non-intercept coefficients of the domain classifier
PRIMARY = ("IDN", "", 1)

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


# ---------------- basic helpers ----------------
def labels_from_pv(pv, dom, shift):
    """pv: (M, n) scores. Cut scores + shift -> 9 levels -> S5 classes. Returns int8 (M, n)."""
    cuts = np.array(CUTS[dom]) + float(shift)
    return S5_MAP[np.searchsorted(cuts, pv, side="right")].astype(np.int8)


def logit(p):
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(pc / (1 - pc))


def colmean(V, W):
    """Weighted mean per column: V (n, G) or (n,), W (n, G)."""
    if V.ndim == 1:
        V = V[:, None]
    return (V * W).sum(axis=0) / W.sum(axis=0)


def recal_apply(p, a, b):
    eta = a[None, :] + logit(p)[:, None] * b[None, :]
    return 1.0 / (1.0 + np.exp(-eta))


def w_cal_multi(p, OBS, w, iters=50):
    """Weighted logistic recalibration obs_d ~ a_d + b_d logit(p) for many outcome columns d
    (same p and weight w). Returns (a, b) arrays of length D."""
    x = logit(p)
    D = OBS.shape[1]
    a = np.zeros(D)
    b = np.ones(D)
    for _ in range(iters):
        mu = 1.0 / (1.0 + np.exp(-(a[None, :] + x[:, None] * b[None, :])))
        r = w[:, None] * (OBS - mu)
        v = w[:, None] * mu * (1 - mu)
        g0, g1 = r.sum(0), (r * x[:, None]).sum(0)
        h00, h01, h11 = v.sum(0), (v * x[:, None]).sum(0), (v * x[:, None] ** 2).sum(0)
        det = h00 * h11 - h01 ** 2
        da = (h11 * g0 - h01 * g1) / det
        db = (-h01 * g0 + h00 * g1) / det
        a, b = a + da, b + db
        if np.max(np.abs(np.concatenate([da, db]))) < 1e-10:
            break
    return a, b


def ece_slope_cols(Padj, obs, W):
    """Risk-category ECE and calibration slope when the probability differs per weight column:
    Padj (n, G), obs (n,), W (n, G). Bin edges from column 0 (full sample) of Padj and W."""
    edges = ece_edges(Padj[:, 0], W[:, 0])
    G1 = W.shape[1]
    e = np.empty(G1)
    s = np.empty(G1)
    for g in range(G1):
        e[g] = w_ece(Padj[:, g], obs, W[:, g], edges)[0]
        s[g] = w_cal_slope(Padj[:, g], obs, W[:, g])[1][0]
    return e, s


def em_prior(P, W, p_train, tol=EM_TOL, maxit=EM_MAXIT):
    """Saerens, Latinne and Decaestecker (2002) EM for new class priors, vectorised over the
    weight columns. P (n, K) posteriors under the training priors; W (n, G); p_train (G, K).
    E-step: a_igk = P_ik rho_gk / sum_j P_ij rho_gj with rho = q / p_train; M-step: q_gk =
    weighted mean of a_igk. Written with two matrix products per iteration (same iterates).
    Stops per column when the largest prior change < tol, or after maxit iterations (the last
    iterate is kept; columns that reach maxit are flagged and counted by the caller).
    Returns priors (G, K), tol-reached flags (G,), iterations (G,), adjusted risk (n, G),
    last change (G,)."""
    G1 = W.shape[1]
    q = p_train.copy()
    dlast = np.full(G1, np.nan)
    conv = np.zeros(G1, dtype=bool)
    its = np.zeros(G1, dtype=int)
    wsum = W.sum(axis=0)
    for it in range(1, maxit + 1):
        rho = q / p_train
        den = P @ rho.T                                   # (n, G)
        qn = rho * ((W / den).T @ P) / wsum[:, None]      # (G, K)
        d = np.max(np.abs(qn - q), axis=1)
        upd = ~conv
        q[upd] = qn[upd]
        its[upd] = it
        dlast[upd] = d[upd]
        conv = conv | (d < tol)
        if conv.all():
            break
    rho = q / p_train
    den = P @ rho.T
    radj = (P[:, :RISK_MAX_CLASS + 1] @ rho[:, :RISK_MAX_CLASS + 1].T) / den
    return q, conv, its, radj, dlast


def wquantile(x, w, q):
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return float(x[o][min(np.searchsorted(cw, q), len(x) - 1)])


def domain_classifier(X22, X25, W22, W25, ridge=DC_RIDGE):
    """Weighted logistic regression 2022 = 0 vs 2025 = 1 for every weight column g, each
    cycle's weights rescaled to total 1. Returns importance weights r(x) for the 2022 rows
    (n22, G), truncated at the weighted 99th percentile of the 2022 values, and diagnostics."""
    Xc = np.vstack([np.column_stack([np.ones(len(X22)), X22]), np.column_stack([np.ones(len(X25)), X25])])
    y = np.concatenate([np.zeros(len(X22)), np.ones(len(X25))])
    n22 = len(X22)
    p = Xc.shape[1]
    R = np.ones((n22, W22.shape[1]))
    diag = []
    pen = np.full(p, ridge)
    pen[0] = 0.0
    for g in range(W22.shape[1]):
        w = np.concatenate([W22[:, g] / W22[:, g].sum(), W25[:, g] / W25[:, g].sum()])
        beta = np.zeros(p)
        conv = False
        for it in range(100):
            eta = Xc @ beta
            mu = 1.0 / (1.0 + np.exp(-eta))
            grad = Xc.T @ (w * (y - mu)) - pen * beta
            H = Xc.T @ (Xc * (w * mu * (1 - mu))[:, None]) + np.diag(pen)
            step = np.linalg.solve(H, grad)
            beta += step
            if np.max(np.abs(step)) < 1e-9:
                conv = True
                break
        r = np.exp(Xc[:n22] @ beta)
        cap = wquantile(r, W22[:, g], TRUNC_Q)
        rt = np.minimum(r, cap)
        R[:, g] = rt
        if g == 0:
            score = Xc @ beta
            auc = float(w_auc(score, y, np.concatenate([W22[:, 0], W25[:, 0]]))[0])
            ww = W22[:, 0] * rt
            diag.append({"auc_domain_full": auc, "r_cap_full": cap, "r_max_untrunc_full": float(r.max()),
                         "share_truncated_w_full": float(W22[r > cap * (1 + 1e-9), 0].sum() / W22[:, 0].sum()),
                         "neff_22_w": kish_neff(W22[:, 0]), "neff_22_w_times_r": kish_neff(ww),
                         "iterations_full": it + 1})
        diag.append({"g": g, "converged": conv})
    return R, diag


def label_split(sch, strata, seed, share_tenths=LAB_SHARE_TENTHS):
    """Schools dealt in random order within explicit strata (sorted); the school with dealing
    counter c is labelled when c mod 10 < share_tenths (30% overall, stratified).
    Returns a boolean mask over students."""
    rng = np.random.default_rng(seed)
    tab = pd.DataFrame({"s": sch, "st": strata}).drop_duplicates("s")
    lab = {}
    c = 0
    for st in sorted(tab["st"].astype(str).unique()):
        ids = np.sort(tab.loc[tab["st"].astype(str) == st, "s"].to_numpy())
        rng.shuffle(ids)
        for s in ids:
            lab[s] = (c % 10) < share_tenths
            c += 1
    return pd.Series(sch).map(lab).to_numpy().astype(bool)


def combine(est, T, df_br, extra=()):
    """Total variance T + sum of extra variances; Welch-Satterthwaite df from (T, df_br) and
    extra (variance, df) pairs (df = inf allowed). Returns dict with se, df and CIs."""
    var = T + sum(v for v, _ in extra)
    den = T ** 2 / df_br + sum((v ** 2 / d) if np.isfinite(d) else 0.0 for v, d in extra)
    df = var ** 2 / den if den > 0 else np.inf
    se = float(np.sqrt(var))
    out = {"est": float(est), "se": se, "df": float(df)}
    for lev in (0.90, 0.95):
        tq = stats.t.ppf(0.5 + lev / 2, df)
        out["ci%d_lo" % int(lev * 100)] = est - tq * se
        out["ci%d_hi" % int(lev * 100)] = est + tq * se
    return out


def tost_holm(T, margin):
    """Registered decision rule (P1 s6_09): TOST p-values, Holm across rows, CI at the Holm level."""
    T = T.copy()
    T["p_tost"] = [tost(r.est, r.se, r.df, margin, ALPHA) for r in T.itertuples()]
    hh = holm(T["p_tost"].to_numpy(), ALPHA)
    order = np.argsort(T["p_tost"].to_numpy())
    rank_alpha = {int(j): ALPHA / (len(T) - i) for i, j in enumerate(order)}
    dec, lo, hi, al = [], [], [], []
    for i, row in enumerate(T.itertuples()):
        a_i = rank_alpha[i]
        dd, l, h = tost_decision(row.est, row.se, row.df, margin, a_i)
        if hh[i][1]:
            dd = "equivalent"
        elif dd == "equivalent":
            dd = "inconclusive"
        dec.append(dd)
        lo.append(l)
        hi.append(h)
        al.append(a_i)
    T["margin"] = margin
    T["holm_alpha"] = al
    T["ci_holm_lo"] = lo
    T["ci_holm_hi"] = hi
    T["ci_holm_level"] = [1 - 2 * a for a in al]
    T["decision"] = dec
    return T


# ---------------- data ----------------
def wcols(des):
    return des[["W_FSTUWT"] + ["W_FSTURWT%d" % g for g in range(1, G_REP + 1)]].to_numpy(float)


def verify_manifest(base, r, files):
    man = pd.read_csv(os.path.join(base, "manifest_r%d_sha256.csv" % r))
    ref = dict(zip(man.file, man.sha256))
    bad = [f for f in files if sha256_file(os.path.join(base, f)) != ref[f]]
    assert not bad, "manifest mismatch: %s" % bad[:5]
    return len(files)


def load_ctx(cnt, tag, r, mode):
    d1 = os.path.join(IN01, cnt)
    base = os.path.join(IN02 + ("_" + tag if tag else ""), cnt)
    F22 = pd.read_parquet(os.path.join(d1, "p2_features22_%s.parquet" % cnt))
    F25 = pd.read_parquet(os.path.join(d1, "p2_features25_%s.parquet" % cnt))
    lab = pd.read_parquet(os.path.join(d1, "p2_labels22_%s.parquet" % cnt))
    des22 = pd.read_parquet(os.path.join(d1, "p2_design22_%s.parquet" % cnt))
    des25 = pd.read_parquet(os.path.join(d1, "p2_design25_%s.parquet" % cnt))
    assert not [c for c in F25.columns if c.startswith("PV")]
    assert (F22.CNTSTUID.to_numpy() == lab.CNTSTUID.to_numpy()).all()
    assert (F22.CNTSTUID.to_numpy() == des22.CNTSTUID.to_numpy()).all()
    assert (F25.CNTSTUID.to_numpy() == des25.CNTSTUID.to_numpy()).all()
    drop = [c for c in VARIANT_DROP[tag] if c in F22.columns]
    ses22 = (F22["SES_H"] if "SES_H" in F22.columns else F22["ESCS"]).to_numpy(float)
    F22 = F22.drop(columns=["CNTSTUID"] + drop)
    F25 = F25.drop(columns=["CNTSTUID"] + drop)
    n22, n25 = len(F22), len(F25)
    raw = pd.read_parquet(os.path.join(IN22RAW, "pisa2022_stu_%s.parquet" % cnt),
                          columns=["CNTSTUID"] + ["PV%d%s" % (m, dm) for dm in DOMAINS for m in range(1, M_PV + 1)])
    raw = raw.sort_values("CNTSTUID").reset_index(drop=True)
    assert (raw.CNTSTUID.to_numpy() == lab.CNTSTUID.to_numpy()).all()
    ctx = {"cnt": cnt, "tag": tag, "r": r, "mode": mode, "F22": F22, "ses22": ses22, "n22": n22,
           "W22": wcols(des22), "sch22": des22.CNTSCHID.to_numpy(), "strata22": des22.STRATUM.astype(str).to_numpy(),
           "y22": {}, "pv22": {}, "P22": {}, "P25": {}}
    files = []
    for dom in DOMAINS:
        ctx["y22"][dom] = np.vstack([lab["Y_%s_PV%d" % (dom, m)].to_numpy() for m in range(1, M_PV + 1)]).astype(np.int8)
        ctx["pv22"][dom] = raw[["PV%d%s" % (m, dom) for m in range(1, M_PV + 1)]].to_numpy(float).T
        assert (labels_from_pv(ctx["pv22"][dom], dom, 0.0) == ctx["y22"][dom]).all(), "2022 label rebuild mismatch"
        P = np.full((M_PV, n22, 5), np.nan)
        P25 = np.zeros((M_PV, N_FOLDS, n25, 5), dtype=np.float32)
        for f in range(N_FOLDS):
            od = os.path.join(base, "r%d" % r, "f%d" % f)
            idx = np.load(os.path.join(od, "test_index.npy"))
            for m in range(M_PV):
                P[m, idx] = np.load(os.path.join(od, "P22_%s_pv%d.npy" % (dom, m + 1)))
                P25[m, f] = np.load(os.path.join(od, "P25_%s_pv%d.npy" % (dom, m + 1)))
                files += ["r%d/f%d/P22_%s_pv%d.npy" % (r, f, dom, m + 1), "r%d/f%d/P25_%s_pv%d.npy" % (r, f, dom, m + 1)]
        assert not np.isnan(P).any()
        ctx["P22"][dom] = P
        ctx["P25"][dom] = P25
    nver = verify_manifest(base, r, files + ["r%d/f%d/test_index.npy" % (r, f) for f in range(N_FOLDS)])
    log("%s r%d variant '%s': %d prediction files verified against the registered manifest" % (cnt, r, tag, nver))
    ctx["base"] = base
    if mode == "real":
        rec = os.path.join(PV25_DIR, "unblinding_record.json")
        assert os.path.exists(rec), "2025 labels not unblinded: run p2_s6_04_extract_pv25.py first"
        with open(rec) as fh:
            recd = json.load(fh)
        pth = os.path.join(PV25_DIR, "pisa2025_pv_%s.parquet" % cnt)
        assert sha256_file(pth) == recd["files"]["pisa2025_pv_%s.parquet" % cnt], "PV 2025 file hash differs from record"
        pv = pd.read_parquet(pth)
        pv = des25[["CNTSTUID"]].merge(pv, on="CNTSTUID", how="left", validate="one_to_one")
        ctx.update({"F25": F25, "W25": wcols(des25), "sch25": des25.CNTSCHID.to_numpy(),
                    "strata25": des25.STRATUM.astype(str).to_numpy(), "n25": n25,
                    "pv25": {dom: pv[["PV%d%s" % (m, dom) for m in range(1, M_PV + 1)]].to_numpy(float).T for dom in DOMAINS}})
        for dom in DOMAINS:
            assert not np.isnan(ctx["pv25"][dom]).any()
        log("real mode: PV 2025 read from %s (sha256 checked against unblinding record)" % pth)
    else:
        # "2025" := 2022 students (no 2025 file with plausible values is opened)
        ctx.update({"F25": F22.copy(), "W25": ctx["W22"].copy(), "sch25": ctx["sch22"], "strata25": ctx["strata22"],
                    "n25": n22, "pv25": {dom: ctx["pv22"][dom].copy() for dom in DOMAINS}})
        if mode == "fake_identity":
            for dom in DOMAINS:
                ctx["P25"][dom] = np.repeat(ctx["P22"][dom][:, None].astype(np.float32), N_FOLDS, axis=1)
        elif mode == "fake_insample":
            check_and_predict_insample(ctx, F25)
    return ctx


def check_and_predict_insample(ctx, F25real):
    """Recompute predictions from the saved models: (1) 2022 test rows must equal the saved OOF
    files; (2) all 2025 rows (features only) must equal the saved P25 files; (3) store the
    predictions of every fold model for all 2022 students as the fake "2025" predictions."""
    import lightgbm as lgb
    n22 = ctx["n22"]
    maxdiff22, maxdiff25 = 0.0, 0.0
    for dom in DOMAINS:
        P25fake = np.zeros((M_PV, N_FOLDS, n22, 5), dtype=np.float32)
        for f in range(N_FOLDS):
            od = os.path.join(ctx["base"], "r%d" % ctx["r"], "f%d" % f)
            with open(os.path.join(od, "prep_state.json")) as fh:
                st = json.load(fh)
            # prep_state.json was written with sort_keys=True: restore the column order of fit_prep
            st["nom"] = {c: st["nom"][c] for c in ctx["F22"].columns if c in st["nom"]}
            st["num"] = [c for c in ctx["F22"].columns if c in st["num"]]
            st["miss_ind"] = [c for c in ctx["F22"].columns if c in st["miss_ind"]]
            X22, nm = apply_prep(ctx["F22"], st)
            X25, nm25 = apply_prep(F25real, st)
            with open(os.path.join(od, "columns.txt")) as fh:
                assert nm == fh.read().split()
            idx = np.load(os.path.join(od, "test_index.npy"))
            for m in range(M_PV):
                Q = np.column_stack([lgb.Booster(model_file=os.path.join(od, "model_%s_pv%d_k%d.txt" % (dom, m + 1, k))).predict(X22.astype(np.float32))
                                     for k in range(4)])
                P, _ = m1_cum_to_class(Q)
                maxdiff22 = max(maxdiff22, float(np.abs(P[idx] - ctx["P22"][dom][m, idx]).max()))
                P25fake[m, f] = P
                if m == 0:
                    Q25 = np.column_stack([lgb.Booster(model_file=os.path.join(od, "model_%s_pv1_k%d.txt" % (dom, k))).predict(X25.astype(np.float32))
                                           for k in range(4)])
                    P25r, _ = m1_cum_to_class(Q25)
                    maxdiff25 = max(maxdiff25, float(np.abs(P25r - ctx["P25"][dom][0, f]).max()))
        ctx["P25"][dom] = P25fake
    log("prediction path check: max |recomputed - saved| 2022 OOF %.2e, 2025 (PV1, all folds) %.2e" % (maxdiff22, maxdiff25))
    assert maxdiff22 < 1e-5 and maxdiff25 < 1e-5
    ctx["check_pred_path"] = {"maxdiff22": maxdiff22, "maxdiff25": maxdiff25}


def m1_cum_to_class(Q):
    """Copy of the M1 LIBRARY function (P1 s6_03): monotone rearrangement of P(Y > k)."""
    Q = np.clip(np.asarray(Q, dtype=float), 0.0, 1.0)
    crossed = float(np.mean(np.any(np.diff(Q, axis=1) > 0, axis=1)))
    Qs = -np.sort(-Q, axis=1)
    n, km1 = Qs.shape
    P = np.empty((n, km1 + 1))
    P[:, 0] = 1.0 - Qs[:, 0]
    P[:, 1:km1] = Qs[:, :-1] - Qs[:, 1:]
    P[:, km1] = Qs[:, -1]
    return P, crossed


# ---------------- RQ1 ----------------
def le_draws(dom):
    rng = np.random.default_rng(LE_SEED)
    return rng.normal(0.0, LINK_ERROR[dom], LE_DRAWS)


def rq1_domain(ctx, dom, shift):
    y22, P22, W22 = ctx["y22"][dom], ctx["P22"][dom], ctx["W22"]
    P25, W25 = ctx["P25"][dom], ctx["W25"]
    y25 = labels_from_pv(ctx["pv25"][dom], dom, shift)
    th22, th25 = {}, {}
    for m in range(M_PV):
        met22, _ = core_metrics(y22[m].astype(int), P22[m], W22)
        acc = None
        for f in range(N_FOLDS):
            met, _ = core_metrics(y25[m].astype(int), P25[m, f].astype(float), W25)
            acc = met if acc is None else {k: acc[k] + met[k] for k in acc}
        for k in met22:
            th22.setdefault(k, []).append(met22[k])
            th25.setdefault(k, []).append(acc[k] / N_FOLDS)
    th22 = {k: np.vstack(v) for k, v in th22.items()}
    th25 = {k: np.vstack(v) for k, v in th25.items()}
    # link error: 200 shifts of the 2025 cut scores, full-sample weight, PV-averaged QWK
    yhat = np.argmax(P25, axis=3)
    vals = []
    for s in le_draws(dom):
        yy = labels_from_pv(ctx["pv25"][dom], dom, shift + s)
        vals.append(np.mean([w_qwk(yy[m].astype(int), yhat[m, f], W25[:, 0])[0]
                             for m in range(M_PV) for f in range(N_FOLDS)]))
    var_le = float(np.var(vals, ddof=1))
    return th22, th25, var_le, y25


def rq1_tables(ctx, dom, th22, th25, var_le):
    p22 = pool(th22["qwk"][None], 0.90)
    p25 = pool(th25["qwk"][None], 0.90)
    T22, T25 = p22["se"] ** 2, p25["se"] ** 2
    var = T22 + T25 + var_le
    df = var ** 2 / (T22 ** 2 / p22["df"] + T25 ** 2 / p25["df"])
    row = {"country": ctx["cnt"], "variant": ctx["tag"], "repeat": ctx["r"], "domain": dom,
           "qwk22": p22["est"], "qwk22_se": p22["se"], "qwk22_df_br": p22["df"], "qwk22_fmi": p22["fmi"],
           "qwk25": p25["est"], "qwk25_se": p25["se"], "qwk25_df_br": p25["df"], "qwk25_fmi": p25["fmi"],
           "T22": T22, "T25": T25, "var_le": var_le, "share_le": var_le / var,
           "U22": p22["U"], "B22": p22["B"], "U25": p25["U"], "B25": p25["B"],
           "est": p25["est"] - p22["est"], "se": float(np.sqrt(var)), "df": df}
    for lev in (0.90, 0.95):
        tq = stats.t.ppf(0.5 + lev / 2, df)
        row["ci%d_lo" % int(lev * 100)] = row["est"] - tq * row["se"]
        row["ci%d_hi" % int(lev * 100)] = row["est"] + tq * row["se"]
    sec = []
    for k in th22:
        a, b = pool(th22[k][None], 0.95), pool(th25[k][None], 0.95)
        v = a["se"] ** 2 + b["se"] ** 2
        if v > 0:
            dfk = v ** 2 / (a["se"] ** 4 / a["df"] + b["se"] ** 4 / b["df"])
        else:
            dfk = np.inf
        tq = stats.t.ppf(0.975, dfk) if np.isfinite(dfk) else 1.959964
        sec.append({"country": ctx["cnt"], "variant": ctx["tag"], "repeat": ctx["r"], "domain": dom, "metric": k,
                    "est22": a["est"], "se22": a["se"], "ci95_lo22": a["ci_lo"], "ci95_hi22": a["ci_hi"],
                    "est25": b["est"], "se25": b["se"], "ci95_lo25": b["ci_lo"], "ci95_hi25": b["ci_hi"],
                    "delta": b["est"] - a["est"], "delta_se_noLE": float(np.sqrt(v)), "delta_df": dfk,
                    "delta_ci95_lo": b["est"] - a["est"] - tq * np.sqrt(v),
                    "delta_ci95_hi": b["est"] - a["est"] + tq * np.sqrt(v),
                    "n_dropped_rep22": a["n_dropped_replicates"], "n_dropped_rep25": b["n_dropped_replicates"]})
    return row, sec


# ---------------- RQ2 ----------------
def rq2_domain(ctx, dom, y25, R22, lab_masks):
    """Thetas (M, G + 1) per condition for one domain; LE draws for the variance."""
    y22, P22, W22 = ctx["y22"][dom], ctx["P22"][dom], ctx["W22"]
    P25, W25 = ctx["P25"][dom].astype(float), ctx["W25"]
    G1 = W25.shape[1]
    D = len(lab_masks)
    th = {k: np.zeros((M_PV, G1)) for k in ["obs", "pred_a", "e_a", "e_b", "e_c", "e_c_alt", "e_or",
                                            "ece_a", "slope_a", "ece_b", "slope_b", "ece_c", "slope_c",
                                            "ece_or", "slope_or", "red_b", "red_c", "red_c_alt"]}
    e_d = np.zeros((D, M_PV, G1))
    red_d = np.zeros((D, M_PV, G1))
    ece_d = np.zeros((D, M_PV))
    slope_d = np.zeros((D, M_PV))
    em_info = []
    pred_full = {k: np.zeros(M_PV) for k in ["a", "b", "c", "c_alt"]}
    WR = W22 * R22
    for m in range(M_PV):
        obs_v = (y25[m] <= RISK_MAX_CLASS).astype(float)
        obs = colmean(obs_v, W25)
        pf = [risk_prob(P25[m, f]) for f in range(N_FOLDS)]
        pred_a = np.mean([colmean(pf[f], W25) for f in range(N_FOLDS)], axis=0)
        th["obs"][m], th["pred_a"][m], th["e_a"][m] = obs, pred_a, pred_a - obs
        ea, sa = [], []
        for f in range(N_FOLDS):
            edges = ece_edges(pf[f], W25[:, 0])
            ea.append(w_ece(pf[f], obs_v, W25, edges))
            sa.append(w_cal_slope(pf[f], obs_v, W25)[1])
        th["ece_a"][m], th["slope_a"][m] = np.mean(ea, axis=0), np.mean(sa, axis=0)
        # (b) covariate shift: importance-weighted recalibration of the 2022 OOF risk
        p22 = risk_prob(P22[m])
        o22 = (y22[m] <= RISK_MAX_CLASS).astype(float)
        a_b, b_b = w_cal_slope(p22, o22, WR)
        pb, eb, sb = [], [], []
        for f in range(N_FOLDS):
            adj = recal_apply(pf[f], a_b, b_b)
            pb.append(colmean(adj, W25))
            e_, s_ = ece_slope_cols(adj, obs_v, W25)
            eb.append(e_)
            sb.append(s_)
        pred_b = np.mean(pb, axis=0)
        th["e_b"][m], th["ece_b"][m], th["slope_b"][m] = pred_b - obs, np.mean(eb, axis=0), np.mean(sb, axis=0)
        # (c) prior shift: EM; training priors = weighted mean OOF class probabilities (reading ii)
        #     and, as sensitivity, weighted observed 2022 class proportions (reading i)
        ptr_ii = (W22.T @ P22[m]) / W22.sum(axis=0)[:, None]
        Y1 = np.eye(5)[y22[m].astype(int)]
        ptr_i = (W22.T @ Y1) / W22.sum(axis=0)[:, None]
        for nm, ptr in [("e_c", ptr_ii), ("e_c_alt", ptr_i)]:
            pc, ec, sc = [], [], []
            for f in range(N_FOLDS):
                q, conv, its, radj, dlast = em_prior(P25[m, f], W25, ptr)
                pc.append(q[:, :RISK_MAX_CLASS + 1].sum(axis=1))
                em_info.append({"domain": dom, "pv": m + 1, "fold": f, "prior": "ii_oof_mean_prob" if nm == "e_c" else "i_obs_class_prop",
                                "n_hit_maxit": int((~conv).sum()), "iter_max": int(its.max()), "iter_full": int(its[0]),
                                "last_change_max": float(np.nanmax(dlast)),
                                "risk_prior_full": float(q[0, :RISK_MAX_CLASS + 1].sum())})
                if nm == "e_c":
                    e_, s_ = ece_slope_cols(radj, obs_v, W25)
                    ec.append(e_)
                    sc.append(s_)
            pred_c = np.mean(pc, axis=0)
            th[nm][m] = pred_c - obs
            pred_full["c" if nm == "e_c" else "c_alt"][m] = pred_c[0]
            if nm == "e_c":
                th["ece_c"][m], th["slope_c"][m] = np.mean(ec, axis=0), np.mean(sc, axis=0)
        pred_full["a"][m], pred_full["b"][m] = pred_a[0], pred_b[0]
        # (e) oracle
        po, eo, so = [], [], []
        for f in range(N_FOLDS):
            a_o, b_o = w_cal_slope(pf[f], obs_v, W25)
            adj = recal_apply(pf[f], a_o, b_o)
            po.append(colmean(adj, W25))
            e_, s_ = ece_slope_cols(adj, obs_v, W25)
            eo.append(e_)
            so.append(s_)
        th["e_or"][m], th["ece_or"][m], th["slope_or"][m] = np.mean(po, axis=0) - obs, np.mean(eo, axis=0), np.mean(so, axis=0)
        # (d) labelled recalibration on 30% of schools, evaluated on the other 70%
        for s, L in enumerate(lab_masks):
            E = ~L
            ed, ecs, sls = [], [], []
            for f in range(N_FOLDS):
                a_d, b_d = w_cal_slope(pf[f][L], obs_v[L], W25[L])
                adj = recal_apply(pf[f][E], a_d, b_d)
                ed.append(colmean(adj, W25[E]) - colmean(obs_v[E], W25[E]))
                edg = ece_edges(adj[:, 0], W25[E, 0])
                ecs.append(w_ece(adj[:, 0], obs_v[E], W25[E, 0], edg)[0])
                sls.append(w_cal_slope(adj[:, 0], obs_v[E], W25[E, 0])[1][0])
            e_d[s, m] = np.mean(ed, axis=0)
            ece_d[s, m], slope_d[s, m] = np.mean(ecs), np.mean(sls)
            red_d[s, m] = np.abs(th["e_a"][m]) - np.abs(e_d[s, m])
        for k in ["b", "c", "c_alt"]:
            th["red_" + k][m] = np.abs(th["e_a"][m]) - np.abs(th["e_" + k][m])
    # ---- link error: 200 shifts of the 2025 cut scores (full-sample weight) ----
    draws = le_draws(dom)
    Dl = len(draws)
    obs_le = np.zeros((Dl, M_PV))
    OBS = {}
    for j, s in enumerate(draws):
        yy = labels_from_pv(ctx["pv25"][dom], dom, ctx["shift"] + s)
        for m in range(M_PV):
            ov = (yy[m] <= RISK_MAX_CLASS).astype(float)
            obs_le[j, m] = colmean(ov, W25[:, :1])[0]
            OBS.setdefault(m, []).append(ov.astype(np.uint8))
    le = {}
    for k in ["a", "b", "c", "c_alt"]:
        e_j = (pred_full[k][None, :] - obs_le)
        le["e_" + k] = e_j.mean(axis=1)
        if k != "a":
            le["red_" + k] = (np.abs(pred_full["a"][None, :] - obs_le) - np.abs(e_j)).mean(axis=1)
    le["obs"] = obs_le.mean(axis=1)
    ed_le = np.zeros((Dl, D, M_PV))
    for m in range(M_PV):
        OB = np.column_stack(OBS[m]).astype(float)
        pf = [risk_prob(P25[m, f]) for f in range(N_FOLDS)]
        for s, L in enumerate(lab_masks):
            E = ~L
            acc = np.zeros(Dl)
            for f in range(N_FOLDS):
                a_d, b_d = w_cal_multi(pf[f][L], OB[L], W25[L, 0])
                adj = recal_apply(pf[f][E], a_d, b_d)
                wE = W25[E, 0]
                acc += (adj * wE[:, None]).sum(0) / wE.sum() - (OB[E] * wE[:, None]).sum(0) / wE.sum()
            ed_le[:, s, m] = acc / N_FOLDS
    le["e_d"] = ed_le.mean(axis=(1, 2))
    ea_le = pred_full["a"][None, :] - obs_le
    le["red_d"] = (np.abs(ea_le)[:, None, :] - np.abs(ed_le)).mean(axis=(1, 2))
    return th, e_d, red_d, ece_d, slope_d, le, em_info


def rq2_tables(ctx, dom, th, e_d, red_d, ece_d, slope_d, le):
    rows = []
    for k in ["obs", "pred_a", "e_a", "e_b", "e_c", "e_c_alt", "e_or", "red_b", "red_c", "red_c_alt",
              "ece_a", "ece_b", "ece_c", "ece_or", "slope_a", "slope_b", "slope_c", "slope_or"]:
        p = pool(th[k][None], 0.90)
        extra = [(float(np.var(le[k], ddof=1)), np.inf)] if k in le else []
        c = combine(p["est"], p["se"] ** 2, p["df"], extra)
        rows.append({"quantity": k, **c, "T": p["se"] ** 2, "df_br": p["df"], "fmi": p["fmi"],
                     "var_le": extra[0][0] if extra else 0.0, "var_draws": 0.0,
                     "n_dropped_rep": p["n_dropped_replicates"]})
    for k, arr in [("e_d", e_d), ("red_d", red_d)]:
        p = pool(arr.mean(axis=0)[None], 0.90)
        v_draw = float(np.var(arr[:, :, 0].mean(axis=1), ddof=1))
        v_le = float(np.var(le[k], ddof=1))
        c = combine(p["est"], p["se"] ** 2, p["df"], [(v_draw, LAB_DRAWS - 1), (v_le, np.inf)])
        rows.append({"quantity": k, **c, "T": p["se"] ** 2, "df_br": p["df"], "fmi": p["fmi"],
                     "var_le": v_le, "var_draws": v_draw, "n_dropped_rep": p["n_dropped_replicates"]})
    for k, arr in [("ece_d", ece_d), ("slope_d", slope_d)]:
        rows.append({"quantity": k, "est": float(arr.mean()), "se": np.nan, "df": np.nan,
                     "sd_between_draws": float(arr.mean(axis=1).std(ddof=1)),
                     "note": "full-sample weight only; mean over 50 draws, 10 PVs, 5 fold models"})
    T = pd.DataFrame(rows)
    T.insert(0, "domain", dom)
    T.insert(0, "repeat", ctx["r"])
    T.insert(0, "variant", ctx["tag"])
    T.insert(0, "country", ctx["cnt"])
    return T


# ---------------- run one (country, variant, repeat) ----------------
def run_real_like(ctx, out_dir, shift_mult):
    t0 = time.time()
    ctx["shift"] = 0.0
    suffix = "%s_%s_r%d%s" % (ctx["cnt"], ctx["tag"] or "main", ctx["r"],
                              "" if shift_mult == 0 else "_cut%+.2fLE" % shift_mult)
    # domain classifier (shared by both domains): full-2022 preprocessing state, standardised
    st = fit_prep(ctx["F22"], np.ones(ctx["n22"], dtype=bool), NOMINAL, True)
    X22, nm = apply_prep(ctx["F22"], st)
    X25, nm25 = apply_prep(ctx["F25"], st)
    assert nm == nm25
    R22, dc_diag = domain_classifier(X22, X25, ctx["W22"], ctx["W25"])
    dc_full = dc_diag[0]
    n_dc_fail = sum(1 for d in dc_diag[1:] if not d["converged"])
    log("domain classifier: AUC %.4f, r cap %.3f, max r %.3f, truncated share %.4f, n_eff 2022 %.0f -> %.0f; non-converged fits %d of %d"
        % (dc_full["auc_domain_full"], dc_full["r_cap_full"], dc_full["r_max_untrunc_full"], dc_full["share_truncated_w_full"],
           dc_full["neff_22_w"], dc_full["neff_22_w_times_r"], n_dc_fail, len(dc_diag) - 1))
    lab_masks = [label_split(ctx["sch25"], ctx["strata25"], s) for s in range(1, LAB_DRAWS + 1)]
    lab_share = [float(L.mean()) for L in lab_masks]
    rq1_rows, sec_rows, rq2_t, em_all, thetas = [], [], [], [], {}
    for dom in DOMAINS:
        shift = shift_mult * LINK_ERROR[dom]
        ctx["shift"] = shift
        th22, th25, var_le, y25 = rq1_domain(ctx, dom, shift)
        row, sec = rq1_tables(ctx, dom, th22, th25, var_le)
        row["cut_shift"] = shift
        rq1_rows.append(row)
        sec_rows += sec
        th, e_d, red_d, ece_d, slope_d, le, em_info = rq2_domain(ctx, dom, y25, R22, lab_masks)
        T2 = rq2_tables(ctx, dom, th, e_d, red_d, ece_d, slope_d, le)
        T2["cut_shift"] = shift
        rq2_t.append(T2)
        em_all += em_info
        thetas.update({"%s_qwk22" % dom: th22["qwk"], "%s_qwk25" % dom: th25["qwk"]})
        thetas.update({"%s_%s" % (dom, k): v for k, v in th.items()})
        thetas.update({"%s_e_d" % dom: e_d})
        log("%s done (%.0f s)" % (dom, time.time() - t0))
    T1 = tost_holm(pd.DataFrame(rq1_rows), MARGIN_QWK)
    T2 = pd.concat(rq2_t, ignore_index=True)
    h2 = tost_holm(T2[T2.quantity == "e_a"].reset_index(drop=True), MARGIN_ERR)
    h2["floor_rule_no_error_to_reduce"] = (h2.est.abs() < MARGIN_ERR) & (h2.ci90_lo > -MARGIN_ERR) & (h2.ci90_hi < MARGIN_ERR)
    role = "primary" if (ctx["cnt"], ctx["tag"], ctx["r"]) == PRIMARY and shift_mult == 0 else "secondary_or_sensitivity"
    for t in (T1, h2):
        t["analysis_role"] = role
        t["mode"] = ctx["mode"]
    T1.to_csv(os.path.join(out_dir, "rq1_%s.csv" % suffix), index=False)
    pd.DataFrame(sec_rows).to_csv(os.path.join(out_dir, "rq1_secondary_metrics_%s.csv" % suffix), index=False)
    T2.to_csv(os.path.join(out_dir, "rq2_%s.csv" % suffix), index=False)
    h2.to_csv(os.path.join(out_dir, "rq2_h2_tost_%s.csv" % suffix), index=False)
    pd.DataFrame(em_all).to_csv(os.path.join(out_dir, "rq2_em_convergence_%s.csv" % suffix), index=False)
    pd.DataFrame([{**dc_full, "n_fits": len(dc_diag) - 1, "n_not_converged": n_dc_fail,
                   "label_share_min": min(lab_share), "label_share_max": max(lab_share),
                   "label_share_mean": float(np.mean(lab_share))}]).to_csv(
        os.path.join(out_dir, "rq2_diagnostics_%s.csv" % suffix), index=False)
    np.savez_compressed(os.path.join(out_dir, "thetas_%s.npz" % suffix), **thetas)
    log("RQ1 (%s):\n%s" % (suffix, T1[["domain", "qwk22", "qwk25", "est", "se", "df", "share_le", "ci90_lo", "ci90_hi",
                                       "p_tost", "ci_holm_lo", "ci_holm_hi", "decision"]].round(4).to_string(index=False)))
    show = T2[T2.quantity.isin(["e_a", "e_b", "e_c", "e_c_alt", "e_d", "e_or", "red_b", "red_c", "red_d",
                                "ece_a", "ece_b", "ece_c", "ece_or", "slope_a", "slope_b", "slope_c", "slope_or"])]
    log("RQ2 (%s):\n%s" % (suffix, show[["domain", "quantity", "est", "se", "df", "ci95_lo", "ci95_hi", "var_le", "var_draws"]].round(5).to_string(index=False)))
    log("H2 (%s):\n%s" % (suffix, h2[["domain", "est", "se", "df", "p_tost", "ci_holm_lo", "ci_holm_hi", "decision",
                                      "floor_rule_no_error_to_reduce"]].round(5).to_string(index=False)))
    return T1, T2, h2, em_all, thetas


# ---------------- artificial shift inside 2022 (registered check before unblinding) ----------------
SHIFT_SEED = 777
SHIFT_K = 20
SHIFT_DELTAS = [-0.10, -0.05, 0.0, 0.05, 0.10]
LABEL_DELTAS = [-0.10, -0.05, 0.05, 0.10]
COV_GAMMAS = [-0.5, 0.5]
SHIFT_LAB_DRAWS = 10


def shift_eval(ctx, dom, A, XA, XT_all, tid, WT, sch_t, strata_t, same_w):
    """Source = 2022 schools A (OOF predictions, labels, weights); target = students tid of the
    2022 data with weights WT (M, n_t) (per PV when same_w is False). Full-sample weight only.
    Returns per-method error averaged over PVs and the true target proportion."""
    yA, PA = ctx["y22"][dom][:, A], ctx["P22"][dom][:, A]
    wA = ctx["W22"][A, 0]
    yT, PT = ctx["y22"][dom][:, tid], ctx["P22"][dom][:, tid]
    XT = XT_all[tid]
    lab_masks = [label_split(sch_t, strata_t, s) for s in range(1, SHIFT_LAB_DRAWS + 1)]
    res = {k: [] for k in ["truth", "a", "b", "c", "c_alt", "d", "d_abs", "em_hit_maxit_c", "em_hit_maxit_c_alt"]}
    rA = None
    for m in range(M_PV):
        w = WT[m]
        W1 = w[:, None]
        if rA is None or not same_w:
            R, _ = domain_classifier(XA, XT, wA[:, None], W1)
            rA = R[:, 0]
        o = (yT[m] <= RISK_MAX_CLASS).astype(float)
        truth = colmean(o, W1)[0]
        pT = risk_prob(PT[m])
        res["truth"].append(truth)
        res["a"].append(colmean(pT, W1)[0] - truth)
        oA = (yA[m] <= RISK_MAX_CLASS).astype(float)
        a_b, b_b = w_cal_slope(risk_prob(PA[m]), oA, (wA * rA)[:, None])
        res["b"].append(colmean(recal_apply(pT, a_b, b_b), W1)[0] - truth)
        ptr_ii = (wA @ PA[m]) / wA.sum()
        ptr_i = (wA @ np.eye(5)[yA[m].astype(int)]) / wA.sum()
        for nm, ptr in [("c", ptr_ii), ("c_alt", ptr_i)]:
            q, conv, its, _, dlast = em_prior(PT[m], W1, ptr[None, :])
            res[nm].append(q[0, :RISK_MAX_CLASS + 1].sum() - truth)
            res["em_hit_maxit_" + nm].append(float(not conv[0]))
        ed = []
        for L in lab_masks:
            E = ~L
            a_d, b_d = w_cal_slope(pT[L], o[L], W1[L])
            ed.append(colmean(recal_apply(pT[E], a_d, b_d), W1[E])[0] - colmean(o[E], W1[E])[0])
        res["d"].append(float(np.mean(ed)))
        res["d_abs"].append(float(np.mean(np.abs(ed))))
    return {k: float(np.nanmean(v)) for k, v in res.items()}


def school_tilt_lambda(qs, wsum, target):
    def prev(lam):
        z = lam * (qs - qs.mean())
        pi = np.exp(z - z.max())
        return float((pi * wsum * qs).sum() / (pi * wsum).sum())
    lo, hi = -200.0, 200.0
    if not (prev(lo) <= target <= prev(hi)):
        return np.nan
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if prev(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def run_shift_test(ctx, out_dir):
    t0 = time.time()
    n = ctx["n22"]
    Amask = label_split(ctx["sch22"], ctx["strata22"], SHIFT_SEED, share_tenths=5)
    A = np.where(Amask)[0]
    B = np.where(~Amask)[0]
    stA = fit_prep(ctx["F22"], Amask, NOMINAL, True)
    Xall, _ = apply_prep(ctx["F22"], stA)
    XA = Xall[A]
    w0 = ctx["W22"][:, 0]
    sch, strata = ctx["sch22"], ctx["strata22"]
    rows = []
    log("shift test: source schools %d (students %d), target schools %d (students %d)"
        % (len(np.unique(sch[A])), len(A), len(np.unique(sch[B])), len(B)))
    for dom in DOMAINS:
        yB = ctx["y22"][dom][:, B]
        riskB = (yB <= RISK_MAX_CLASS).astype(float)
        base = float(np.mean(colmean(riskB.T, np.repeat(w0[B][:, None], M_PV, axis=1))))
        # (i) resampling target schools with probabilities tilted by the school risk share
        sB = sch[B]
        us = np.unique(sB)
        qs = np.array([np.mean([np.sum(w0[B][sB == s] * riskB[m][sB == s]) / np.sum(w0[B][sB == s]) for m in range(M_PV)]) for s in us])
        wsum = np.array([w0[B][sB == s].sum() for s in us])
        members = {s: B[sB == s] for s in us}
        st_of = {s: strata[B][sB == s][0] for s in us}
        for dlt in SHIFT_DELTAS:
            lam = school_tilt_lambda(qs, wsum, base + dlt)
            if not np.isfinite(lam):
                log("%s school shift %+.2f not reachable; skipped" % (dom, dlt))
                continue
            z = lam * (qs - qs.mean())
            pi = np.exp(z - z.max())
            pi /= pi.sum()
            for k in range(SHIFT_K):
                rng = np.random.default_rng(10000 + k)
                draw = rng.choice(len(us), size=len(us), replace=True, p=pi)
                tid = np.concatenate([members[us[j]] for j in draw])
                psch = np.concatenate([np.full(len(members[us[j]]), i) for i, j in enumerate(draw)])
                pst = np.concatenate([np.full(len(members[us[j]]), st_of[us[j]], dtype=object) for j in draw]).astype(str)
                WT = np.repeat(w0[tid][None, :], M_PV, axis=0)
                r = shift_eval(ctx, dom, A, XA, Xall, tid, WT, psch, pst, True)
                rows.append({"domain": dom, "family": "school_resample_prior", "param": dlt, "k": k,
                             "lambda": lam, "base_B": base, "realised_shift": r["truth"] - base, **r})
        # (ii) pure label shift: risk students reweighted per PV (p(x | y) unchanged)
        for dlt in LABEL_DELTAS:
            WT = np.zeros((M_PV, len(B)))
            for m in range(M_PV):
                p0 = float(np.sum(w0[B] * riskB[m]) / np.sum(w0[B]))
                p1 = p0 + dlt
                kap = p1 * (1 - p0) / (p0 * (1 - p1))
                WT[m] = w0[B] * np.where(riskB[m] == 1, kap, 1.0)
            r = shift_eval(ctx, dom, A, XA, Xall, B, WT, sch[B], strata[B], False)
            rows.append({"domain": dom, "family": "label_shift", "param": dlt, "k": 0, "lambda": np.nan,
                         "base_B": base, "realised_shift": r["truth"] - base, **r})
        # (iii) covariate shift: reweighting by exp(gamma * standardised SES composite)
        ses = ctx["ses22"][B]
        zs = np.where(np.isnan(ses), 0.0, (ses - np.nanmean(ses)) / np.nanstd(ses))
        for gam in COV_GAMMAS:
            WT = np.repeat((w0[B] * np.exp(gam * zs))[None, :], M_PV, axis=0)
            r = shift_eval(ctx, dom, A, XA, Xall, B, WT, sch[B], strata[B], True)
            rows.append({"domain": dom, "family": "covariate_shift_ses", "param": gam, "k": 0, "lambda": np.nan,
                         "base_B": base, "realised_shift": r["truth"] - base, **r})
        log("%s shift test done (%.0f s)" % (dom, time.time() - t0))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(out_dir, "shift_test_raw_%s.csv" % ctx["cnt"]), index=False)
    agg = []
    for (dom, fam, prm), g in T.groupby(["domain", "family", "param"]):
        row = {"domain": dom, "family": fam, "param": prm, "n_rep": len(g),
               "realised_shift_pp": 100 * g.realised_shift.mean(),
               "em_share_hit_maxit_c": g.em_hit_maxit_c.mean(), "em_share_hit_maxit_c_alt": g.em_hit_maxit_c_alt.mean()}
        for k in ["a", "b", "c", "c_alt", "d"]:
            row["mean_err_pp_" + k] = 100 * g[k].mean()
            row["mean_abs_err_pp_" + k] = 100 * (g["d_abs"].mean() if k == "d" else g[k].abs().mean())
            row["sd_err_pp_" + k] = 100 * g[k].std(ddof=1) if len(g) > 1 else np.nan
        agg.append(row)
    TA = pd.DataFrame(agg)
    TA.to_csv(os.path.join(out_dir, "shift_test_summary_%s.csv" % ctx["cnt"]), index=False)
    cols = ["domain", "family", "param", "realised_shift_pp"] + ["mean_err_pp_" + k for k in ["a", "b", "c", "c_alt", "d"]] + ["mean_abs_err_pp_d"]
    log("shift test summary (errors in pp; a unadjusted, b covariate, c EM prior (OOF mean), c_alt EM prior (observed), d labelled 30%%):\n%s"
        % TA[cols].round(2).to_string(index=False))
    return TA


# ---------------- main ----------------
def fake_identity_checks(T1, T2, thetas, out_dir, ctx):
    sec = pd.read_csv(os.path.join(out_dir, "rq1_secondary_metrics_%s_%s_r%d.csv" % (ctx["cnt"], ctx["tag"] or "main", ctx["r"])))
    chk = []
    for dom in DOMAINS:
        r1 = T1[T1.domain == dom].iloc[0]
        t2 = T2[T2.domain == dom].set_index("quantity")
        e22 = sec[(sec.domain == dom) & (sec.metric == "prop_below_L2_err")].est22.iloc[0]
        items = [("delta_qwk_is_0", abs(r1.est), 1e-12),
                 ("T25_equals_T22", abs(r1.T25 - r1.T22), 1e-15),
                 ("e_a_equals_OOF_error_2022", abs(t2.loc["e_a", "est"] - e22), 1e-12),
                 ("e_b_is_0_all_replicates", float(np.abs(thetas["%s_e_b" % dom]).max()), 1e-6),
                 ("e_c_equals_e_a_all_replicates", float(np.abs(thetas["%s_e_c" % dom] - thetas["%s_e_a" % dom]).max()), 1e-9),
                 ("oracle_e_is_0_all_replicates", float(np.abs(thetas["%s_e_or" % dom]).max()), 1e-6),
                 ("oracle_slope_is_1_all_replicates", float(np.abs(thetas["%s_slope_or" % dom] - 1).max()), 1e-6)]
        for nm, v, tol in items:
            chk.append({"domain": dom, "check": nm, "value": v, "tolerance": tol, "pass": bool(v <= tol)})
    C = pd.DataFrame(chk)
    C.to_csv(os.path.join(out_dir, "fake_identity_checks_%s_%s_r%d.csv" % (ctx["cnt"], ctx["tag"] or "main", ctx["r"])), index=False)
    log("fake_identity checks:\n%s" % C.to_string(index=False))
    assert C["pass"].all(), "fake_identity checks failed"


def main():
    global IN01
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["fake_identity", "fake_insample", "shift_test", "real"])
    ap.add_argument("--country", default="IDN")
    ap.add_argument("--tag", default="")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--cut_shift_le", type=float, default=0.0, help="deterministic 2025 cut-score shift in LE units")
    ap.add_argument("--in01", type=str, default=IN01, help="feature folder (p2_s6_01 or a p2_s6_01b variant)")
    args = ap.parse_args()
    IN01 = args.in01
    assert args.tag in VARIANT_DROP
    out_dir = os.path.join(OUT_ROOT, args.mode)
    os.makedirs(out_dir, exist_ok=True)
    versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "scipy": scipy.__version__, "script": "p2_s6_03_rq1_rq2.py", "version_tag": VERSION_TAG,
                "script_sha256": sha256_file(os.path.abspath(__file__)), "args": vars(args),
                "le_seed": LE_SEED, "le_draws": LE_DRAWS, "link_error": LINK_ERROR, "lab_draws": LAB_DRAWS,
                "em_tol": EM_TOL, "em_maxit": EM_MAXIT, "trunc_q": TRUNC_Q, "dc_ridge": DC_RIDGE,
                "start_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    log("versions %s" % versions)
    ctx = load_ctx(args.country, args.tag, args.repeat, "real" if args.mode == "real" else
                   ("fake_identity" if args.mode in ("fake_identity", "shift_test") else "fake_insample"))
    ctx["mode"] = args.mode
    tag = "%s_%s_r%d" % (args.country, args.tag or "main", args.repeat)
    if args.mode == "shift_test":
        run_shift_test(ctx, out_dir)
    else:
        T1, T2, h2, em, thetas = run_real_like(ctx, out_dir, args.cut_shift_le)
        if args.mode == "fake_identity":
            fake_identity_checks(T1, T2, thetas, out_dir, ctx)
    versions["end_utc"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    with open(os.path.join(out_dir, "versions_%s_%s.json" % (args.mode, tag)), "w") as fh:
        json.dump(versions, fh, indent=1, default=str)
    with open(os.path.join(out_dir, "log_%s_%s%s.txt" % (args.mode, tag, "" if args.cut_shift_le == 0 else "_cut%+.2fLE" % args.cut_shift_le)), "w") as fh:
        fh.write("\n".join(LINES) + "\n")
    log("done")


if __name__ == "__main__":
    main()
