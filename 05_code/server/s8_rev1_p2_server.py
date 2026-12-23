# s8_rev1_p2_server.py
# VERSION_TAG: P2_S8_REV1_SERVER_V1 (2026-12-23)
# Project pisa_idn_xai, P2 (p2_crosscycle), stage S8, review round 1, decision D84.
# POST HOC, EXPLORATORY analyses on the unblinded 2025 labels for the primary run (IDN, main, r = 1).
# Imports the registered analysis module p2_s6_03_rq1_rq2.py (unchanged) and reuses its data loader
# (manifest-verified predictions, hash-checked 2025 PVs), metric library, pooling and LE draws.
# Parts (one domain per job except E):
#   A  direct design-based estimate from the 30% labelled schools and the difference (model-assisted)
#      estimator, on the same 50 school draws as condition d (seeds 1..50), error on the other 70%;
#      paired comparisons with condition d (thetas of the registered run).
#   B  decomposition of condition b: unweighted recalibration of the 2022 OOF risk (rho = 1), b0;
#      recalibration component e_b0 - e_a and weighting component e_b - e_b0; 2022 OOF overprediction.
#   C  EM variants: registered 5-class EM with per-fold convergence flags and the registered drop rule
#      (non-converged fold models dropped); binary EM on P(risk); EM after bias-corrected temperature
#      scaling (BCTS) fitted on the 2022 OOF predictions; BBSE (5-class and binary, hard predictions).
#   D  QWK diagnostics: 2025 QWK as mean of fold-model QWKs (registered), of the fold-averaged
#      probabilities, and with a random fold model per student (pooled like the 2022 OOF predictions);
#      QWK with 2025 weights reweighted to the 2022 class distribution; ordinal C-index (expected class).
#   E  attribution: change in the 2022 OOF predicted share when 2022 is reweighted to the 2025
#      distribution of one predictor group (domain classifier on that group, registered settings),
#      next to the observed change of the predicted share; full domain-classifier coefficients.
# Variance as registered: per PV and Fay BRR weight (80 replicates), Rubin, Barnard-Rubin df; LE by
# 200 cut-score draws (seed 20261213) for label-dependent quantities; between-draw variance of one
# labelled subset for part A. Adjustment parameters re-estimated per replicate weight.
# Run: OPENBLAS_NUM_THREADS=6 /opt/conda/bin/python s8_rev1_p2_server.py --part A --domain READ
import os
import sys
import json
import time
import argparse
import platform
import numpy as np
import pandas as pd
import scipy
from scipy import stats, optimize

CODE = "/home/jovyan/0_azm/PISA/code"
sys.path.insert(0, CODE)
import p2_s6_03_rq1_rq2 as B  # noqa: E402

OUT = os.path.join(CODE, "out", "p2_s8_rev1")
VERSION_TAG = "P2_S8_REV1_SERVER_V1"
THETAS = os.path.join(CODE, "out", "p2_s6_03", "real", "thetas_IDN_main_r1.npz")
CNT, TAG, REP = "IDN", "", 1
M, NF, K = B.M_PV, B.N_FOLDS, B.N_CLASS
RK = B.RISK_MAX_CLASS + 1
GROUPS = {
    "ses": ["SES_H", "ESCS"],
    "gender": ["ST004D01T"],
    "school": list(B.SCH_FEATS),
    "ict_digital": ["ICTRES", "ST326Q01JA", "ST326Q02JA", "ST326Q03JA", "ST326Q04JA", "ST326Q05JA", "ST326Q06JA"],
    "schooling": ["GRADE", "REPEAT", "SKIPPING", "TARDYSD", "ST226Q01JA", "ST125Q01NA", "ISCEDP"],
    "wellbeing_support": ["BELONG", "BULLIED", "FEELSAFE", "FAMSUP"],
    "home_time_use": ["ST022Q01TA", "HOMELANG", "WORKPAY", "EXERPRAC", "ST296Q03JA", "ST296Q04JA"],
}
SEED_RANDFOLD = 20261223


def log(msg):
    B.log(msg)


# ---------------- summaries ----------------
def summ_mg(arr, le_vals=None, name=""):
    """arr (M, G1); PVs whose full-sample value is NaN are dropped. le_vals: per-draw values (Dl,)."""
    arr = np.asarray(arr, dtype=float)
    keep = np.isfinite(arr[:, 0])
    p = B.pool(arr[keep][None], 0.90)
    v_le = float(np.var(le_vals, ddof=1)) if le_vals is not None else 0.0
    extra = [(v_le, np.inf)] if le_vals is not None else []
    c = B.combine(p["est"], p["se"] ** 2, p["df"], extra)
    return {"quantity": name, **c, "T": p["se"] ** 2, "df_br": p["df"], "fmi": p["fmi"], "var_le": v_le,
            "var_draws": 0.0, "M_used": int(keep.sum()), "n_dropped_rep": p["n_dropped_replicates"]}


def summ_draws(arr, le_vals, name=""):
    """arr (D, M, G1) over labelled-school draws; as the registered e_d: PV/replicate variance of the
    draw-averaged estimate + variance of one draw + LE variance."""
    p = B.pool(arr.mean(axis=0)[None], 0.90)
    one = arr[:, :, 0].mean(axis=1)
    v_draw = float(np.var(one, ddof=1))
    v_le = float(np.var(le_vals, ddof=1)) if le_vals is not None else 0.0
    c = B.combine(p["est"], p["se"] ** 2, p["df"], [(v_draw, arr.shape[0] - 1), (v_le, np.inf)])
    return {"quantity": name, **c, "T": p["se"] ** 2, "df_br": p["df"], "fmi": p["fmi"], "var_le": v_le,
            "var_draws": v_draw, "sd_single_draw": float(np.sqrt(v_draw)),
            "rmse_single_draw": float(np.sqrt(np.mean(one ** 2))), "M_used": M,
            "n_dropped_rep": p["n_dropped_replicates"]}


def contrast_rows(dom, th22, th25, le25=None, le22const=None, name=""):
    """Cross-cycle contrast of a metric: th22, th25 (M, G1); le25 per-draw 2025 values (Dl,)."""
    a, b = B.pool(th22[None], 0.90), B.pool(th25[None], 0.90)
    T22, T25 = a["se"] ** 2, b["se"] ** 2
    v_le = float(np.var(le25, ddof=1)) if le25 is not None else 0.0
    var = T22 + T25 + v_le
    df = var ** 2 / (T22 ** 2 / a["df"] + T25 ** 2 / b["df"])
    row = {"domain": dom, "quantity": name, "est22": a["est"], "se22": a["se"], "est25": b["est"], "se25": b["se"],
           "est": b["est"] - a["est"], "se": float(np.sqrt(var)), "df": df, "var_le": v_le,
           "share_le": v_le / var if var > 0 else np.nan}
    for lev in (0.90, 0.95):
        tq = stats.t.ppf(0.5 + lev / 2, df)
        row["ci%d_lo" % int(lev * 100)] = row["est"] - tq * row["se"]
        row["ci%d_hi" % int(lev * 100)] = row["est"] + tq * row["se"]
    return row


def obs_le_matrix(ctx, dom):
    """OB[m] (n25, Dl) binary risk labels under the 200 LE cut-score draws; obs_le (Dl, M) full weight."""
    W0 = ctx["W25"][:, 0]
    draws = B.le_draws(dom)
    OB = {m: np.zeros((ctx["n25"], len(draws)), dtype=np.uint8) for m in range(M)}
    obs_le = np.zeros((len(draws), M))
    for j, s in enumerate(draws):
        yy = B.labels_from_pv(ctx["pv25"][dom], dom, s)
        for m in range(M):
            ov = (yy[m] <= B.RISK_MAX_CLASS)
            OB[m][:, j] = ov
            obs_le[j, m] = (ov * W0).sum() / W0.sum()
    return OB, obs_le, draws


# ---------------- part A: direct and difference estimators ----------------
def part_A(ctx, dom, z):
    P25, W25 = ctx["P25"][dom].astype(float), ctx["W25"]
    y25 = B.labels_from_pv(ctx["pv25"][dom], dom, 0.0)
    G1 = W25.shape[1]
    masks = [B.label_split(ctx["sch25"], ctx["strata25"], s) for s in range(1, B.LAB_DRAWS + 1)]
    D = len(masks)
    e_a, pred_a, e_d = z[dom + "_e_a"], z[dom + "_pred_a"], z[dom + "_e_d"]
    e_dir = np.zeros((D, M, G1))
    e_diff = np.zeros((D, M, G1))
    chk = 0.0
    for m in range(M):
        obs_v = (y25[m] <= B.RISK_MAX_CLASS).astype(float)
        pf = [B.risk_prob(P25[m, f]) for f in range(NF)]
        pbar = np.mean(pf, axis=0)
        chk = max(chk, float(np.abs(B.colmean(pbar, W25) - B.colmean(obs_v, W25) - e_a[m]).max()))
        for s, L in enumerate(masks):
            E = ~L
            oL, oE = B.colmean(obs_v[L], W25[L]), B.colmean(obs_v[E], W25[E])
            pL, pE = B.colmean(pbar[L], W25[L]), B.colmean(pbar[E], W25[E])
            e_dir[s, m] = oL - oE
            e_diff[s, m] = (pE - oE) - (pL - oL)
    log("A %s check: max |recomputed e_a - registered e_a| = %.2e" % (dom, chk))
    assert chk < 1e-10
    # reproduce the registered e_d for draw 1, PV 1
    obs_v = (y25[0] <= B.RISK_MAX_CLASS).astype(float)
    L = masks[0]
    E = ~L
    ed = []
    for f in range(NF):
        pf = B.risk_prob(P25[0, f])
        a_d, b_d = B.w_cal_slope(pf[L], obs_v[L], W25[L])
        adj = B.recal_apply(pf[E], a_d, b_d)
        ed.append(B.colmean(adj, W25[E]) - B.colmean(obs_v[E], W25[E]))
    chk_d = float(np.abs(np.mean(ed, axis=0) - e_d[0, 0]).max())
    log("A %s check: max |recomputed e_d (draw 1, PV1) - registered| = %.2e" % (dom, chk_d))
    assert chk_d < 1e-9
    # LE draws
    OB, obs_le, draws = obs_le_matrix(ctx, dom)
    Dl = len(draws)
    W0 = W25[:, 0]
    dir_le = np.zeros((Dl, D, M))
    diff_le = np.zeros((Dl, D, M))
    d_le = np.zeros((Dl, D, M))
    for m in range(M):
        OBm = OB[m].astype(float)
        pf = [B.risk_prob(P25[m, f]) for f in range(NF)]
        pbar = np.mean(pf, axis=0)
        for s, L in enumerate(masks):
            E = ~L
            wL, wE = W0[L], W0[E]
            mL = (OBm[L] * wL[:, None]).sum(0) / wL.sum()
            mE = (OBm[E] * wE[:, None]).sum(0) / wE.sum()
            pL = (pbar[L] * wL).sum() / wL.sum()
            pE = (pbar[E] * wE).sum() / wE.sum()
            dir_le[:, s, m] = mL - mE
            diff_le[:, s, m] = (pE - mE) - (pL - mL)
            acc = np.zeros(Dl)
            for f in range(NF):
                a_d, b_d = B.w_cal_multi(pf[f][L], OBm[L], wL)
                adj = B.recal_apply(pf[f][E], a_d, b_d)
                acc += (adj * wE[:, None]).sum(0) / wE.sum() - mE
            d_le[:, s, m] = acc / NF
        log("A %s LE PV%d done" % (dom, m + 1))
    ea_le = pred_a[None, :, 0] - obs_le                     # (Dl, M)
    abs_ea = np.abs(e_a)[None]
    q = {"e_dir": (e_dir, dir_le), "e_diff": (e_diff, diff_le), "e_d": (e_d, d_le),
         "red_dir": (abs_ea - np.abs(e_dir), np.abs(ea_le)[:, None, :] - np.abs(dir_le)),
         "red_diff": (abs_ea - np.abs(e_diff), np.abs(ea_le)[:, None, :] - np.abs(diff_le)),
         "red_d": (abs_ea - np.abs(e_d), np.abs(ea_le)[:, None, :] - np.abs(d_le)),
         "d_better_than_dir": (np.abs(e_dir) - np.abs(e_d), np.abs(dir_le) - np.abs(d_le)),
         "d_better_than_diff": (np.abs(e_diff) - np.abs(e_d), np.abs(diff_le) - np.abs(d_le)),
         "diff_better_than_dir": (np.abs(e_dir) - np.abs(e_diff), np.abs(dir_le) - np.abs(diff_le))}
    rows = [summ_draws(arr, le.mean(axis=(1, 2)), k) for k, (arr, le) in q.items()]
    # registered e_d row must be reproduced (LE recomputed with the registered code path)
    T = pd.DataFrame(rows)
    np.savez_compressed(os.path.join(OUT, "values_A_%s.npz" % dom), e_dir=e_dir, e_diff=e_diff,
                        dir_le=dir_le.mean(axis=(1, 2)), diff_le=diff_le.mean(axis=(1, 2)), d_le=d_le.mean(axis=(1, 2)))
    return T


# ---------------- part B: decomposition of condition b ----------------
def part_B(ctx, dom, z):
    y22, P22, W22 = ctx["y22"][dom], ctx["P22"][dom], ctx["W22"]
    P25, W25 = ctx["P25"][dom].astype(float), ctx["W25"]
    y25 = B.labels_from_pv(ctx["pv25"][dom], dom, 0.0)
    G1 = W25.shape[1]
    e_a, e_b, pred_a = z[dom + "_e_a"], z[dom + "_e_b"], z[dom + "_pred_a"]
    e_b0 = np.zeros((M, G1))
    over22 = np.zeros((M, G1))
    slope0 = np.zeros((M, G1))
    int0 = np.zeros((M, G1))
    for m in range(M):
        obs = B.colmean((y25[m] <= B.RISK_MAX_CLASS).astype(float), W25)
        p22 = B.risk_prob(P22[m])
        o22 = (y22[m] <= B.RISK_MAX_CLASS).astype(float)
        a0, b0 = B.w_cal_slope(p22, o22, W22)
        int0[m], slope0[m] = a0, b0
        over22[m] = B.colmean(p22, W22) - B.colmean(o22, W22)
        pb = [B.colmean(B.recal_apply(B.risk_prob(P25[m, f]), a0, b0), W25) for f in range(NF)]
        e_b0[m] = np.mean(pb, axis=0) - obs
    OB, obs_le, draws = obs_le_matrix(ctx, dom)
    pred_b0_full = e_b0[:, 0] + z[dom + "_obs"][:, 0]
    pred_b_full = e_b[:, 0] + z[dom + "_obs"][:, 0]
    b0_le = (pred_b0_full[None] - obs_le).mean(axis=1)
    b_le = (pred_b_full[None] - obs_le).mean(axis=1)
    ea_le = pred_a[None, :, 0] - obs_le
    red_b0_le = (np.abs(ea_le) - np.abs(pred_b0_full[None] - obs_le)).mean(axis=1)
    rows = [summ_mg(e_b0, b0_le, "e_b0_unweighted_recal"),
            summ_mg(e_b, b_le, "e_b_registered"),
            summ_mg(np.abs(e_a) - np.abs(e_b0), red_b0_le, "red_b0"),
            summ_mg(e_b0 - e_a, None, "component_recalibration_e_b0_minus_e_a"),
            summ_mg(e_b - e_b0, None, "component_weighting_e_b_minus_e_b0"),
            summ_mg(over22, None, "oof_overprediction_2022"),
            summ_mg(int0, None, "recal_intercept_unweighted"),
            summ_mg(slope0, None, "recal_slope_unweighted")]
    np.savez_compressed(os.path.join(OUT, "values_B_%s.npz" % dom), e_b0=e_b0, over22=over22)
    return pd.DataFrame(rows)


# ---------------- part C: EM variants and BBSE ----------------
def softmax(S):
    S = S - S.max(axis=-1, keepdims=True)
    E = np.exp(S)
    return E / E.sum(axis=-1, keepdims=True)


def bcts_fit(Z, y, w):
    """Bias-corrected temperature scaling (Alexandari et al., 2020): softmax(Z / T + b), b_0 = 0,
    weighted NLL. Z (n, K) log-probabilities, y int (n,), w (n,) weights."""
    w = w / w.sum()
    Y = np.eye(Z.shape[1])[y]

    def f(th):
        T = np.exp(th[0])
        b = np.concatenate([[0.0], th[1:]])
        S = Z / T + b
        S = S - S.max(axis=1, keepdims=True)
        lse = np.log(np.exp(S).sum(axis=1))
        nll = -(w * ((S * Y).sum(axis=1) - lse)).sum()
        Pp = np.exp(S - lse[:, None])
        G = w[:, None] * (Pp - Y)
        g_logT = (G * (-Z / T)).sum()
        g_b = G.sum(axis=0)[1:]
        return nll, np.concatenate([[g_logT], g_b])
    r = optimize.minimize(f, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B")
    return float(np.exp(r.x[0])), np.concatenate([[0.0], r.x[1:]]), bool(r.success)


def em_batched(Pg, W, ptr, tol=B.EM_TOL, maxit=B.EM_MAXIT):
    """B.em_prior with a separate posterior matrix per weight column: Pg (G, n, K), W (n, G), ptr (G, K)."""
    G1 = W.shape[1]
    q = ptr.copy()
    conv = np.zeros(G1, dtype=bool)
    wsum = W.sum(axis=0)
    for it in range(1, maxit + 1):
        rho = q / ptr
        den = np.einsum("gnk,gk->gn", Pg, rho)
        qn = rho * np.einsum("ng,gnk->gk", W / den.T, Pg) / wsum[:, None]
        d = np.max(np.abs(qn - q), axis=1)
        upd = ~conv
        q[upd] = qn[upd]
        conv = conv | (d < tol)
        if conv.all():
            break
    return q, conv


def bbse(C, mu, psrc):
    """Black-box shift estimation (Lipton et al., 2018): C (K, K) joint P(yhat = i, y = j) on the source,
    mu (K,) target share of yhat; returns raw target prior q = w * psrc, clipped-renormalised q."""
    w = np.linalg.lstsq(C, mu, rcond=None)[0]
    q = w * psrc
    qc = np.clip(w, 0, None) * psrc
    qc = qc / qc.sum() if qc.sum() > 0 else qc
    return q, qc


def part_C(ctx, dom, z):
    y22, P22, W22 = ctx["y22"][dom], ctx["P22"][dom], ctx["W22"]
    P25, W25 = ctx["P25"][dom].astype(float), ctx["W25"]
    y25 = B.labels_from_pv(ctx["pv25"][dom], dom, 0.0)
    G1 = W25.shape[1]
    e_a, e_c = z[dom + "_e_a"], z[dom + "_e_c"]
    keys = ["c5", "cbin", "cbcts", "bbse5", "bbse5_clip", "bbse2", "bbse2_clip"]
    R = {k: np.zeros((M, NF, G1)) for k in keys}
    CV = {k: np.zeros((M, NF, G1), dtype=bool) for k in ["c5", "cbin", "cbcts"]}
    obs = np.zeros((M, G1))
    diag = []
    oh = np.eye(K)
    for m in range(M):
        t0 = time.time()
        obs[m] = B.colmean((y25[m] <= B.RISK_MAX_CLASS).astype(float), W25)
        ws22 = W22.sum(axis=0)
        ptr_ii = (W22.T @ P22[m]) / ws22[:, None]
        r22 = B.risk_prob(P22[m])
        ptr_bin = np.column_stack([(W22.T @ r22) / ws22, 1 - (W22.T @ r22) / ws22])
        Z22 = np.log(np.clip(P22[m], 1e-12, 1.0))
        Tg = np.zeros(G1)
        bg = np.zeros((G1, K))
        okg = 0
        for g in range(G1):
            Tg[g], bg[g], ok = bcts_fit(Z22, y22[m].astype(int), W22[:, g])
            okg += ok
        Pc22 = softmax(Z22[None] / Tg[:, None, None] + bg[:, None, :])
        ptr_bcts = np.einsum("ng,gnk->gk", W22, Pc22) / ws22[:, None]
        del Pc22
        yh22 = P22[m].argmax(axis=1)
        Y22 = oh[y22[m].astype(int)]
        Yh22 = oh[yh22]
        Cg = np.einsum("ng,ni,nj->gij", W22, Yh22, Y22) / ws22[:, None, None]
        psrc = Cg.sum(axis=1)
        yb22 = (y22[m] <= B.RISK_MAX_CLASS).astype(int)
        yhb22 = (r22 >= 0.5).astype(int)
        Cb = np.einsum("ng,ni,nj->gij", W22, np.eye(2)[1 - yhb22], np.eye(2)[1 - yb22]) / ws22[:, None, None]
        psb = Cb.sum(axis=1)
        diag.append({"domain": dom, "pv": m + 1, "bcts_T_full": Tg[0], "bcts_b_full": json.dumps(np.round(bg[0], 4).tolist()),
                     "bcts_fits_ok": okg, "bbse5_cond_full": float(np.linalg.cond(Cg[0])),
                     "bbse2_cond_full": float(np.linalg.cond(Cb[0])),
                     "oof_risk_mean_full": float(ptr_bin[0, 0]),
                     "bcts_risk_prior_full": float(ptr_bcts[0, :RK].sum())})
        for f in range(NF):
            Pf = P25[m, f]
            q, conv, its, _, _ = B.em_prior(Pf, W25, ptr_ii)
            R["c5"][m, f], CV["c5"][m, f] = q[:, :RK].sum(axis=1), conv
            rf = B.risk_prob(Pf)
            qb, convb, _, _, _ = B.em_prior(np.column_stack([rf, 1 - rf]), W25, ptr_bin)
            R["cbin"][m, f], CV["cbin"][m, f] = qb[:, 0], convb
            Pc25 = softmax(np.log(np.clip(Pf, 1e-12, 1.0))[None] / Tg[:, None, None] + bg[:, None, :])
            qc, convc = em_batched(Pc25, W25, ptr_bcts)
            R["cbcts"][m, f], CV["cbcts"][m, f] = qc[:, :RK].sum(axis=1), convc
            del Pc25
            mu = (W25.T @ oh[Pf.argmax(axis=1)]) / W25.sum(axis=0)[:, None]
            mub = (W25.T @ np.eye(2)[1 - (rf >= 0.5).astype(int)]) / W25.sum(axis=0)[:, None]
            for g in range(G1):
                q5, q5c = bbse(Cg[g], mu[g], psrc[g])
                q2, q2c = bbse(Cb[g], mub[g], psb[g])
                R["bbse5"][m, f, g], R["bbse5_clip"][m, f, g] = q5[:RK].sum(), q5c[:RK].sum()
                R["bbse2"][m, f, g], R["bbse2_clip"][m, f, g] = q2[0], q2c[0]
        log("C %s PV%d done (%.0f s); BCTS T full %.3f" % (dom, m + 1, time.time() - t0, Tg[0]))
    chk = float(np.abs(R["c5"].mean(axis=1) - obs - e_c).max())
    log("C %s check: max |recomputed e_c - registered e_c| = %.2e" % (dom, chk))
    assert chk < 1e-8
    OB, obs_le, draws = obs_le_matrix(ctx, dom)
    ea_le = z[dom + "_pred_a"][None, :, 0] - obs_le
    rows = []
    conv_rows = []
    variants = [("e_c5_registered_all", R["c5"], None), ("e_c5_drop_nonconverged", R["c5"], CV["c5"]),
                ("e_cbin", R["cbin"], None), ("e_cbin_drop_nonconverged", R["cbin"], CV["cbin"]),
                ("e_cbcts", R["cbcts"], None), ("e_cbcts_drop_nonconverged", R["cbcts"], CV["cbcts"]),
                ("e_bbse5", R["bbse5"], None), ("e_bbse5_clip", R["bbse5_clip"], None),
                ("e_bbse2", R["bbse2"], None), ("e_bbse2_clip", R["bbse2_clip"], None)]
    for name, Rv, cv in variants:
        if cv is None:
            pred = Rv.mean(axis=1)
        else:
            with np.errstate(invalid="ignore"):
                pred = np.where(cv.any(axis=1), (Rv * cv).sum(axis=1) / cv.sum(axis=1), np.nan)
        err = pred - obs
        le = (pred[:, 0][None] - obs_le)
        okm = np.isfinite(pred[:, 0])
        rows.append(summ_mg(err, le[:, okm].mean(axis=1), name))
        red = np.abs(e_a) - np.abs(err)
        le_red = (np.abs(ea_le) - np.abs(le))[:, okm].mean(axis=1)
        rows.append(summ_mg(red, le_red, "red_" + name[2:]))
        if cv is not None:
            conv_rows.append({"domain": dom, "variant": name.replace("_drop_nonconverged", ""),
                              "runs": int(cv.size), "converged": int(cv.sum()),
                              "pv_fullsample_all_folds_nonconverged": int((~cv[:, :, 0].any(axis=1)).sum())})
    np.savez_compressed(os.path.join(OUT, "values_C_%s.npz" % dom), **{k: v for k, v in R.items()},
                        **{"conv_" + k: v for k, v in CV.items()}, obs=obs)
    return pd.DataFrame(rows), pd.DataFrame(diag), pd.DataFrame(conv_rows)


# ---------------- part D: QWK diagnostics ----------------
def cindex(y, s, W):
    """Ordinal C-index: weighted concordance of score s with ordinal y over pairs of different classes,
    = sum_{j<k} W_j W_k AUC_jk / sum W_j W_k (ties in s count one half)."""
    W = np.asarray(W, dtype=float)
    if W.ndim == 1:
        W = W[:, None]
    num = np.zeros(W.shape[1])
    den = np.zeros(W.shape[1])
    for j in range(K):
        for k in range(j + 1, K):
            mk = (y == j) | (y == k)
            if (y == j).sum() == 0 or (y == k).sum() == 0:
                continue
            auc = B.w_auc(s[mk], (y[mk] == k), W[mk])
            ww = W[y == j].sum(axis=0) * W[y == k].sum(axis=0)
            num += ww * auc
            den += ww
    return num / den


def part_D(ctx, dom, z):
    y22, P22, W22 = ctx["y22"][dom], ctx["P22"][dom], ctx["W22"]
    P25, W25 = ctx["P25"][dom].astype(float), ctx["W25"]
    y25 = B.labels_from_pv(ctx["pv25"][dom], dom, 0.0)
    G1 = W25.shape[1]
    n25 = ctx["n25"]
    fa = np.random.default_rng(SEED_RANDFOLD).integers(0, NF, n25)
    kk = np.arange(K, dtype=float)
    oh = np.eye(K)
    th = {k: np.zeros((M, G1)) for k in ["qwk22", "qwk25_mean_fold", "qwk25_ensemble", "qwk25_random_fold",
                                         "qwk25_prev_reweighted", "c22", "c25"]}
    for m in range(M):
        t0 = time.time()
        y2, y5 = y22[m].astype(int), y25[m].astype(int)
        th["qwk22"][m] = B.w_qwk(y2, P22[m].argmax(axis=1), W22)
        yh = P25[m].argmax(axis=2)                                  # (NF, n)
        th["qwk25_mean_fold"][m] = np.mean([B.w_qwk(y5, yh[f], W25) for f in range(NF)], axis=0)
        th["qwk25_ensemble"][m] = B.w_qwk(y5, P25[m].mean(axis=0).argmax(axis=1), W25)
        th["qwk25_random_fold"][m] = B.w_qwk(y5, yh[fa, np.arange(n25)], W25)
        pi22 = (W22.T @ oh[y2]) / W22.sum(axis=0)[:, None]
        pi25 = (W25.T @ oh[y5]) / W25.sum(axis=0)[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(pi25 > 0, pi22 / pi25, 0.0)
        Wr = W25 * ratio[:, y5].T
        th["qwk25_prev_reweighted"][m] = np.mean([B.w_qwk(y5, yh[f], Wr) for f in range(NF)], axis=0)
        th["c22"][m] = cindex(y2, P22[m] @ kk, W22)
        th["c25"][m] = np.mean([cindex(y5, P25[m, f] @ kk, W25) for f in range(NF)], axis=0)
        log("D %s PV%d done (%.0f s)" % (dom, m + 1, time.time() - t0))
    c1 = float(np.abs(th["qwk22"] - z[dom + "_qwk22"]).max())
    c2 = float(np.abs(th["qwk25_mean_fold"] - z[dom + "_qwk25"]).max())
    log("D %s check: max |QWK22 - registered| %.2e, |QWK25 - registered| %.2e" % (dom, c1, c2))
    assert c1 < 1e-10 and c2 < 1e-10
    # LE draws, full-sample weight
    draws = B.le_draws(dom)
    W0 = W25[:, 0]
    le = {k: np.zeros((len(draws), M)) for k in ["mean_fold", "ensemble", "random_fold", "prev_reweighted", "c25"]}
    pi22_0 = {m: np.bincount(y22[m].astype(int), weights=W22[:, 0], minlength=K) / W22[:, 0].sum() for m in range(M)}
    yhs = {m: P25[m].argmax(axis=2) for m in range(M)}
    yens = {m: P25[m].mean(axis=0).argmax(axis=1) for m in range(M)}
    sc = {m: [P25[m, f] @ kk for f in range(NF)] for m in range(M)}
    for j, s in enumerate(draws):
        yy = B.labels_from_pv(ctx["pv25"][dom], dom, s)
        for m in range(M):
            y5 = yy[m].astype(int)
            yh = yhs[m]
            le["mean_fold"][j, m] = np.mean([B.w_qwk(y5, yh[f], W0)[0] for f in range(NF)])
            le["ensemble"][j, m] = B.w_qwk(y5, yens[m], W0)[0]
            le["random_fold"][j, m] = B.w_qwk(y5, yh[fa, np.arange(n25)], W0)[0]
            pi25 = np.bincount(y5, weights=W0, minlength=K) / W0.sum()
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(pi25 > 0, pi22_0[m] / pi25, 0.0)
            wr = W0 * ratio[y5]
            le["prev_reweighted"][j, m] = np.mean([B.w_qwk(y5, yh[f], wr)[0] for f in range(NF)])
            le["c25"][j, m] = np.mean([cindex(y5, sc[m][f], W0)[0] for f in range(NF)])
        if j % 50 == 49:
            log("D %s LE draw %d" % (dom, j + 1))
    rows = [contrast_rows(dom, th["qwk22"], th["qwk25_mean_fold"], le["mean_fold"].mean(axis=1), name="dqwk_registered_mean_fold"),
            contrast_rows(dom, th["qwk22"], th["qwk25_ensemble"], le["ensemble"].mean(axis=1), name="dqwk_ensemble"),
            contrast_rows(dom, th["qwk22"], th["qwk25_random_fold"], le["random_fold"].mean(axis=1), name="dqwk_random_fold"),
            contrast_rows(dom, th["qwk22"], th["qwk25_prev_reweighted"], le["prev_reweighted"].mean(axis=1), name="dqwk_prev_reweighted"),
            contrast_rows(dom, th["c22"], th["c25"], le["c25"].mean(axis=1), name="d_cindex_ordinal")]
    np.savez_compressed(os.path.join(OUT, "values_D_%s.npz" % dom), **th)
    return pd.DataFrame(rows)


# ---------------- part E: attribution by predictor group; domain-classifier coefficients ----------------
def part_E(ctx, z):
    W22, W25 = ctx["W22"], ctx["W25"]
    st = B.fit_prep(ctx["F22"], np.ones(ctx["n22"], dtype=bool), B.NOMINAL, True)
    X22, nm = B.apply_prep(ctx["F22"], st)
    X25, nm25 = B.apply_prep(ctx["F25"], st)
    assert nm == nm25
    base = np.array([c.split("__")[0] for c in nm])
    used = set()
    idx = {}
    for g, cols in GROUPS.items():
        ii = np.where(np.isin(base, cols))[0]
        if len(ii):
            idx[g] = ii
            used |= set(ii.tolist())
    rest = [i for i in range(len(nm)) if i not in used]
    if rest:
        idx["other"] = np.array(rest)
    idx["all"] = np.arange(len(nm))
    log("E groups: %s" % {g: [nm[i] for i in ii] for g, ii in idx.items() if g != "all"})
    rows, drows = [], []
    p22 = {dom: [B.risk_prob(ctx["P22"][dom][m]) for m in range(M)] for dom in B.DOMAINS}
    for g, ii in idx.items():
        t0 = time.time()
        Rg, dg = B.domain_classifier(X22[:, ii], X25[:, ii], W22, W25)
        d0 = dg[0]
        drows.append({"group": g, "n_columns": len(ii), **d0,
                      "n_not_converged": sum(1 for d in dg[1:] if not d["converged"])})
        for dom in B.DOMAINS:
            A = np.array([B.colmean(p22[dom][m], W22 * Rg) - B.colmean(p22[dom][m], W22) for m in range(M)])
            rows.append({"domain": dom, "group": g, **summ_mg(A, None, "shift_implied_change_pred_share")})
        log("E group %s done (%.0f s), domain AUC %.4f" % (g, time.time() - t0, d0["auc_domain_full"]))
    for dom in B.DOMAINS:
        act = np.array([z[dom + "_pred_a"][m] - B.colmean(p22[dom][m], W22) for m in range(M)])
        rows.append({"domain": dom, "group": "observed_change", **summ_mg(act, None, "pred25_minus_oof_pred22")})
    # full-sample coefficients of the registered domain classifier (all predictors)
    Xc = np.vstack([np.column_stack([np.ones(len(X22)), X22]), np.column_stack([np.ones(len(X25)), X25])])
    y = np.concatenate([np.zeros(len(X22)), np.ones(len(X25))])
    w = np.concatenate([W22[:, 0] / W22[:, 0].sum(), W25[:, 0] / W25[:, 0].sum()])
    p = Xc.shape[1]
    pen = np.full(p, B.DC_RIDGE)
    pen[0] = 0.0
    beta = np.zeros(p)
    for it in range(100):
        mu = 1.0 / (1.0 + np.exp(-(Xc @ beta)))
        H = Xc.T @ (Xc * (w * mu * (1 - mu))[:, None]) + np.diag(pen)
        step = np.linalg.solve(H, Xc.T @ (w * (y - mu)) - pen * beta)
        beta += step
        if np.max(np.abs(step)) < 1e-9:
            break
    coef = pd.DataFrame({"column": ["intercept"] + nm, "beta": beta,
                         "mean22": np.r_[np.nan, X22.mean(axis=0)], "mean25": np.r_[np.nan, X25.mean(axis=0)]})
    coef["abs_beta"] = coef.beta.abs()
    coef = coef.sort_values("abs_beta", ascending=False)
    return pd.DataFrame(rows), pd.DataFrame(drows), coef


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["A", "B", "C", "D", "E"])
    ap.add_argument("--domain", default="READ", choices=B.DOMAINS)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "scipy": scipy.__version__, "script": "s8_rev1_p2_server.py", "version_tag": VERSION_TAG,
                "script_sha256": B.sha256_file(os.path.abspath(__file__)),
                "registered_module_sha256": B.sha256_file(B.__file__), "args": vars(args),
                "thetas_sha256": B.sha256_file(THETAS), "start_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
                "role": "post hoc, exploratory (D84)"}
    log("versions %s" % versions)
    ctx = B.load_ctx(CNT, TAG, REP, "real")
    ctx["shift"] = 0.0
    z = dict(np.load(THETAS))
    sfx = "%s_%s" % (args.part, args.domain if args.part != "E" else "both")
    if args.part == "A":
        T = part_A(ctx, args.domain, z)
    elif args.part == "B":
        T = part_B(ctx, args.domain, z)
    elif args.part == "C":
        T, dg, cv = part_C(ctx, args.domain, z)
        dg.to_csv(os.path.join(OUT, "diag_C_%s.csv" % args.domain), index=False)
        cv.to_csv(os.path.join(OUT, "convergence_C_%s.csv" % args.domain), index=False)
    elif args.part == "D":
        T = part_D(ctx, args.domain, z)
    else:
        T, dg, coef = part_E(ctx, z)
        dg.to_csv(os.path.join(OUT, "diag_E_groups.csv"), index=False)
        coef.to_csv(os.path.join(OUT, "domain_classifier_coefficients_full.csv"), index=False)
    if "domain" not in T.columns:
        T.insert(0, "domain", args.domain)
    T.insert(0, "role", "post_hoc_exploratory")
    T.to_csv(os.path.join(OUT, "s8_rev1_%s.csv" % sfx), index=False)
    cols = [c for c in ["domain", "group", "quantity", "est", "se", "df", "ci90_lo", "ci90_hi", "ci95_lo", "ci95_hi",
                        "var_le", "var_draws", "sd_single_draw", "rmse_single_draw", "M_used"] if c in T.columns]
    log("RESULT %s:\n%s" % (sfx, T[cols].round(5).to_string(index=False)))
    versions["end_utc"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    with open(os.path.join(OUT, "versions_%s.json" % sfx), "w") as fh:
        json.dump(versions, fh, indent=1, default=str)
    with open(os.path.join(OUT, "log_%s.txt" % sfx), "w") as fh:
        fh.write("\n".join(B.LINES) + "\n")
    log("done")


if __name__ == "__main__":
    main()
