# recompute_pooled_p2.py  (P2 repository helper; version RECOMPUTE_P2_V1, 2026-12-23)
# Recomputes the registered pooled estimates and tests of RQ1 and RQ2 from the stored metric
# values (thetas_*.npz: one value per plausible value and per weight, full sample + 80 Fay BRR
# replicates) without refitting any model or reading PISA data, and compares them with the stored
# tables rq1_*.csv and rq2_*.csv written by p2_s6_03_rq1_rq2.py (VERSION_TAG P2_S6_03_V3).
#
# The pooling functions below (fay_var, barnard_rubin_df, pool, tost, tost_decision, holm,
# combine, tost_holm) are copied from p2_s6_03_rq1_rq2.py. Two variance components are not in the
# npz files and are read from the stored tables: the link-error variance (column var_le; it comes
# from 200 shifts of the 2025 cut scores, which need the 2025 plausible values) and, for
# condition d, nothing else (its between-draw variance is recomputed from the npz).
#
# Usage: python recompute_pooled_p2.py <dir with thetas_*.npz, rq1_*.csv, rq2_*.csv> <out.csv>
# Prints the largest absolute difference per quantity and exits with status 1 if any exceeds 1e-9.
import sys
import glob
import os
import numpy as np
import pandas as pd
from scipy import stats

G_REP = 80
FAY_K = 0.5
NU_COM = 80.0
ALPHA = 0.05
MARGIN_QWK = 0.08
MARGIN_ERR = 0.03
LAB_DRAWS = 50
DOMAINS = ["READ", "MATH"]
TOL = 1e-9


def fay_var(theta):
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
    th = np.asarray(theta_rmg, dtype=float)
    if th.ndim == 2:
        th = th[None]
    R, M, _ = th.shape
    full = th[..., 0]
    var, ndrop = fay_var(th)
    U = float(np.nanmean(var))
    B = float(np.mean(np.var(full, axis=1, ddof=1))) if M > 1 else 0.0
    Bm = (1.0 + 1.0 / M) * B
    T = U + Bm
    df = float(barnard_rubin_df(U, B, M))
    est = float(full.mean())
    se = float(np.sqrt(T))
    return {"est": est, "se": se, "U": U, "B": B, "df": df, "fmi": Bm / T if T > 0 else np.nan,
            "n_dropped_replicates": int(np.sum(ndrop))}


def tost(est, se, df, margin, alpha=0.05):
    p_low = 1.0 - stats.t.cdf((est + margin) / se, df)
    p_up = stats.t.cdf((est - margin) / se, df)
    return float(max(p_low, p_up))


def tost_decision(est, se, df, margin, alpha):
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


def combine(est, T, df_br, extra=()):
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
    T = T.copy()
    T["p_tost"] = [tost(r.est, r.se, r.df, margin, ALPHA) for r in T.itertuples()]
    hh = holm(T["p_tost"].to_numpy(), ALPHA)
    order = np.argsort(T["p_tost"].to_numpy())
    rank_alpha = {int(j): ALPHA / (len(T) - i) for i, j in enumerate(order)}
    dec, lo, hi = [], [], []
    for i, row in enumerate(T.itertuples()):
        dd, l, h = tost_decision(row.est, row.se, row.df, margin, rank_alpha[i])
        if hh[i][1]:
            dd = "equivalent"
        elif dd == "equivalent":
            dd = "inconclusive"
        dec.append(dd)
        lo.append(l)
        hi.append(h)
    T["ci_holm_lo"] = lo
    T["ci_holm_hi"] = hi
    T["decision"] = dec
    return T


def rq1(z, stored):
    rows = []
    for dom in DOMAINS:
        s = stored[stored.domain == dom].iloc[0]
        p22 = pool(z[dom + "_qwk22"][None], 0.90)
        p25 = pool(z[dom + "_qwk25"][None], 0.90)
        T22, T25 = p22["se"] ** 2, p25["se"] ** 2
        var = T22 + T25 + s.var_le
        df = var ** 2 / (T22 ** 2 / p22["df"] + T25 ** 2 / p25["df"])
        rows.append({"domain": dom, "qwk22": p22["est"], "qwk25": p25["est"], "T22": T22, "T25": T25,
                     "est": p25["est"] - p22["est"], "se": float(np.sqrt(var)), "df": df})
    return tost_holm(pd.DataFrame(rows), MARGIN_QWK)


def rq2(z, stored):
    rows = []
    for dom in DOMAINS:
        S = stored[stored.domain == dom].set_index("quantity")
        for k in ["obs", "pred_a", "e_a", "e_b", "e_c", "e_or"]:
            p = pool(z["%s_%s" % (dom, k)][None], 0.90)
            v_le = float(S.loc[k, "var_le"])
            extra = [(v_le, np.inf)] if v_le > 0 else []
            rows.append({"domain": dom, "quantity": k, **combine(p["est"], p["se"] ** 2, p["df"], extra)})
        arr = z[dom + "_e_d"]
        p = pool(arr.mean(axis=0)[None], 0.90)
        v_draw = float(np.var(arr[:, :, 0].mean(axis=1), ddof=1))
        v_le = float(S.loc["e_d", "var_le"])
        rows.append({"domain": dom, "quantity": "e_d",
                     **combine(p["est"], p["se"] ** 2, p["df"], [(v_draw, LAB_DRAWS - 1), (v_le, np.inf)])})
    R = pd.DataFrame(rows)
    H2 = tost_holm(R[R.quantity == "e_a"].reset_index(drop=True), MARGIN_ERR)
    return R, H2


def main(indir, outcsv):
    report = []
    files = sorted(glob.glob(os.path.join(indir, "thetas_*.npz")))
    if not files:
        sys.exit("no thetas_*.npz in %s" % indir)
    for f in files:
        run = os.path.basename(f)[len("thetas_"):-len(".npz")]
        z = np.load(f)
        s1 = pd.read_csv(os.path.join(indir, "rq1_%s.csv" % run))
        s2 = pd.read_csv(os.path.join(indir, "rq2_%s.csv" % run))
        r1 = rq1(z, s1)
        for dom in DOMAINS:
            a = r1[r1.domain == dom].iloc[0]
            b = s1[s1.domain == dom].iloc[0]
            for c in ["qwk22", "qwk25", "est", "se", "df", "p_tost", "ci_holm_lo", "ci_holm_hi"]:
                report.append({"run": run, "part": "RQ1", "domain": dom, "quantity": "dQWK",
                               "column": c, "recomputed": a[c], "stored": b[c], "absdiff": abs(a[c] - b[c])})
            report.append({"run": run, "part": "RQ1", "domain": dom, "quantity": "dQWK", "column": "decision",
                           "recomputed": a["decision"], "stored": b["decision"],
                           "absdiff": 0.0 if a["decision"] == b["decision"] else np.inf})
        r2, h2 = rq2(z, s2)
        for row in r2.itertuples():
            b = s2[(s2.domain == row.domain) & (s2.quantity == row.quantity)].iloc[0]
            for c in ["est", "se", "df", "ci90_lo", "ci90_hi", "ci95_lo", "ci95_hi"]:
                v = getattr(row, c)
                report.append({"run": run, "part": "RQ2", "domain": row.domain, "quantity": row.quantity,
                               "column": c, "recomputed": v, "stored": b[c], "absdiff": abs(v - b[c])})
        s3 = pd.read_csv(os.path.join(indir, "rq2_h2_tost_%s.csv" % run))
        for row in h2.itertuples():
            b = s3[s3.domain == row.domain].iloc[0]
            for c in ["p_tost", "ci_holm_lo", "ci_holm_hi"]:
                v = getattr(row, c)
                report.append({"run": run, "part": "H2", "domain": row.domain, "quantity": "e_a",
                               "column": c, "recomputed": v, "stored": b[c], "absdiff": abs(v - b[c])})
            report.append({"run": run, "part": "H2", "domain": row.domain, "quantity": "e_a",
                           "column": "decision", "recomputed": row.decision, "stored": b["decision"],
                           "absdiff": 0.0 if row.decision == b["decision"] else np.inf})
    R = pd.DataFrame(report)
    os.makedirs(os.path.dirname(os.path.abspath(outcsv)), exist_ok=True)
    R.to_csv(outcsv, index=False)
    num = R[R.absdiff.notna()]
    worst = num.groupby(["part", "quantity", "column"])["absdiff"].max()
    print(worst.to_string())
    bad = num[num.absdiff > TOL]
    print("runs: %d, comparisons: %d, above %g: %d" % (len(files), len(num), TOL, len(bad)))
    if len(bad):
        print(bad.head(20).to_string(index=False))
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
