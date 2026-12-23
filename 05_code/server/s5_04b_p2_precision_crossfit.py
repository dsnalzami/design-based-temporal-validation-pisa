# s5_04b_p2_precision_crossfit.py
# Project pisa_idn_xai, P2, stage S5: precision analysis from PISA 2022 data only (decision D33).
# Purpose: estimate the smallest attainable 90% CI half-width of the two primary P2 endpoints
#   RQ1: d_QWK = QWK(2025 population) - QWK(2022 test schools), 5-class ordinal scheme S5
#   RQ2: e = weighted mean predicted P(below Level 2) - weighted observed proportion below Level 2
# so that pre-registered equivalence margins are attainable. 2025 plausible values are NOT read;
# only 2025 sample sizes (students, schools) from the no-PV extract are used for scaling.
# A PROXY model is used (weighted multinomial logistic regression, harmonised features); the
# real P2 model is specified later. Precision depends mainly on sample design, not on the model.
# Variance: per PV model fit on 2022 training schools; test metrics with 80 Fay BRR replicate
# weights (model held fixed) and Rubin pooling over 10 PV. Link error (LE, 2022 vs 2025, NCES
# technical notes PISA 2025 Table 4: reading 1.094, mathematics 1.220; This needs verification
# against the OECD Technical Report chapter 15) enters as a cut-score shift.
# Variant b (S5, after user decisions): CROSS-FITTED design. Schools of 2022 are split into
# 5 folds (stratified by STRATUM); per PV, 5 fold models are trained; the 2022 metric uses the
# out-of-fold predictions of ALL 2022 students; the 2025 metric would use the same 5 fitted
# models on all 2025 students (projected here from the 2022 full-sample SE). This replaces the
# single 70/30 split, whose small 2022 test half dominated the variance of the difference.
# TOST power: P(90% CI inside +/- margin) = Phi((m - z*se - d)/se) - Phi((-m + z*se - d)/se).
# Run: /opt/conda/bin/python s5_04b_p2_precision_crossfit.py
import os
import time
import platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from scipy.stats import norm

W22 = "/home/jovyan/0_azm/PISA/work/pisa2022_extract"
W25 = "/home/jovyan/0_azm/PISA/work/pisa2025_extract_nopv"
OUT_DIR = "/home/jovyan/0_azm/PISA/code/out/p2_s5_precision_b"
FOLDS = 5
MARGINS_Q = [0.06, 0.08, 0.10, 0.12]
MARGINS_E = [0.02, 0.03]
COUNTRIES = ["IDN", "MYS", "THA", "PHL", "BRN"]
SEED = 20261212
G = 80
FAY_K = 0.5
M = 10
TEST_FRAC = 0.30
Z90 = 1.6449
LE = {"READ": 1.094, "MATH": 1.220}
CUTS = {"READ": [189.33, 262.04, 334.75, 407.47, 480.18, 552.89, 625.61, 698.32],
        "MATH": [233.17, 295.47, 357.77, 420.07, 482.38, 544.68, 606.99, 669.30]}
# scheme S5: {<=1c}, 1b, 1a, 2, {>=3}; raw codes 0..8 -> 0..4 ; below Level 2 = class <= 2
S5_MAP = np.array([0, 0, 1, 2, 3, 4, 4, 4, 4])
RISK_MAX = 2
STU_FEATS = ["ST250Q01JA", "ST250Q02JA", "ST250Q03JA", "ST250Q04JA", "ST250Q05JA",
             "ST251Q01JA", "ST251Q03JA", "ST251Q04JA", "ST251Q06JA", "ST251Q07JA",
             "ST254Q01JA", "ST254Q02JA", "ST254Q03JA", "ST254Q04JA", "ST254Q05JA", "ST255Q01JA",
             "ST004D01T", "AGE", "GRADE", "REPEAT", "SKIPPING", "TARDYSD", "ST022Q01TA",
             "BELONG", "BULLIED", "FEELSAFE", "ICTRES", "WORKPAY", "EXERPRAC"]
SCH_FEATS = ["SC001Q01TA", "SC013Q01TA", "EDULEAD", "NEGSCLIM", "EDUSHORT", "STAFFSHORT", "DIGPREP"]


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def wqwk(a, b, w, k=5):
    O = np.zeros((k, k))
    np.add.at(O, (a, b), w)
    O = O / O.sum()
    E = np.outer(O.sum(axis=1), O.sum(axis=0))
    idx = np.arange(k)
    Wt = (idx[:, None] - idx[None, :]) ** 2 / float((k - 1) ** 2)
    return 1.0 - (Wt * O).sum() / (Wt * E).sum()


def classes(score, cuts, shift=0.0):
    raw = np.searchsorted(np.array(cuts) + shift, score, side="right")
    return S5_MAP[raw]


def rubin(thetas, sampvars):
    thetas = np.asarray(thetas)
    U = np.mean(sampvars)
    B = np.var(thetas, ddof=1)
    T = U + (1 + 1.0 / len(thetas)) * B
    return thetas.mean(), np.sqrt(T), np.sqrt(U), np.sqrt((1 + 1.0 / len(thetas)) * B)


def fay(stat_full, stat_reps):
    return ((np.asarray(stat_reps) - stat_full) ** 2).sum() / (G * (1 - FAY_K) ** 2)


def prep(cnt):
    s = pd.read_parquet(os.path.join(W22, "pisa2022_stu_%s.parquet" % cnt))
    h = pd.read_parquet(os.path.join(W22, "pisa2022_sch_%s.parquet" % cnt))
    keep = [c for c in SCH_FEATS if c in h.columns]
    d = s.merge(h[["CNTSCHID"] + keep], on="CNTSCHID", how="left")
    feats = [c for c in STU_FEATS + keep if c in d.columns]
    return d, feats


def fold_schools(d, rng):
    sch = d[["CNTSCHID", "STRATUM"]].drop_duplicates("CNTSCHID")
    fold_of = {}
    k = 0
    for _, g in sch.groupby("STRATUM"):
        ids = g["CNTSCHID"].to_numpy().copy()
        rng.shuffle(ids)
        for s_ in ids:
            fold_of[s_] = k % FOLDS
            k += 1
    return d["CNTSCHID"].map(fold_of).to_numpy()


def tost_power(se, margin, d):
    a = (margin - Z90 * se - d) / se
    b = (-margin + Z90 * se - d) / se
    return max(0.0, norm.cdf(a) - norm.cdf(b))


def design_matrix(d, feats, tr):
    X = d[feats].astype(float).copy()
    X = X.loc[:, X[tr].notna().mean() >= 0.5]  # drop features mostly missing in this country
    med = X[tr].median()
    miss = X.isna().astype(float).add_suffix("_miss")
    miss = miss.loc[:, miss[tr].mean() > 0.01]
    X = X.fillna(med)
    mu = X[tr].mean()
    sd = X[tr].std().replace(0, 1)
    X = (X - mu) / sd
    return np.hstack([X.to_numpy(), miss.to_numpy()])


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    log("python %s numpy %s pandas %s sklearn %s seed %d" % (platform.python_version(), np.__version__, pd.__version__, sklearn.__version__, SEED))
    rows = []
    for cnt in COUNTRIES:
        rng = np.random.default_rng(SEED)
        d, feats = prep(cnt)
        fold = fold_schools(d, rng)
        Xf = {f: design_matrix(d, feats, fold != f) for f in range(FOLDS)}
        W = d[["W_FSTUWT"] + ["W_FSTURWT%d" % g for g in range(1, G + 1)]].to_numpy(float)
        s25 = pd.read_parquet(os.path.join(W25, "pisa2025_stu_%s_nopv.parquet" % cnt), columns=["CNTSCHID", "W_FSTUWT"])
        n25, nsch25 = len(s25), s25["CNTSCHID"].nunique()
        kish25 = s25["W_FSTUWT"].sum() ** 2 / (s25["W_FSTUWT"] ** 2).sum()
        kish22 = W[:, 0].sum() ** 2 / (W[:, 0] ** 2).sum()
        nsch22 = d["CNTSCHID"].nunique()
        for dom in ["READ", "MATH"]:
            q_full, q_var, e_full, e_var = [], [], [], []
            dq_le, dp_le = [], []
            for m in range(1, M + 1):
                pv = d["PV%d%s" % (m, dom)].to_numpy(float)
                y = classes(pv, CUTS[dom])
                yhat = np.zeros(len(d), dtype=int)
                prisk = np.zeros(len(d))
                for f in range(FOLDS):
                    tr, te = fold != f, fold == f
                    clf = LogisticRegression(max_iter=2000, C=1.0)
                    clf.fit(Xf[f][tr], y[tr], sample_weight=W[tr, 0])
                    P = clf.predict_proba(Xf[f][te])
                    yhat[te] = clf.classes_[P.argmax(axis=1)]
                    prisk[te] = P[:, clf.classes_ <= RISK_MAX].sum(axis=1)
                obs = (y <= RISK_MAX).astype(float)
                qs = [wqwk(y, yhat, W[:, g]) for g in range(G + 1)]
                es = [(np.sum(W[:, g] * prisk) - np.sum(W[:, g] * obs)) / W[:, g].sum() for g in range(G + 1)]
                q_full.append(qs[0]); q_var.append(fay(qs[0], qs[1:]))
                e_full.append(es[0]); e_var.append(fay(es[0], es[1:]))
                for sgn in (-1.0, 1.0):
                    ys = classes(pv, CUTS[dom], sgn * LE[dom])
                    dq_le.append(abs(wqwk(ys, yhat, W[:, 0]) - qs[0]))
                    dp_le.append(abs(np.sum(W[:, 0] * (ys <= RISK_MAX)) / W[:, 0].sum() - np.sum(W[:, 0] * obs) / W[:, 0].sum()))
            q, q_se, q_ses, q_sei = rubin(q_full, q_var)
            e, e_se, e_ses, e_sei = rubin(e_full, e_var)
            sd_q_le, sd_p_le = np.mean(dq_le), np.mean(dp_le)
            for scale_name, ratio in [("schools", nsch22 / float(nsch25)), ("kish", kish22 / float(kish25))]:
                se_q25 = q_se * np.sqrt(ratio)
                se_dq = np.sqrt(q_se ** 2 + se_q25 ** 2 + sd_q_le ** 2)
                se_e25 = np.sqrt((e_se * np.sqrt(ratio)) ** 2 + sd_p_le ** 2)
                r = {"country": cnt, "domain": dom, "scaling": scale_name, "n22": len(d), "nsch22": nsch22,
                     "n25": n25, "nsch25": nsch25, "n_features": Xf[0].shape[1],
                     "qwk22_oof": q, "se_qwk22": q_se, "se_qwk22_sampling": q_ses, "se_qwk22_imputation": q_sei,
                     "se_qwk25_projected": se_q25, "sd_qwk_link_error": sd_q_le, "se_dqwk": se_dq, "halfwidth90_dqwk": Z90 * se_dq,
                     "err22_oof_pp": 100 * e, "se_err22_pp": 100 * e_se, "sd_prop_link_error_pp": 100 * sd_p_le,
                     "se_err25_pp": 100 * se_e25, "halfwidth90_err25_pp": 100 * Z90 * se_e25}
                for mg in MARGINS_Q:
                    for dd in (0.0, 0.02, 0.04):
                        r["powerTOST_dqwk_m%.2f_d%.2f" % (mg, dd)] = tost_power(se_dq, mg, dd)
                for mg in MARGINS_E:
                    for dd in (0.0, 0.01, 0.02):
                        r["powerTOST_err_m%.2f_d%.2f" % (mg, dd)] = tost_power(se_e25, mg, dd)
                rows.append(r)
            rr = rows[-2]
            log("%s %s qwk22oof %.3f se %.4f | hw90 dQWK %.4f | power d0 m.08 %.2f m.10 %.2f | err22 %.2f pp se %.2f | hw90 err25 %.2f pp | power e m.03 d0 %.2f d.01 %.2f"
                % (cnt, dom, q, q_se, rr["halfwidth90_dqwk"], rr["powerTOST_dqwk_m0.08_d0.00"], rr["powerTOST_dqwk_m0.10_d0.00"],
                   100 * e, 100 * e_se, rr["halfwidth90_err25_pp"], rr["powerTOST_err_m0.03_d0.00"], rr["powerTOST_err_m0.03_d0.01"]))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT_DIR, "precision_p2_crossfit_from_2022.csv"), index=False)
    log("done")


if __name__ == "__main__":
    main()
