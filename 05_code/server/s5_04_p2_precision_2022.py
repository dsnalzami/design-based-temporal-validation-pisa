# s5_04_p2_precision_2022.py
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
# Run: /opt/conda/bin/python s5_04_p2_precision_2022.py
import os
import time
import platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression

W22 = "/home/jovyan/0_azm/PISA/work/pisa2022_extract"
W25 = "/home/jovyan/0_azm/PISA/work/pisa2025_extract_nopv"
OUT_DIR = "/home/jovyan/0_azm/PISA/code/out/p2_s5_precision"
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


def split_schools(d, rng):
    sch = d[["CNTSCHID", "STRATUM"]].drop_duplicates("CNTSCHID")
    test = []
    for _, g in sch.groupby("STRATUM"):
        ids = g["CNTSCHID"].to_numpy()
        rng.shuffle(ids)
        test.extend(ids[: max(1, int(round(TEST_FRAC * len(ids))))])
    return d["CNTSCHID"].isin(set(test)).to_numpy()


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
        te = split_schools(d, rng)
        tr = ~te
        X = design_matrix(d, feats, tr)
        Wrep = d[["W_FSTUWT"] + ["W_FSTURWT%d" % g for g in range(1, G + 1)]].to_numpy(float)
        s25 = pd.read_parquet(os.path.join(W25, "pisa2025_stu_%s_nopv.parquet" % cnt), columns=["CNTSCHID", "W_FSTUWT"])
        n25, nsch25 = len(s25), s25["CNTSCHID"].nunique()
        kish25 = s25["W_FSTUWT"].sum() ** 2 / (s25["W_FSTUWT"] ** 2).sum()
        wte = Wrep[te]
        kish_te = wte[:, 0].sum() ** 2 / (wte[:, 0] ** 2).sum()
        nsch_te = d.loc[te, "CNTSCHID"].nunique()
        for dom in ["READ", "MATH"]:
            q_full, q_var, e_full, e_var, p_full = [], [], [], [], []
            dq_le, dp_le = [], []
            for m in range(1, M + 1):
                pv = d["PV%d%s" % (m, dom)].to_numpy(float)
                y = classes(pv, CUTS[dom])
                clf = LogisticRegression(max_iter=2000, C=1.0)
                clf.fit(X[tr], y[tr], sample_weight=Wrep[tr, 0])
                P = clf.predict_proba(X[te])
                cls = clf.classes_
                yhat = cls[P.argmax(axis=1)]
                prisk = P[:, cls <= RISK_MAX].sum(axis=1)
                yt = y[te]
                obs = (yt <= RISK_MAX).astype(float)
                qs = [wqwk(yt, yhat, wte[:, g]) for g in range(G + 1)]
                es = [(np.sum(wte[:, g] * prisk) - np.sum(wte[:, g] * obs)) / wte[:, g].sum() for g in range(G + 1)]
                ps = [np.sum(wte[:, g] * obs) / wte[:, g].sum() for g in range(G + 1)]
                q_full.append(qs[0]); q_var.append(fay(qs[0], qs[1:]))
                e_full.append(es[0]); e_var.append(fay(es[0], es[1:]))
                p_full.append(ps[0])
                # link error as cut-score shift of +/- 1 LE on the evaluation labels
                for sgn in (-1.0, 1.0):
                    ys = classes(pv[te], CUTS[dom], sgn * LE[dom])
                    dq_le.append(abs(wqwk(ys, yhat, wte[:, 0]) - qs[0]))
                    dp_le.append(abs(np.sum(wte[:, 0] * (ys <= RISK_MAX)) / wte[:, 0].sum() - ps[0]))
            q, q_se, q_ses, q_sei = rubin(q_full, q_var)
            e, e_se, e_ses, e_sei = rubin(e_full, e_var)
            sd_q_le = np.mean(dq_le)
            sd_p_le = np.mean(dp_le)
            for scale_name, ratio in [("schools", nsch_te / float(nsch25)), ("kish", kish_te / float(kish25))]:
                se_q25 = q_se * np.sqrt(ratio)
                se_dq = np.sqrt(q_se ** 2 + se_q25 ** 2 + sd_q_le ** 2)
                se_e25 = e_se * np.sqrt(ratio)
                se_e25_le = np.sqrt(se_e25 ** 2 + sd_p_le ** 2)
                rows.append({"country": cnt, "domain": dom, "scaling": scale_name,
                             "n_train": int(tr.sum()), "n_test22": int(te.sum()), "nsch_test22": nsch_te,
                             "n25": n25, "nsch25": nsch25, "n_features": X.shape[1],
                             "qwk_test22": q, "se_qwk_test22": q_se, "se_qwk_sampling": q_ses, "se_qwk_imputation": q_sei,
                             "se_qwk25_projected": se_q25, "sd_qwk_link_error": sd_q_le, "se_dqwk": se_dq,
                             "halfwidth90_dqwk": Z90 * se_dq,
                             "prop_below_L2_test22_pct": 100 * np.mean(p_full),
                             "err_test22_pp": 100 * e, "se_err_test22_pp": 100 * e_se,
                             "se_err25_projected_pp": 100 * se_e25, "sd_prop_link_error_pp": 100 * sd_p_le,
                             "se_err25_with_le_pp": 100 * se_e25_le, "halfwidth90_err25_pp": 100 * Z90 * se_e25_le})
            log("%s %s qwk22test %.3f se %.4f | halfwidth90 dQWK %.4f | err22 %.2f pp se %.2f | halfwidth90 err25 %.2f pp"
                % (cnt, dom, q, q_se, rows[-1]["halfwidth90_dqwk"], 100 * e, 100 * e_se, rows[-1]["halfwidth90_err25_pp"]))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT_DIR, "precision_p2_from_2022.csv"), index=False)
    log("done")


if __name__ == "__main__":
    main()
