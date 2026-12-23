# p2_s6_01_features_folds.py
# VERSION_TAG: P2_S6_01_V1 (2026-12-13)
# Project pisa_idn_xai, P2 (p2_crosscycle), stage S6, part 1.
# Binding plan: p2_crosscycle/04_research_notes/research_notes.md sections 3 to 6, decisions
# D30, D32, D33, D37, D45, D47, D48; O13 final coding o13_codebook_semantic_coding_final.csv.
# BLIND TO 2025 LABELS (D33): 2025 student data are read with an explicit column list that
# contains no plausible value; an assertion stops the script if any requested 2025 column is a PV.
# What this script does (no model is fitted):
#   1. Locks the P2 feature set on 2022 (research_notes section 4, "Fitur utama P2"):
#      common student features, FAMSUP for IDN only, gender (ST004D01T, sensitivity D37),
#      school features (removed in S-noSch, D37), and the harmonised SES composite (D32, D48).
#      Country rule: a feature is dropped for a country when its unweighted missing share
#      exceeds 20% in that country's 2022 or 2025 data (bound registered in P1, OSF zkcja).
#   2. Harmonised SES composite (12 items, D48): items recoded (ST250 yes = 1, no = 0;
#      ST254 code 5 "I don't know" = missing), standardised with 2022 weighted mean and SD,
#      first principal component of the 2022 weighted pairwise Pearson correlation matrix;
#      score = loading-weighted mean of the available standardised items when at least 8 of
#      12 items are present, else missing; rescaled to 2022 weighted mean 0 and SD 1;
#      weighted quartile cut points of 2022. All parameters are frozen on 2022 and applied
#      unchanged to 2025. Sensitivity columns kept outside the feature set: HISCED mapped to
#      the 2025 scheme (2022 {1, 2} -> 1, k -> k - 1 for k >= 3) and published ESCS.
#   3. 2022 labels: 10 PVs per domain -> 9 levels -> 5 S5 classes (0..4); risk = class <= 2.
#      The registered n_eff rule (Kish >= 250 per class in every PV) is re-derived per country
#      and reported; the S5 scheme is used for every country (D45).
#   4. Cross-fitting folds (D47): repeats r = 1..5 (r = 1 primary split, r = 2..5 split
#      sensitivity), 5 folds by school stratified by STRATUM, seed r, P1 dealing function and
#      P1 re-draw rule (no empty class in any training fold); inner 3-fold school-grouped
#      tuning folds with seed 1000 * r + f. SHA-256 hashes of every data product.
#   5. Preprocessing functions (fit_prep, apply_prep) copied verbatim from P1 s6_01 and
#      checked against leakage on 2022 and applied to 2025 with the 2022 training state.
# Run: /opt/conda/bin/python p2_s6_01_features_folds.py [--countries IDN,MYS,THA,PHL,BRN]
import os

import sys
import json
import time
import hashlib
import argparse
import platform
import numpy as np
import pandas as pd

IN22 = "/home/jovyan/0_azm/PISA/work/pisa2022_extract"
IN25 = "/home/jovyan/0_azm/PISA/work/pisa2025_extract_nopv"
OUT_DIR = "/home/jovyan/0_azm/PISA/code/out/p2_s6_01"
VERSION_TAG = "P2_S6_01_V1"
COUNTRIES = ["IDN", "MYS", "THA", "PHL", "BRN"]
G = 80
M = 10
R_REPEATS = [1, 2, 3, 4, 5]
N_FOLDS = 5
N_INNER = 3
NEFF_MIN = 250.0
MISS_MAX_PCT = 20.0
SES_MIN_ITEMS = 8
CUTS = {"READ": [189.33, 262.04, 334.75, 407.47, 480.18, 552.89, 625.61, 698.32],
        "MATH": [233.17, 295.47, 357.77, 420.07, 482.38, 544.68, 606.99, 669.30]}
LEVEL_NAMES = ["below1c", "L1c", "L1b", "L1a", "L2", "L3", "L4", "L5", "L6"]
S5_GROUPS = [[0, 1], [2], [3], [4], [5, 6, 7, 8]]
S5_MAP = np.array([0, 0, 1, 2, 3, 4, 4, 4, 4])
RISK_MAX_CLASS = 2

# ---- locked feature set (research_notes section 4; O13 final, D48) ----
STU_COMMON = ["ICTRES", "BELONG", "BULLIED", "FEELSAFE",
              "GRADE", "REPEAT", "SKIPPING", "TARDYSD", "WORKPAY", "EXERPRAC",
              "ST022Q01TA", "ST226Q01JA", "ST125Q01NA",
              "ST326Q01JA", "ST326Q02JA", "ST326Q03JA", "ST326Q04JA", "ST326Q05JA", "ST326Q06JA",
              "ST296Q03JA", "ST296Q04JA"]
STU_IDN_ONLY = ["FAMSUP"]
GENDER = ["ST004D01T"]
SES_NAME = "SES_H"
SCH_FEATS = ["SC001Q01TA", "SC013Q01TA", "EDULEAD", "ENCOURPG", "NEGSCLIM", "STDTEST", "TDTEST",
             "ALLACTIV", "DIGPREP", "STAFFSHORT", "EDUSHORT", "SC003Q01TA"]
SES_ITEMS = ["ST250Q01JA", "ST250Q02JA", "ST250Q04JA", "ST251Q01JA", "ST251Q06JA", "ST251Q07JA",
             "ST254Q01JA", "ST254Q02JA", "ST254Q03JA", "ST254Q04JA", "ST254Q05JA", "ST255Q01JA"]
SENS_COLS = ["HISCED", "ESCS"]
DESIGN_COLS = ["CNTSTUID", "CNTSCHID", "STRATUM", "W_FSTUWT"] + ["W_FSTURWT%d" % g for g in range(1, G + 1)]

# ---- preprocessing (verbatim from P1 s6_01_p1_data_folds.py) ----
NOMINAL = {"ISCEDP": ["244", "344", "354"],
           "HOMELANG": ["indonesian", "local", "other"],
           "SC013Q01TA": ["1", "2"],
           "ST004D01T": ["2", "1"]}
MISS_IND_THRESHOLD = 0.01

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


def kish_neff(w):
    w = np.asarray(w, dtype=float)
    return float(w.sum() ** 2 / (w ** 2).sum()) if len(w) else 0.0


def wquantile(x, w, qs):
    o = np.argsort(x)
    x = x[o]
    w = w[o]
    cw = np.cumsum(w) / w.sum()
    return [float(x[np.searchsorted(cw, q)]) for q in qs]


def to_levels(score, cuts):
    return np.searchsorted(np.array(cuts), score, side="right")


def class_neff_min(L, w, grp):
    return min(kish_neff(w[np.isin(L[:, m], grp)]) for m in range(L.shape[1]))


def derive_scheme(L, w, thr):
    """Registered rule (P1, D45): merge adjacent levels from the extremes inward until every
    class has Kish effective n >= thr in every PV. L: (n, M) 9-level codes."""
    groups = [[k] for k in range(len(LEVEL_NAMES))]
    while len(groups) > 1 and class_neff_min(L, w, groups[0]) < thr:
        groups = [groups[0] + groups[1]] + groups[2:]
    while len(groups) > 1 and class_neff_min(L, w, groups[-1]) < thr:
        groups = groups[:-2] + [groups[-2] + groups[-1]]
    inner_ok = all(class_neff_min(L, w, g) >= thr for g in groups)
    return groups, inner_ok


def school_folds(sch_df, n_folds, seed):
    """Verbatim from P1 s6_01. sch_df: one row per school with CNTSCHID and STRATUM."""
    rng = np.random.default_rng(seed)
    fold_of = {}
    counter = 0
    for st in sorted(sch_df["STRATUM"].unique()):
        ids = np.sort(sch_df.loc[sch_df["STRATUM"] == st, "CNTSCHID"].to_numpy())
        rng.shuffle(ids)
        for s in ids:
            fold_of[s] = counter % n_folds
            counter += 1
    return fold_of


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


# ---------------- SES composite ----------------
def ses_recode(df):
    """Item recoding shared by both cycles. Returns float DataFrame of the 12 items."""
    out = pd.DataFrame(index=df.index)
    for c in SES_ITEMS:
        v = df[c].astype(float)
        if c.startswith("ST250"):
            v = v.map({1.0: 1.0, 2.0: 0.0})          # yes = 1, no = 0
        elif c.startswith("ST254"):
            v = v.where(v.isin([1.0, 2.0, 3.0, 4.0]))  # 5 = I don't know -> missing
        out[c] = v
    return out


def w_mean_sd(x, w):
    ok = ~np.isnan(x)
    m = float(np.sum(w[ok] * x[ok]) / np.sum(w[ok]))
    s = float(np.sqrt(np.sum(w[ok] * (x[ok] - m) ** 2) / np.sum(w[ok])))
    return m, s


def w_pairwise_corr(Z, w):
    p = Z.shape[1]
    C = np.eye(p)
    for i in range(p):
        for j in range(i + 1, p):
            ok = ~np.isnan(Z[:, i]) & ~np.isnan(Z[:, j])
            wi = w[ok]
            a, b = Z[ok, i], Z[ok, j]
            ma, mb = np.sum(wi * a) / wi.sum(), np.sum(wi * b) / wi.sum()
            cov = np.sum(wi * (a - ma) * (b - mb))
            va, vb = np.sum(wi * (a - ma) ** 2), np.sum(wi * (b - mb) ** 2)
            C[i, j] = C[j, i] = cov / np.sqrt(va * vb)
    return C


def ses_fit(items22, w22):
    """Fit the frozen SES state on 2022 data of one country."""
    X = items22.to_numpy(float)
    mu, sd = [], []
    for j in range(X.shape[1]):
        m, s = w_mean_sd(X[:, j], w22)
        mu.append(m)
        sd.append(s)
    mu, sd = np.array(mu), np.array(sd)
    Z = (X - mu) / sd
    C = w_pairwise_corr(Z, w22)
    ev, evec = np.linalg.eigh(C)
    order = np.argsort(ev)[::-1]
    ev, evec = ev[order], evec[:, order]
    a = evec[:, 0]
    if a.sum() < 0:
        a = -a
    state = {"items": SES_ITEMS, "item_mean22": mu.tolist(), "item_sd22": sd.tolist(),
             "eigvec1": a.tolist(), "loading1": (a * np.sqrt(ev[0])).tolist(),
             "eigenvalues": ev.tolist(), "share_var_pc1": float(ev[0] / ev.sum()),
             "min_items": SES_MIN_ITEMS, "corr22": C.tolist()}
    raw = ses_raw(items22, state)
    m, s = w_mean_sd(raw, w22)
    state["score_mean22"], state["score_sd22"] = m, s
    sc = (raw - m) / s
    ok = ~np.isnan(sc)
    state["quartile_cuts22"] = wquantile(sc[ok], w22[ok], [0.25, 0.5, 0.75])
    return state


def ses_raw(items, state):
    X = items.to_numpy(float)
    Z = (X - np.array(state["item_mean22"])) / np.array(state["item_sd22"])
    a = np.array(state["eigvec1"])
    avail = ~np.isnan(Z)
    num = np.where(avail, Z * a, 0.0).sum(axis=1)
    den = np.where(avail, a, 0.0).sum(axis=1)
    raw = num / np.where(den != 0, den, 1.0)
    raw[avail.sum(axis=1) < state["min_items"]] = np.nan
    return raw


def ses_apply(items, state):
    sc = (ses_raw(items, state) - state["score_mean22"]) / state["score_sd22"]
    q = np.full(len(sc), np.nan)
    ok = ~np.isnan(sc)
    q[ok] = np.searchsorted(np.array(state["quartile_cuts22"]), sc[ok], side="right") + 1
    return sc, q


def hisced_map22(v):
    v = v.astype(float)
    return v.map(lambda x: np.nan if pd.isna(x) else (1.0 if x <= 2 else x - 1.0))


# ---------------- per country ----------------
def load_country(cnt):
    s22 = pd.read_parquet(os.path.join(IN22, "pisa2022_stu_%s.parquet" % cnt))
    h22 = pd.read_parquet(os.path.join(IN22, "pisa2022_sch_%s.parquet" % cnt))
    want_stu = DESIGN_COLS + STU_COMMON + STU_IDN_ONLY + GENDER + SES_ITEMS + SENS_COLS
    pv_like = [c for c in want_stu if c.startswith("PV") and c[2:3].isdigit()]
    assert not pv_like, "2025 PV requested: %s" % pv_like
    p25 = os.path.join(IN25, "pisa2025_stu_%s_nopv.parquet" % cnt)
    s25 = pd.read_parquet(p25, columns=want_stu)
    assert not [c for c in s25.columns if c.startswith("PV") and c[2:3].isdigit()]
    h25 = pd.read_parquet(os.path.join(IN25, "pisa2025_sch_%s_nopv.parquet" % cnt), columns=["CNTSCHID"] + SCH_FEATS)
    s22 = s22.sort_values("CNTSTUID").reset_index(drop=True)
    s25 = s25.sort_values("CNTSTUID").reset_index(drop=True)
    d22 = s22.merge(h22[["CNTSCHID"] + SCH_FEATS], on="CNTSCHID", how="left", validate="many_to_one")
    d25 = s25.merge(h25, on="CNTSCHID", how="left", validate="many_to_one")
    assert (d22["CNTSTUID"].to_numpy() == s22["CNTSTUID"].to_numpy()).all()
    assert (d25["CNTSTUID"].to_numpy() == s25["CNTSTUID"].to_numpy()).all()
    return d22, d25


def build_raw(d, cols):
    F = pd.DataFrame(index=d.index)
    for c in cols:
        if c == SES_NAME:
            continue
        F[c] = d[c].astype(float)
    for c in NOMINAL:
        if c in F.columns:
            F[c] = F[c].map(lambda x: np.nan if pd.isna(x) else str(int(x)))
    return F


def process_country(cnt, hashes, summary):
    od = os.path.join(OUT_DIR, cnt)
    os.makedirs(od, exist_ok=True)
    d22, d25 = load_country(cnt)
    n22, n25 = len(d22), len(d25)
    w22 = d22["W_FSTUWT"].to_numpy(float)
    w25 = d25["W_FSTUWT"].to_numpy(float)
    log("%s: 2022 students %d schools %d | 2025 students %d schools %d" %
        (cnt, n22, d22.CNTSCHID.nunique(), n25, d25.CNTSCHID.nunique()))

    # ---- SES composite ----
    it22, it25 = ses_recode(d22), ses_recode(d25)
    st = ses_fit(it22, w22)
    ses22, q22 = ses_apply(it22, st)
    ses25, q25 = ses_apply(it25, st)
    e22 = d22["ESCS"].to_numpy(float)
    e25 = d25["ESCS"].to_numpy(float)

    def wcorr(x, y, w):
        ok = ~np.isnan(x) & ~np.isnan(y)
        return float(w_pairwise_corr(np.column_stack([x[ok], y[ok]]), w[ok])[0, 1])
    m25, s25 = w_mean_sd(ses25, w25)
    ses_rep = {"country": cnt, "share_var_pc1": st["share_var_pc1"],
               "loading_min": min(st["loading1"]), "loading_max": max(st["loading1"]),
               "all_eigvec_positive": bool(min(st["eigvec1"]) > 0),
               "miss_pct22": 100 * np.isnan(ses22).mean(), "miss_pct25": 100 * np.isnan(ses25).mean(),
               "corr_escs22_w": wcorr(ses22, e22, w22), "corr_escs25_w": wcorr(ses25, e25, w25),
               "mean25_on22scale_w": m25, "sd25_on22scale_w": s25,
               "q_cut1": st["quartile_cuts22"][0], "q_cut2": st["quartile_cuts22"][1],
               "q_cut3": st["quartile_cuts22"][2],
               "q_share25_w": json.dumps([round(float(w25[q25 == k].sum() / w25[~np.isnan(q25)].sum()), 4) for k in (1, 2, 3, 4)])}
    for j, c in enumerate(SES_ITEMS):
        ses_rep["loading_" + c] = st["loading1"][j]
    log("%s SES: PC1 share %.3f loadings [%.2f, %.2f] eigvec all positive %s; missing 2022 %.2f%% 2025 %.2f%%; "
        "corr ESCS 2022 %.3f 2025 %.3f; 2025 mean %.3f sd %.3f on 2022 scale"
        % (cnt, ses_rep["share_var_pc1"], ses_rep["loading_min"], ses_rep["loading_max"], ses_rep["all_eigvec_positive"],
           ses_rep["miss_pct22"], ses_rep["miss_pct25"], ses_rep["corr_escs22_w"], ses_rep["corr_escs25_w"], m25, s25))
    assert ses_rep["all_eigvec_positive"], "SES PC1 has a non-positive item weight"
    with open(os.path.join(od, "ses_state_%s.json" % cnt), "w") as fh:
        json.dump(st, fh, indent=1)

    # ---- feature set with country missing rule ----
    cand = STU_COMMON + (STU_IDN_ONLY if cnt == "IDN" else []) + GENDER + [SES_NAME] + SCH_FEATS
    raw22 = build_raw(d22, cand)
    raw25 = build_raw(d25, cand)
    raw22[SES_NAME] = ses22
    raw25[SES_NAME] = ses25
    rows = []
    keep = []
    for c in cand:
        m22 = 100 * raw22[c].isna().mean()
        m25_ = 100 * raw25[c].isna().mean()
        ok = (m22 <= MISS_MAX_PCT) and (m25_ <= MISS_MAX_PCT)
        if ok:
            keep.append(c)
        grp = "school" if c in SCH_FEATS else ("gender" if c in GENDER else ("ses" if c == SES_NAME else "student"))
        rows.append({"country": cnt, "feature": c, "group": grp,
                     "type": "nominal" if c in NOMINAL else "numeric_or_ordered_integer",
                     "missing_pct22_unw": m22, "missing_pct25_unw": m25_,
                     "missing_pct22_w": 100 * w22[raw22[c].isna().to_numpy()].sum() / w22.sum(),
                     "missing_pct25_w": 100 * w25[raw25[c].isna().to_numpy()].sum() / w25.sum(),
                     "kept": ok})
    tf = pd.DataFrame(rows)
    tf.to_csv(os.path.join(od, "feature_list_%s.csv" % cnt), index=False)
    dropped = [c for c in cand if c not in keep]
    log("%s features kept %d of %d; dropped by 20%% rule: %s" % (cnt, len(keep), len(cand), dropped))
    if cnt == "IDN":
        assert not dropped, "IDN primary feature set incomplete"
    F22 = raw22[keep].copy()
    F25 = raw25[keep].copy()
    for c in NOMINAL:
        if c in F22.columns:
            bad = sorted((set(F22[c].dropna()) | set(F25[c].dropna())) - set(NOMINAL[c]))
            assert not bad, (c, bad)

    # ---- labels 2022 ----
    lab = pd.DataFrame({"CNTSTUID": d22["CNTSTUID"].to_numpy()})
    lv9 = {}
    for dom in ["READ", "MATH"]:
        P = d22[["PV%d%s" % (m, dom) for m in range(1, M + 1)]].to_numpy(float)
        assert not np.isnan(P).any()
        L = np.column_stack([to_levels(P[:, m], CUTS[dom]) for m in range(M)])
        lv9[dom] = L
        for m in range(M):
            lab["Y_%s_PV%d" % (dom, m + 1)] = S5_MAP[L[:, m]].astype(np.int8)
    crow = []
    for dom in ["READ", "MATH"]:
        groups, inner_ok = derive_scheme(lv9[dom], w22, NEFF_MIN)
        same = groups == S5_GROUPS
        for j, grp in enumerate(S5_GROUPS):
            mk = [np.isin(lv9[dom][:, m], grp) for m in range(M)]
            ne = [kish_neff(w22[x]) for x in mk]
            crow.append({"country": cnt, "domain": dom, "class": j, "kish_neff_min": min(ne),
                         "n_unw_min": int(min(x.sum() for x in mk)),
                         "pct_w_mean": float(np.mean([100 * w22[x].sum() / w22.sum() for x in mk])),
                         "derived_scheme": json.dumps(groups), "derived_equals_S5": same,
                         "derived_inner_ok": inner_ok})
        risk = np.mean([100 * w22[lab["Y_%s_PV%d" % (dom, m)].to_numpy() <= RISK_MAX_CLASS].sum() / w22.sum() for m in range(1, M + 1)])
        log("%s %s: derived scheme %s (equals S5: %s); weighted risk share 2022 %.2f%%" % (cnt, dom, groups, same, risk))
        summary.append({"country": cnt, "domain": dom, "risk_pct_w_2022": risk, "derived_equals_S5": same})
        if cnt == "IDN":
            assert same and inner_ok
    pd.DataFrame(crow).to_csv(os.path.join(od, "class_neff_check_%s.csv" % cnt), index=False)

    # ---- folds ----
    sch_tab = d22[["CNTSCHID", "STRATUM"]].drop_duplicates("CNTSCHID").sort_values("CNTSCHID").reset_index(drop=True)
    assert sch_tab["CNTSCHID"].is_unique
    outer = sch_tab.copy()
    inner_rows, fold_rows, redraws = [], [], []
    Ys = {dom: lab[["Y_%s_PV%d" % (dom, m) for m in range(1, M + 1)]].to_numpy() for dom in ["READ", "MATH"]}
    for r in R_REPEATS:
        seed = r
        while True:
            fo = school_folds(sch_tab, N_FOLDS, seed)
            fstu = d22["CNTSCHID"].map(fo).to_numpy()
            empty = False
            for f in range(N_FOLDS):
                tr = fstu != f
                for dom in Ys:
                    for m in range(M):
                        cn = np.bincount(Ys[dom][tr, m], minlength=5)
                        if cn.min() == 0:
                            empty = True
                        fold_rows.append({"repeat": r, "seed": seed, "fold": f, "domain": dom, "pv": m + 1,
                                          "n_train": int(tr.sum()), "n_test": int((~tr).sum()),
                                          "min_class_n_train": int(cn.min()),
                                          "min_class_n_test": int(np.bincount(Ys[dom][~tr, m], minlength=5).min())})
            if not empty:
                break
            redraws.append({"repeat": r, "seed_failed": seed})
            seed += 1
        outer["fold_r%d" % r] = outer["CNTSCHID"].map(fo).astype(int)
        outer["seed_r%d" % r] = seed
        for f in range(N_FOLDS):
            tr_sch = outer.loc[outer["fold_r%d" % r] != f, ["CNTSCHID", "STRATUM"]]
            fi = school_folds(tr_sch, N_INNER, 1000 * r + f)
            for s, k in fi.items():
                inner_rows.append({"repeat": r, "outer_fold": f, "CNTSCHID": s, "inner_fold": k, "seed": 1000 * r + f})
    log("%s fold redraws: %s" % (cnt, redraws if redraws else "none"))
    inner = pd.DataFrame(inner_rows).sort_values(["repeat", "outer_fold", "CNTSCHID"]).reset_index(drop=True)
    tfc = pd.DataFrame(fold_rows)
    tfc.to_csv(os.path.join(od, "fold_class_check_%s.csv" % cnt), index=False)
    log("%s min class n in any training fold %d, any test fold %d; schools per fold r1 %s" %
        (cnt, tfc.min_class_n_train.min(), tfc.min_class_n_test.min(),
         outer["fold_r1"].value_counts().sort_index().tolist()))

    # ---- preprocessing checks (2022 leakage; 2025 applied with 2022 state) ----
    f1 = d22["CNTSCHID"].map(dict(zip(outer.CNTSCHID, outer["fold_r1"]))).to_numpy()
    chk = []
    for f in range(N_FOLDS):
        tr = f1 != f
        stt = fit_prep(F22, tr, NOMINAL, False)
        Xa, names = apply_prep(F22, stt)
        Xb, names_b = apply_prep(F25, stt)
        F2 = F22.copy()
        numc = [c for c in F22.columns if c not in NOMINAL]
        F2.loc[~tr, numc] = F2.loc[~tr, numc] * 0.0 + 999.0
        same_state = json.dumps(stt, sort_keys=True) == json.dumps(fit_prep(F2, tr, NOMINAL, False), sort_keys=True)
        assert same_state and names == names_b and not np.isnan(Xa).any() and not np.isnan(Xb).any()
        chk.append({"country": cnt, "repeat": 1, "fold": f, "n_columns": Xa.shape[1], "n_numeric": len(stt["num"]),
                    "n_miss_indicators": len(stt["miss_ind"]), "miss_indicators": ";".join(stt["miss_ind"]),
                    "state_independent_of_test": same_state})
        if f == 0:
            with open(os.path.join(od, "prep_columns_r1_f0_%s.txt" % cnt), "w") as fh:
                fh.write("\n".join(names) + "\n")
    pd.DataFrame(chk).to_csv(os.path.join(od, "prep_check_%s.csv" % cnt), index=False)
    log("%s design matrix columns r1: %s" % (cnt, [c["n_columns"] for c in chk]))

    # ---- save ----
    F22.insert(0, "CNTSTUID", d22["CNTSTUID"].to_numpy())
    F25.insert(0, "CNTSTUID", d25["CNTSTUID"].to_numpy())
    des22 = d22[DESIGN_COLS].copy()
    des25 = d25[DESIGN_COLS].copy()
    des22["SES_H_Q"] = q22
    des25["SES_H_Q"] = q25
    des22["HISCED_H"] = hisced_map22(d22["HISCED"]).to_numpy()
    des25["HISCED_H"] = d25["HISCED"].astype(float).to_numpy()
    des22["ESCS"] = e22
    des25["ESCS"] = e25
    assert not np.isnan(des22[DESIGN_COLS[3:]].to_numpy(float)).any()
    assert not np.isnan(des25[DESIGN_COLS[3:]].to_numpy(float)).any()
    prods = [("p2_features22_%s.parquet" % cnt, F22), ("p2_features25_%s.parquet" % cnt, F25),
             ("p2_labels22_%s.parquet" % cnt, lab), ("p2_design22_%s.parquet" % cnt, des22),
             ("p2_design25_%s.parquet" % cnt, des25)]
    for name, df in prods:
        p = os.path.join(od, name)
        df.to_parquet(p, index=False)
        hashes["%s/%s" % (cnt, name)] = sha256_file(p)
    for name, df in [("p2_folds_outer_%s.csv" % cnt, outer), ("p2_folds_inner_%s.csv" % cnt, inner)]:
        p = os.path.join(od, name)
        df.to_csv(p, index=False)
        hashes["%s/%s" % (cnt, name)] = sha256_file(p)
    hashes["%s/ses_state_%s.json" % (cnt, cnt)] = sha256_file(os.path.join(od, "ses_state_%s.json" % cnt))
    return ses_rep, tf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--countries", type=str, default=",".join(COUNTRIES))
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "script": "p2_s6_01_features_folds.py", "version_tag": VERSION_TAG,
                "seeds_outer": {str(r): r for r in R_REPEATS}, "seeds_inner": "1000 * r + f",
                "primary_repeat": 1}
    log("versions %s" % versions)
    cnts = args.countries.split(",")
    hashes, summary, ses_rows, feats = {}, [], [], []
    for cnt in cnts:
        hashes["input/pisa2022_stu_%s.parquet" % cnt] = sha256_file(os.path.join(IN22, "pisa2022_stu_%s.parquet" % cnt))
        hashes["input/pisa2025_stu_%s_nopv.parquet" % cnt] = sha256_file(os.path.join(IN25, "pisa2025_stu_%s_nopv.parquet" % cnt))
        sr, tf = process_country(cnt, hashes, summary)
        ses_rows.append(sr)
        feats.append(tf)
    tag = "_".join(cnts) if len(cnts) < len(COUNTRIES) else "all"
    pd.DataFrame(ses_rows).to_csv(os.path.join(OUT_DIR, "ses_summary_%s.csv" % tag), index=False)
    pd.concat(feats).to_csv(os.path.join(OUT_DIR, "feature_list_%s.csv" % tag), index=False)
    pd.DataFrame(summary).to_csv(os.path.join(OUT_DIR, "label_summary_%s.csv" % tag), index=False)
    hashes["script_p2_s6_01"] = sha256_file(os.path.abspath(__file__))
    with open(os.path.join(OUT_DIR, "hashes_sha256_%s.json" % tag), "w") as fh:
        json.dump(hashes, fh, indent=1)
    with open(os.path.join(OUT_DIR, "versions.json"), "w") as fh:
        json.dump(versions, fh, indent=1)
    with open(os.path.join(OUT_DIR, "p2_s6_01_log_%s.txt" % tag), "w") as fh:
        fh.write("\n".join(LINES) + "\n")
    log("done")


if __name__ == "__main__":
    main()
