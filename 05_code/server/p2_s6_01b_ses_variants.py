# p2_s6_01b_ses_variants.py
# VERSION_TAG: P2_S6_01B_V1 (2026-12-14)
# Project pisa_idn_xai, P2, stage S6: feature files for the registered SES sensitivity
# (preregistration Part 5, Reliability and robustness (4): "SES: composite plus mapped HISCED;
# published ESCS instead of the composite"). Indonesia, primary feature set otherwise unchanged.
# No 2025 plausible value is read (2025 data come from the no-PV extract and from p2_s6_01 outputs).
# Variants written to OUT_ROOT/<variant>/IDN/ with the same file names as p2_s6_01, so the model
# script reads them unchanged:
#   sesHisced : SES_H replaced by a 13-item composite = the 12 registered items + HISCED mapped to the
#               2025 scheme (HISCED_H from the p2_s6_01 design files). Same scoring as p2_s6_01
#               (functions copied verbatim): items standardised with 2022 weighted mean and SD, first
#               eigenvector of the 2022 weighted pairwise Pearson correlation matrix, at least 8 items
#               present, rescaled to 2022 weighted mean 0 and SD 1; frozen on 2022, applied to 2025.
#   escs      : SES_H replaced by the published ESCS (column named ESCS).
# Labels, design, fold files are copied byte for byte from p2_s6_01 (SHA-256 checked).
# Run: /opt/conda/bin/python p2_s6_01b_ses_variants.py
import os
import json
import shutil
import hashlib
import platform
import numpy as np
import pandas as pd

IN01 = "/home/jovyan/0_azm/PISA/code/out/p2_s6_01"
IN22 = "/home/jovyan/0_azm/PISA/work/pisa2022_extract"
IN25 = "/home/jovyan/0_azm/PISA/work/pisa2025_extract_nopv"
OUT_ROOT = "/home/jovyan/0_azm/PISA/code/out/p2_s6_01_ses"
VERSION_TAG = "P2_S6_01B_V1"
CNT = "IDN"
SES_MIN_ITEMS = 8
MISS_MAX_PCT = 20.0
SES_ITEMS = ["ST250Q01JA", "ST250Q02JA", "ST250Q04JA", "ST251Q01JA", "ST251Q06JA", "ST251Q07JA",
             "ST254Q01JA", "ST254Q02JA", "ST254Q03JA", "ST254Q04JA", "ST254Q05JA", "ST255Q01JA"]
COPY_FILES = ["p2_labels22_IDN.parquet", "p2_design22_IDN.parquet", "p2_design25_IDN.parquet",
              "p2_folds_outer_IDN.csv", "p2_folds_inner_IDN.csv"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---- copied verbatim from p2_s6_01_features_folds.py (SHA-256 21e2316e...) ----
def wquantile(x, w, qs):
    o = np.argsort(x)
    x = x[o]
    w = w[o]
    cw = np.cumsum(w) / w.sum()
    return [float(x[np.searchsorted(cw, q)]) for q in qs]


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


# ---- end of verbatim block ----


def main():
    log = []
    reg = json.load(open(os.path.join(IN01, "hashes_sha256_all.json")))
    d1 = os.path.join(IN01, CNT)
    F22 = pd.read_parquet(os.path.join(d1, "p2_features22_IDN.parquet"))
    F25 = pd.read_parquet(os.path.join(d1, "p2_features25_IDN.parquet"))
    des22 = pd.read_parquet(os.path.join(d1, "p2_design22_IDN.parquet"))
    des25 = pd.read_parquet(os.path.join(d1, "p2_design25_IDN.parquet"))
    for fn in ["p2_features22_IDN.parquet", "p2_features25_IDN.parquet"] + COPY_FILES:
        assert sha256_file(os.path.join(d1, fn)) == reg["IDN/" + fn], fn
    s22 = pd.read_parquet(os.path.join(IN22, "pisa2022_stu_IDN.parquet"), columns=["CNTSTUID"] + SES_ITEMS)
    s25 = pd.read_parquet(os.path.join(IN25, "pisa2025_stu_IDN_nopv.parquet"), columns=["CNTSTUID"] + SES_ITEMS)
    assert not [c for c in s25.columns if c.startswith("PV")]
    s22 = s22.sort_values("CNTSTUID").reset_index(drop=True)
    s25 = s25.sort_values("CNTSTUID").reset_index(drop=True)
    assert (s22.CNTSTUID.to_numpy() == F22.CNTSTUID.to_numpy()).all()
    assert (s25.CNTSTUID.to_numpy() == F25.CNTSTUID.to_numpy()).all()
    w22 = des22["W_FSTUWT"].to_numpy(float)
    w25 = des25["W_FSTUWT"].to_numpy(float)
    summ = []
    # ---- variant sesHisced ----
    it22 = ses_recode(s22)
    it25 = ses_recode(s25)
    it22["HISCED_H"] = des22["HISCED_H"].to_numpy(float)
    it25["HISCED_H"] = des25["HISCED_H"].to_numpy(float)
    st = ses_fit(it22, w22)
    st["items"] = list(it22.columns)
    sc22, _ = ses_apply(it22, st)
    sc25, _ = ses_apply(it25, st)
    assert min(st["eigvec1"]) > 0, "non-positive item weight in 13-item composite"
    # reproduction check: the same functions on the 12 items reproduce the registered SES_H
    st12 = ses_fit(ses_recode(s22), w22)
    r22, _ = ses_apply(ses_recode(s22), st12)
    rep = float(np.nanmax(np.abs(r22 - F22["SES_H"].to_numpy(float))))
    assert rep < 1e-9, rep
    m25, sd25 = w_mean_sd(sc25, w25)
    summ.append({"variant": "sesHisced", "share_var_pc1": st["share_var_pc1"],
                 "eigvec_HISCED": st["eigvec1"][-1], "eigvec_min": min(st["eigvec1"]),
                 "miss_pct22": 100 * np.isnan(sc22).mean(), "miss_pct25": 100 * np.isnan(sc25).mean(),
                 "corr_with_SES_H_22": float(pd.Series(sc22).corr(F22["SES_H"])),
                 "mean25_on22scale_w": m25, "sd25_on22scale_w": sd25, "reproduction_maxdiff_SES_H": rep})
    # ---- variant escs ----
    e22 = des22["ESCS"].to_numpy(float)
    e25 = des25["ESCS"].to_numpy(float)
    summ.append({"variant": "escs", "miss_pct22": 100 * np.isnan(e22).mean(), "miss_pct25": 100 * np.isnan(e25).mean(),
                 "corr_with_SES_H_22": float(pd.Series(e22).corr(F22["SES_H"])),
                 "mean22_w": w_mean_sd(e22, w22)[0], "mean25_w": w_mean_sd(e25, w25)[0]})
    hashes = {}
    for var, a22, a25, col in [("sesHisced", sc22, sc25, "SES_H"), ("escs", e22, e25, "ESCS")]:
        od = os.path.join(OUT_ROOT, var, CNT)
        os.makedirs(od, exist_ok=True)
        G22 = F22.copy()
        G25 = F25.copy()
        pos = list(G22.columns).index("SES_H")
        G22 = G22.drop(columns=["SES_H"])
        G25 = G25.drop(columns=["SES_H"])
        G22.insert(pos, col, a22)
        G25.insert(pos, col, a25)
        assert list(G22.columns) == list(G25.columns)
        m22, m25_ = 100 * np.isnan(a22).mean(), 100 * np.isnan(a25).mean()
        assert m22 <= MISS_MAX_PCT and m25_ <= MISS_MAX_PCT, (var, m22, m25_)
        for fn, df in [("p2_features22_IDN.parquet", G22), ("p2_features25_IDN.parquet", G25)]:
            df.to_parquet(os.path.join(od, fn), index=False)
            hashes["%s/%s" % (var, fn)] = sha256_file(os.path.join(od, fn))
        for fn in COPY_FILES:
            shutil.copyfile(os.path.join(d1, fn), os.path.join(od, fn))
            assert sha256_file(os.path.join(od, fn)) == reg["IDN/" + fn]
        if var == "sesHisced":
            with open(os.path.join(od, "ses_state_IDN_13items.json"), "w") as fh:
                json.dump(st, fh, indent=1)
    pd.DataFrame(summ).to_csv(os.path.join(OUT_ROOT, "ses_variants_summary_IDN.csv"), index=False)
    meta = {"script": "p2_s6_01b_ses_variants.py", "version_tag": VERSION_TAG,
            "script_sha256": sha256_file(os.path.abspath(__file__)), "python": platform.python_version(),
            "numpy": np.__version__, "pandas": pd.__version__, "hashes": hashes}
    with open(os.path.join(OUT_ROOT, "ses_variants_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(pd.DataFrame(summ).round(4).to_string(index=False), flush=True)
    print(json.dumps(meta, indent=1), flush=True)


if __name__ == "__main__":
    main()
