# s5_03_p2_feature_audit.py
# Project pisa_idn_xai, P2, stage S5: metadata and feature audit PISA 2022 vs 2025 for
# IDN, MYS, THA, PHL, BRN (VNM appendix only). Plausible values of 2025 are NOT read:
# the 2025 inputs are the *_nopv extracts from s5_02 (decision D33). No outcome is used.
# Outputs (csv): design per country and cycle; variable comparison (names, labels, value
# labels, valid categories) for variables present in both cycles; weighted missingness
# per country and cycle; weighted distribution shift per variable (total variation
# distance for categorical, standardized mean difference for continuous).
# Revision 2026-12-12 b: valid categories separated from missing codes by label text
# (first run dropped valid codes 5 to 9, e.g. HISCED ISCED 5 to 8).
# Run: /opt/conda/bin/python s5_03_p2_feature_audit.py
import os
import re
import ast
import time
import platform
import numpy as np
import pandas as pd

W22 = "/home/jovyan/0_azm/PISA/work/pisa2022_extract"
W25 = "/home/jovyan/0_azm/PISA/work/pisa2025_extract_nopv"
OUT_DIR = "/home/jovyan/0_azm/PISA/code/out/p2_s5_feature_audit"
COUNTRIES = ["IDN", "MYS", "THA", "PHL", "BRN", "VNM"]
MISS_CODES = {5.0, 6.0, 7.0, 8.0, 9.0, 95.0, 96.0, 97.0, 98.0, 99.0, 995.0, 996.0, 997.0, 998.0, 999.0,
              9995.0, 9996.0, 9997.0, 9998.0, 9999.0}
EXCLUDE_PREFIX = ("W_FSTURWT", "W_SCHGRNRABWT", "PV")
ID_LIKE = {"CNT", "CNTRYID", "CNTSCHID", "CNTSTUID", "CYC", "NatCen", "STRATUM", "SUBNATIO", "REGION",
           "OECD", "W_FSTUWT", "SENWT", "VER_DAT", "UNIT", "WVARSTRR", "W_SCHGRNRABWT"}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def parse_vl(s):
    if not isinstance(s, str) or s.strip() in ("", "nan"):
        return {}
    try:
        return ast.literal_eval(s)
    except Exception:
        return {}


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


MISS_LABEL = re.compile(r"^(valid skip|not applicable|not administered|invalid|no response|missing|system missing|not reached|n a)( |$)")


def valid_cats(vl):
    # missing categories identified by label text, not by code value (codes 5 to 9 can be valid)
    out = {}
    for k, v in vl.items():
        if isinstance(k, (int, float)) and not MISS_LABEL.match(norm(v)):
            out[float(k)] = norm(v)
    return out


def load(cycle, tag, cnt):
    if cycle == 2022:
        return pd.read_parquet(os.path.join(W22, "pisa2022_%s_%s.parquet" % (tag, cnt)))
    return pd.read_parquet(os.path.join(W25, "pisa2025_%s_%s_nopv.parquet" % (tag, cnt)))


def wmiss(x, w):
    m = pd.isna(x)
    return 100.0 * w[m].sum() / w.sum()


def tvd(x22, w22, x25, w25):
    a = pd.Series(w22).groupby(np.asarray(x22)).sum()
    b = pd.Series(w25).groupby(np.asarray(x25)).sum()
    a = a / a.sum()
    b = b / b.sum()
    idx = a.index.union(b.index)
    return 0.5 * np.abs(a.reindex(idx, fill_value=0) - b.reindex(idx, fill_value=0)).sum()


def smd(x22, w22, x25, w25):
    m1 = np.average(x22, weights=w22)
    m2 = np.average(x25, weights=w25)
    v1 = np.average((x22 - m1) ** 2, weights=w22)
    v2 = np.average((x25 - m2) ** 2, weights=w25)
    return (m2 - m1) / np.sqrt((v1 + v2) / 2.0) if v1 + v2 > 0 else np.nan


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    log("python %s numpy %s pandas %s" % (platform.python_version(), np.__version__, pd.__version__))
    meta = {}
    for tag in ["stu", "sch"]:
        m22 = pd.read_csv(os.path.join(W22, "pisa2022_%s_varmeta.csv" % tag)).set_index("variable")
        m25 = pd.read_csv(os.path.join(W25, "pisa2025_%s_varmeta.csv" % tag)).set_index("variable")
        meta[tag] = (m22, m25)

    # ---------- design per country and cycle ----------
    rows = []
    for cnt in COUNTRIES:
        for cyc in [2022, 2025]:
            s = load(cyc, "stu", cnt)
            h = load(cyc, "sch", cnt)
            mt = meta["stu"][0] if cyc == 2022 else meta["stu"][1]
            am_lab = parse_vl(mt.loc["ADMINMODE", "value_labels"]) if "ADMINMODE" in mt.index else {}
            am = s["ADMINMODE"].map(lambda v: am_lab.get(v, str(v))) if "ADMINMODE" in s.columns else pd.Series([], dtype=str)
            nrep = len([c for c in s.columns if c.startswith("W_FSTURWT")])
            rows.append({"country": cnt, "cycle": cyc, "n_students": len(s), "n_schools_stu": s["CNTSCHID"].nunique(),
                         "n_school_rows": len(h), "sum_W_FSTUWT": float(s["W_FSTUWT"].sum()), "n_replicates": nrep,
                         "adminmode": str(am.value_counts().to_dict()),
                         "n_strata": s["STRATUM"].nunique() if "STRATUM" in s.columns else np.nan,
                         "school_weight_in_sch_file": "W_SCHGRNRABWT" in h.columns})
    td = pd.DataFrame(rows)
    td.to_csv(os.path.join(OUT_DIR, "A_design_by_country_cycle.csv"), index=False)
    log("design:\n%s" % td.to_string(index=False))

    # ---------- variable comparison ----------
    for tag in ["stu", "sch"]:
        m22, m25 = meta[tag]
        common = [v for v in m22.index if v in m25.index and v not in ID_LIKE and not v.startswith(EXCLUDE_PREFIX)]
        log("%s: variables 2022 %d, 2025 %d, common names (excluding ids, weights, PV) %d" % (tag, len(m22), len(m25), len(common)))
        data = {(cnt, cyc): load(cyc, tag, cnt) for cnt in COUNTRIES for cyc in [2022, 2025]}
        rows = []
        for v in common:
            vl22 = valid_cats(parse_vl(m22.loc[v, "value_labels"]))
            vl25 = valid_cats(parse_vl(m25.loc[v, "value_labels"]))
            r = {"file": tag, "variable": v, "label_2022": m22.loc[v, "label"], "label_2025": m25.loc[v, "label"],
                 "label_same": norm(m22.loc[v, "label"]) == norm(m25.loc[v, "label"]),
                 "n_valid_cats_2022": len(vl22), "n_valid_cats_2025": len(vl25),
                 "cat_codes_same": sorted(vl22.keys()) == sorted(vl25.keys()),
                 "cat_labels_same": vl22 == vl25,
                 "cats_2022": "; ".join("%g=%s" % (k, vl22[k]) for k in sorted(vl22))[:900],
                 "cats_2025": "; ".join("%g=%s" % (k, vl25[k]) for k in sorted(vl25))[:900]}
            for cnt in COUNTRIES:
                d22 = data[(cnt, 2022)]
                d25 = data[(cnt, 2025)]
                if tag == "stu":
                    w22 = d22["W_FSTUWT"].to_numpy(float)
                    w25 = d25["W_FSTUWT"].to_numpy(float)
                else:
                    w22 = np.ones(len(d22))
                    w25 = np.ones(len(d25))
                x22 = d22[v].to_numpy() if v in d22.columns else np.full(len(d22), np.nan)
                x25 = d25[v].to_numpy() if v in d25.columns else np.full(len(d25), np.nan)
                r["miss22_%s" % cnt] = round(wmiss(x22, w22), 2)
                r["miss25_%s" % cnt] = round(wmiss(x25, w25), 2)
                ok22 = ~pd.isna(x22)
                ok25 = ~pd.isna(x25)
                shift = np.nan
                if ok22.sum() > 30 and ok25.sum() > 30:
                    try:
                        a = x22[ok22].astype(float)
                        b = x25[ok25].astype(float)
                        if len(vl22) > 0 or len(np.unique(a)) <= 12:
                            shift = tvd(a, w22[ok22], b, w25[ok25])
                            r["shift_type"] = "TVD"
                        else:
                            shift = smd(a, w22[ok22], b, w25[ok25])
                            r["shift_type"] = "SMD"
                    except (ValueError, TypeError):
                        r["shift_type"] = "non_numeric"
                r["shift_%s" % cnt] = None if shift is None or (isinstance(shift, float) and np.isnan(shift)) else round(float(shift), 3)
            rows.append(r)
        tc = pd.DataFrame(rows)
        tc.to_csv(os.path.join(OUT_DIR, "B_common_variables_%s.csv" % tag), index=False)
        core5 = ["IDN", "MYS", "THA", "PHL", "BRN"]
        avail = tc[[all((tc.loc[i, "miss22_%s" % c] <= 20) and (tc.loc[i, "miss25_%s" % c] <= 20) for c in core5) for i in tc.index]]
        log("%s: common %d; label same %d; category codes same %d; category labels same %d; <=20pct missing in all 5 core countries both cycles %d"
            % (tag, len(tc), int(tc["label_same"].sum()), int(tc["cat_codes_same"].sum()), int(tc["cat_labels_same"].sum()), len(avail)))
        idn = tc[(tc["miss22_IDN"] <= 20) & (tc["miss25_IDN"] <= 20)]
        log("%s: <=20pct missing in IDN both cycles %d" % (tag, len(idn)))
        del data
    log("done")


if __name__ == "__main__":
    main()
