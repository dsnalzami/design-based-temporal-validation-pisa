# s5_00_extract_2022.py
# Project pisa_idn_xai, stage S5. Extract PISA 2022 student and school PUF
# rows for IDN (P1) and MYS, THA, PHL, BRN, VNM (P2 replication or appendix)
# from the official OECD SPSS files. No variable is transformed here.
# User-defined missing codes are converted to NaN by pyreadstat (user_missing=False).
# Output: parquet per file plus a variable metadata csv.
# Run: /opt/conda/bin/python s5_00_extract_2022.py
import os
import sys
import time
import zipfile
import platform
import pandas as pd
import pyreadstat

DATA_DIR = "/home/jovyan/0_azm/PISA/PISA"
WORK_DIR = "/home/jovyan/0_azm/PISA/work"
OUT_DIR = os.path.join(WORK_DIR, "pisa2022_extract")
COUNTRIES = ["IDN", "MYS", "THA", "PHL", "BRN", "VNM"]
FILES = [("STU_QQQ_SPSS.zip", "CY08MSP_STU_QQQ.SAV", "stu"),
         ("SCH_QQQ_SPSS.zip", "CY08MSP_SCH_QQQ.SAV", "sch")]
CHUNK = 40000


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def unzip_if_needed(zname, member):
    target = os.path.join(WORK_DIR, member)
    if os.path.exists(target):
        return target
    with zipfile.ZipFile(os.path.join(DATA_DIR, zname)) as zf:
        zf.extract(member, WORK_DIR)
    return target


def extract(sav_path, tag):
    parts = []
    meta_keep = None
    n_total = 0
    for df, meta in pyreadstat.read_file_in_chunks(
            pyreadstat.read_sav, sav_path, chunksize=CHUNK,
            apply_value_formats=False, user_missing=False):
        n_total += len(df)
        sub = df[df["CNT"].isin(COUNTRIES)]
        if len(sub) > 0:
            parts.append(sub.copy())
        meta_keep = meta
        del df
    out = pd.concat(parts, ignore_index=True)
    log("%s: read %d rows, kept %d" % (tag, n_total, len(out)))
    for cnt in COUNTRIES:
        d = out[out["CNT"] == cnt]
        d.to_parquet(os.path.join(OUT_DIR, "pisa2022_%s_%s.parquet" % (tag, cnt)), index=False)
        log("  %s %s rows=%d" % (tag, cnt, len(d)))
    rows = []
    for v in meta_keep.column_names:
        rows.append({"variable": v,
                     "label": meta_keep.column_names_to_labels.get(v, ""),
                     "value_labels": str(meta_keep.variable_value_labels.get(v, "")),
                     "missing_ranges": str(meta_keep.missing_ranges.get(v, "")) if hasattr(meta_keep, "missing_ranges") else ""})
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "pisa2022_%s_varmeta.csv" % tag), index=False)
    return n_total, len(out)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    log("python %s pandas %s pyreadstat %s" % (platform.python_version(), pd.__version__, pyreadstat.__version__))
    for zname, member, tag in FILES:
        p = unzip_if_needed(zname, member)
        log("reading %s" % p)
        extract(p, tag)
    log("done")


if __name__ == "__main__":
    main()
