# s5_02_p2_extract_2025_nopv.py
# Project pisa_idn_xai, P2, stage S5. Extract PISA 2025 student and school PUF rows for
# IDN, MYS, THA, PHL, BRN, VNM WITHOUT any plausible value column (decision D33: the
# 2025 labels stay closed until the pre-registration is filed).
# Excluded: every column whose name matches ^PV[0-9] and every column whose label
# contains "plausible" (case-insensitive). The excluded list is written to a csv.
# Run: /opt/conda/bin/python s5_02_p2_extract_2025_nopv.py
import os
import re
import time
import zipfile
import subprocess
import platform
import pandas as pd
import pyreadstat

DATA_DIR = "/home/jovyan/0_azm/PISA/PISA"
WORK_DIR = "/home/jovyan/0_azm/PISA/work"
OUT_DIR = os.path.join(WORK_DIR, "pisa2025_extract_nopv")
COUNTRIES = ["IDN", "MYS", "THA", "PHL", "BRN", "VNM"]
FILES = [("CY09_MS_STU_PUF.zip", "CY09_MS_STU_PUF.sav", "stu"),
         ("CY09_MS_SCH_PUF.zip", "CY09_MS_SCH_PUF.sav", "sch")]
NPROC = 8


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def unzip_if_needed(zname, member):
    target = os.path.join(WORK_DIR, member)
    if not os.path.exists(target):
        try:
            with zipfile.ZipFile(os.path.join(DATA_DIR, zname)) as zf:
                zf.extract(member, WORK_DIR)
        except NotImplementedError:
            # the 2025 archives use a compression method that zipfile cannot read
            if os.path.exists(target):
                os.remove(target)
            subprocess.run(["unzip", "-o", os.path.join(DATA_DIR, zname), member, "-d", WORK_DIR], check=True)
    return target


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    log("python %s pandas %s pyreadstat %s" % (platform.python_version(), pd.__version__, pyreadstat.__version__))
    for zname, member, tag in FILES:
        p = unzip_if_needed(zname, member)
        _, meta = pyreadstat.read_sav(p, metadataonly=True)
        cols = meta.column_names
        labels = meta.column_names_to_labels
        excl = [c for c in cols if re.match(r"^PV[0-9]", c) or "plausible" in str(labels.get(c, "")).lower()]
        keep = [c for c in cols if c not in excl]
        pd.DataFrame({"variable": excl, "label": [labels.get(c, "") for c in excl]}).to_csv(
            os.path.join(OUT_DIR, "pisa2025_%s_excluded_columns.csv" % tag), index=False)
        log("%s: %d columns, excluded %d, kept %d" % (tag, len(cols), len(excl), len(keep)))
        df, meta2 = pyreadstat.read_file_multiprocessing(
            pyreadstat.read_sav, p, num_processes=NPROC, usecols=keep,
            apply_value_formats=False, user_missing=False)
        assert not any(re.match(r"^PV[0-9]", c) for c in df.columns)
        log("%s: read %d rows" % (tag, len(df)))
        for cnt in COUNTRIES:
            d = df[df["CNT"] == cnt]
            d.to_parquet(os.path.join(OUT_DIR, "pisa2025_%s_%s_nopv.parquet" % (tag, cnt)), index=False)
            log("  %s %s rows=%d" % (tag, cnt, len(d)))
        rows = [{"variable": v, "label": meta.column_names_to_labels.get(v, ""),
                 "value_labels": str(meta.variable_value_labels.get(v, ""))} for v in keep]
        pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "pisa2025_%s_varmeta.csv" % tag), index=False)
        del df
    log("done")


if __name__ == "__main__":
    main()
