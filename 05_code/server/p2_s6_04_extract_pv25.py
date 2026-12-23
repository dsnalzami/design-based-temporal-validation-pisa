# p2_s6_04_extract_pv25.py
# VERSION_TAG: P2_S6_04_V1 (2026-12-14)
# Project pisa_idn_xai, P2, stage S6, part 4: UNBLINDING of the 2025 labels (D33).
# Run ONLY after the authors report that the OSF registration of P2 has status "Embargoed".
# What it does, in this order:
#   1. Refuses to run if an unblinding record already exists (the PVs are opened once).
#   2. Writes the opening time (UTC and WIB = UTC+7), the OSF registration id and status given
#      on the command line, and the SHA-256 of the 2025 student zip, BEFORE any PV is read.
#   3. Extracts the 2025 student SPSS file to a temporary folder, reads only CNT, CNTSTUID and
#      PV1..PV10 for READ and MATH for IDN, MYS, THA, PHL, BRN, writes one parquet per country,
#      checks that the student ids equal those of the no-PV extract, deletes the temporary
#      SPSS file (the original zip stays), and records the SHA-256 of every output file.
# Run: /opt/conda/bin/python p2_s6_04_extract_pv25.py --osf_id xxxxx --osf_status Embargoed --reported "2026-12-14 08:00 WIB"
import os
import json
import time
import shutil
import hashlib
import argparse
import platform
import subprocess
import datetime
import pandas as pd
import pyreadstat

DATA_DIR = "/home/jovyan/0_azm/PISA/PISA"
NOPV_DIR = "/home/jovyan/0_azm/PISA/work/pisa2025_extract_nopv"
TMP_DIR = "/home/jovyan/0_azm/PISA/work/tmp_pv25_unblind"
OUT_DIR = "/home/jovyan/0_azm/PISA/code/out/p2_s6_04_pv25"
ZIP = "CY09_MS_STU_PUF.zip"
MEMBER = "CY09_MS_STU_PUF.sav"
VERSION_TAG = "P2_S6_04_V1"
COUNTRIES = ["IDN", "MYS", "THA", "PHL", "BRN"]
PV_COLS = ["PV%d%s" % (m, d) for d in ["READ", "MATH"] for m in range(1, 11)]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now_pair():
    u = datetime.datetime.now(datetime.timezone.utc)
    w = u.astimezone(datetime.timezone(datetime.timedelta(hours=7)))
    return u.strftime("%Y-%m-%d %H:%M:%S UTC"), w.strftime("%Y-%m-%d %H:%M:%S WIB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--osf_id", required=True)
    ap.add_argument("--osf_status", required=True)
    ap.add_argument("--reported", required=True, help="when the authors reported the status")
    args = ap.parse_args()
    assert args.osf_status == "Embargoed", "registration status must be Embargoed"
    os.makedirs(OUT_DIR, exist_ok=True)
    rec_path = os.path.join(OUT_DIR, "unblinding_record.json")
    assert not os.path.exists(rec_path), "unblinding record exists: 2025 PVs were already opened"
    assert not os.path.exists(rec_path + ".partial"), "partial unblinding record exists: inspect before any rerun"
    t_utc, t_wib = now_pair()
    rec = {"script": "p2_s6_04_extract_pv25.py", "version_tag": VERSION_TAG,
           "script_sha256": sha256_file(os.path.abspath(__file__)),
           "osf_registration_id": args.osf_id, "osf_status_reported": args.osf_status,
           "status_reported_by_authors_at": args.reported,
           "opened_utc": t_utc, "opened_wib": t_wib,
           "zip_sha256": sha256_file(os.path.join(DATA_DIR, ZIP)),
           "python": platform.python_version(), "pandas": pd.__version__, "pyreadstat": pyreadstat.__version__,
           "columns_read": ["CNT", "CNTSTUID"] + PV_COLS, "files": {}, "rows": {}}
    with open(rec_path + ".partial", "w") as fh:
        json.dump(rec, fh, indent=1)
    print("opening 2025 plausible values at %s / %s" % (t_utc, t_wib), flush=True)
    os.makedirs(TMP_DIR, exist_ok=True)
    subprocess.run(["unzip", "-o", os.path.join(DATA_DIR, ZIP), MEMBER, "-d", TMP_DIR], check=True)
    sav = os.path.join(TMP_DIR, MEMBER)
    rec["sav_sha256"] = sha256_file(sav)
    df, _ = pyreadstat.read_file_multiprocessing(pyreadstat.read_sav, sav, num_processes=8,
                                                 usecols=["CNT", "CNTSTUID"] + PV_COLS,
                                                 apply_value_formats=False, user_missing=False)
    for cnt in COUNTRIES:
        d = df[df["CNT"] == cnt].drop(columns=["CNT"]).sort_values("CNTSTUID").reset_index(drop=True)
        ref = pd.read_parquet(os.path.join(NOPV_DIR, "pisa2025_stu_%s_nopv.parquet" % cnt), columns=["CNTSTUID"])
        assert set(ref.CNTSTUID) == set(d.CNTSTUID) and d.CNTSTUID.is_unique, cnt
        assert not d[PV_COLS].isna().any().any(), cnt
        name = "pisa2025_pv_%s.parquet" % cnt
        p = os.path.join(OUT_DIR, name)
        d.to_parquet(p, index=False)
        rec["files"][name] = sha256_file(p)
        rec["rows"][cnt] = int(len(d))
        print(cnt, len(d), flush=True)
    del df
    os.remove(sav)
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    rec["finished_utc"], rec["finished_wib"] = now_pair()
    rec["temporary_sav_deleted"] = not os.path.exists(sav)
    with open(rec_path, "w") as fh:
        json.dump(rec, fh, indent=1)
    os.remove(rec_path + ".partial")
    print(json.dumps(rec, indent=1), flush=True)


if __name__ == "__main__":
    main()
