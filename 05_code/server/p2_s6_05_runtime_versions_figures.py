# p2_s6_05_runtime_versions_figures.py
# VERSION_TAG: P2_S6_05_V3 (2026-12-16; V3 wraps the x-axis label of the RQ2 condition figure, which overlapped;
# V2 adds the versions files of p2_s6_03 test modes and p2_s6_04, and fixes the
# driver wall times: E from its START line, A from the job logs)
# Project pisa_idn_xai, P2, S6 part 05: code-rule items of CLAUDE.md for P2 (runtime, package versions,
# complexity, FLOPS note) and the result figures. Reads existing outputs only; no model is refitted and no
# new estimate on the 2025 labels is computed (figures plot the registered estimates of p2_s6_03).
#   (1) Package versions: every versions.json / versions_real_*.json under out/p2_s6_0*, SHA-256 of the
#       P2 scripts in the code folder, and the environment now.
#   (2) Training runtime from timing.json of p2_s6_02 (all runs); tuning of IDN main r = 1 was reused from the
#       timing test, so its tuning seconds are read from logs_p2_s6_02/timing_IDN_r1_f*.log.
#       Times are wall-clock under the load of parallel jobs (not isolated benchmarks).
#   (3) Analysis runtime of p2_s6_03 mode real from log_real_*.txt (start line and "<DOM> done (s)" lines),
#       driver wall times from the dated driver/status logs.
#   (4) Inference timing measured now, single thread, IDN main r = 1, fold 0, PV1, all 2025 students;
#       predictions are checked against the saved P25 files.
#   (5) Complexity: trees and leaves of the selected models (selected.json of every run).
#   (6) FLOPS note (tree models; reason written to flops_note.txt).
#   (7) Figures (300 dpi, English labels, seaborn style with matplotlib fallback):
#       fig_p2_s6_05_rq1_dqwk_forest.png   delta QWK all IDN runs and replication, 90% CI, margin +/-0.08
#       fig_p2_s6_05_rq2_conditions.png    RQ2 error per condition (a, b, c, d), IDN primary, 90% CI, margin +/-3 pp
#       fig_p2_s6_05_rq2_error_runs.png    RQ2 error (a) all IDN runs and replication, 90% CI, margin +/-3 pp
# Run: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /opt/conda/bin/python p2_s6_05_runtime_versions_figures.py
import os
import re
import glob
import json
import time
import hashlib
import platform
import numpy as np
import pandas as pd
import scipy
import lightgbm as lgb

CODE = "/home/jovyan/0_azm/PISA/code"
BASE = CODE + "/out"
REAL = BASE + "/p2_s6_03/real"
OUT_DIR = BASE + "/p2_s6_05"
FIG_DIR = OUT_DIR + "/figures"
VERSION_TAG = "P2_S6_05_V3"
DOMAINS = ["READ", "MATH"]
DOM_LABEL = {"READ": "Reading", "MATH": "Mathematics"}
MARGIN_QWK = 0.08
MARGIN_ERR_PP = 3.0
N_FOLDS = 5
M_PV = 10

# run key in summary_all_runs.csv -> (display label, group)
RUNS = [("IDN_main_r1", "IDN primary (split r = 1)", "IDN"),
        ("IDN_noG_r1", "IDN without gender", "IDN"),
        ("IDN_noSch_r1", "IDN without school features", "IDN"),
        ("IDN_noGSch_r1", "IDN without gender and school features", "IDN"),
        ("IDN_main_r1_cut+1.96LE", "IDN 2025 cut-offs +1.96 LE", "IDN"),
        ("IDN_main_r1_cut-1.96LE", "IDN 2025 cut-offs -1.96 LE", "IDN"),
        ("IDN_main_r2", "IDN split r = 2", "IDN"),
        ("IDN_main_r3", "IDN split r = 3", "IDN"),
        ("IDN_main_r4", "IDN split r = 4", "IDN"),
        ("IDN_main_r5", "IDN split r = 5", "IDN"),
        ("IDN_sesHisced_r1", "IDN SES composite + HISCED", "IDN"),
        ("IDN_escs_r1", "IDN published ESCS", "IDN"),
        ("MYS_main_r1", "MYS (replication)", "REP"),
        ("THA_main_r1", "THA (replication)", "REP"),
        ("PHL_main_r1", "PHL (replication)", "REP"),
        ("BRN_main_r1", "BRN (replication)", "REP")]
COND = [("e_a", "(a) No adjustment"), ("e_b", "(b) Covariate-shift reweighting"),
        ("e_c", "(c) Prior-shift EM"), ("e_d", "(d) Recalibration, 30% schools labelled")]

# ---- preprocessing apply step (verbatim from p2_s6_03_rq1_rq2.py, P2_S6_03_V3) ----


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


def m1_cum_to_class(Q):
    """Copy of the M1 LIBRARY function (P1 s6_03): monotone rearrangement of P(Y > k)."""
    Q = np.clip(np.asarray(Q, dtype=float), 0.0, 1.0)
    crossed = float(np.mean(np.any(np.diff(Q, axis=1) > 0, axis=1)))
    Qs = -np.sort(-Q, axis=1)
    n, km1 = Qs.shape
    P = np.empty((n, km1 + 1))
    P[:, 0] = 1.0 - Qs[:, 0]
    P[:, 1:km1] = Qs[:, :-1] - Qs[:, 1:]
    P[:, km1] = Qs[:, -1]
    return P, crossed

# ======================= p2_s6_05 code (new) =======================
LINES = []
PKG = ["python", "numpy", "pandas", "scipy", "lightgbm", "pyreadstat", "sklearn", "scikit-learn"]


def log(msg):
    s = time.strftime("%H:%M:%S") + " " + str(msg)
    print(s, flush=True)
    LINES.append(s)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def versions_manifest():
    paths = sorted(set(glob.glob(os.path.join(BASE, "p2_s6_0*", "**", "versions*.json"), recursive=True)
                       + glob.glob(os.path.join(BASE, "p2_s6_0*", "**", "unblinding_record.json"), recursive=True)
                       + glob.glob(os.path.join(BASE, "p2_s6_0*", "**", "ses_variants_meta.json"), recursive=True)))
    rows = []
    for p in paths:
        rel = os.path.relpath(p, BASE)
        if rel.startswith("p2_s6_05"):
            continue
        try:
            v = json.load(open(p))
        except Exception:
            continue
        part = rel.split(os.sep)[0]
        if part == "p2_s6_03":
            part = "p2_s6_03_" + rel.split(os.sep)[1]
            if os.path.basename(p) in ("unblinding_record.json", "ses_variants_meta.json"):
                continue          # copies of the p2_s6_04 and p2_s6_01_ses files
        for k, val in v.items():
            if k in PKG or k in ("script", "version_tag", "script_sha256", "threads", "seed_lightgbm"):
                rows.append({"part": part, "file": rel, "key": k, "value": str(val)})
    T = pd.DataFrame(rows)
    S = (T[T.key.isin(PKG + ["script", "version_tag", "script_sha256"])].groupby(["part", "key"])["value"]
         .agg(lambda s: " | ".join(sorted(set(s)))).unstack("key"))
    H = pd.DataFrame([{"script": os.path.basename(p), "sha256": sha256_file(p), "bytes": os.path.getsize(p)}
                      for p in sorted(glob.glob(os.path.join(CODE, "p2_s6_*.py")) + glob.glob(os.path.join(CODE, "run_p2_*.sh")))])
    return T, S, H, len(paths)


def live_versions():
    out = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
           "scipy": scipy.__version__, "lightgbm": lgb.__version__, "platform": platform.platform(),
           "cpu_count": os.cpu_count()}
    for mod in ["pyreadstat", "sklearn", "matplotlib", "seaborn", "pyarrow"]:
        try:
            m = __import__(mod)
            out[mod] = m.__version__
        except Exception as e:
            out[mod] = "unavailable: %r" % (e,)
    return out


def timing_test_tuning():
    """IDN main r = 1 reused the tuning of the timing test (5 folds in parallel x 8 threads, PV1 only)."""
    pat = re.compile(r"(READ|MATH) tuned in ([\d.]+) s")
    out = {}
    for f in range(N_FOLDS):
        p = os.path.join(CODE, "logs_p2_s6_02", "timing_IDN_r1_f%d.log" % f)
        for line in open(p):
            mt = pat.search(line)
            if mt:
                out[(f, mt.group(1))] = float(mt.group(2))
    return out


def training_rows():
    tt = timing_test_tuning()
    rows = []
    for p in sorted(glob.glob(os.path.join(BASE, "p2_s6_02*", "*", "r*", "f*", "timing.json"))):
        rel = os.path.relpath(p, BASE).split(os.sep)
        run_dir = rel[0]
        t = json.load(open(p))
        variant = run_dir.replace("p2_s6_02", "").lstrip("_") or "main"
        r, f = int(t["repeat"]), int(t["fold"])
        if r == 1 and variant == "main" and t["country"] == "IDN":
            phase = "A (before registration; tuning from timing test, 5 x 8 threads)"
            conc = 6
        elif r == 1 and variant in ("main", "noG", "noSch", "noGSch"):
            phase = "A (before registration)"
            conc = 6
        elif variant in ("sesHisced", "escs"):
            phase = "E (after registration, before unblinding)"
            conc = 6
        else:
            phase = "S (after registration, before unblinding)"
            conc = 6
        reused = bool(t.get("tuning_reused", False))
        for dom in DOMAINS:
            fk = [k for k in t if k.startswith("fit_sec_%s_pv" % dom)]
            pk = [k for k in t if k.startswith("pred25_sec_%s_pv" % dom)]
            tune = tt[(f, dom)] if reused else float(t["tune_sec_%s" % dom])
            rows.append({"run_dir": run_dir, "country": t["country"], "variant": variant, "repeat": r, "fold": f,
                         "domain": dom, "phase": phase, "threads": 8, "concurrent_processes": conc,
                         "tuning_reused_from_timing_test": reused, "tune_sec": tune,
                         "fit_sec_total": float(sum(t[k] for k in fk)), "n_fits": len(fk),
                         "fit_sec_per_pv_mean": float(np.mean([t[k] for k in fk])),
                         "pred25_sec_total": float(sum(t[k] for k in pk)),
                         "pred25_sec_per_pv_mean": float(np.mean([t[k] for k in pk])),
                         "n_train": t["n_train"], "n_test": t["n_test"], "n_2025": t["n_2025"],
                         "n_features_design": t["n_features"]})
    return pd.DataFrame(rows)


def training_summary(TR):
    g = TR.copy()
    g["thread_sec"] = (g.tune_sec + g.fit_sec_total + g.pred25_sec_total) * g.threads
    S = g.groupby(["country", "variant", "repeat"]).agg(
        folds=("fold", "nunique"), n_features_design_mean=("n_features_design", "mean"),
        n_train_mean=("n_train", "mean"), n_2025=("n_2025", "first"),
        tune_sec_per_fold_domain_mean=("tune_sec", "mean"), tune_sec_per_fold_domain_max=("tune_sec", "max"),
        fit_sec_per_pv_mean=("fit_sec_per_pv_mean", "mean"), pred25_sec_per_pv_mean=("pred25_sec_per_pv_mean", "mean"),
        logged_job_sec_sum=("thread_sec", lambda x: float(x.sum() / 8.0)),
        thread_hours=("thread_sec", lambda x: float(x.sum() / 3600.0))).reset_index()
    S["tuning_share_of_logged"] = (TR.groupby(["country", "variant", "repeat"]).tune_sec.sum().to_numpy()
                                   / S.logged_job_sec_sum.to_numpy())
    return S


def analysis_rows():
    rows = []
    ts = re.compile(r"^(\d{2}):(\d{2}):(\d{2}) ")
    done = re.compile(r"(READ|MATH) done \((\d+) s\)")
    for key, label, grp in RUNS:
        p = os.path.join(REAL, "log_real_%s.txt" % key)
        start, sec = None, {}
        for line in open(p):
            if start is None:
                mt = ts.match(line)
                if mt:
                    start = "%s:%s:%s" % mt.groups()
            md = done.search(line)
            if md:
                sec[md.group(1)] = float(md.group(2))
        rows.append({"run": key, "label": label, "start_utc_2026_12_16": start,
                     "read_sec": sec.get("READ"), "math_sec": sec.get("MATH", np.nan) - sec.get("READ", np.nan),
                     "total_sec": sec.get("MATH"), "blas_threads": 8, "concurrent_processes_max": 6})
    A = pd.DataFrame(rows)
    A["total_hours"] = A.total_sec / 3600.0
    A["thread_hours_upper"] = A.total_sec * 8 / 3600.0
    return A


def driver_walls():
    dated = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2}:\d{2}:\d{2})")
    rows = []
    for name, p in [("A: models r = 1 (main, noG, noSch, noGSch, MYS, THA, PHL, BRN)", "logs_p2_s6_02/A_driver.log"),
                    ("S: models IDN split r = 2..5", "logs_p2_s6_02/S_status.txt"),
                    ("E: models IDN SES variants", "logs_p2_s6_02/E_status.txt"),
                    ("R: unblinding + 16 analysis runs (p2_s6_04, p2_s6_03 real)", "out/p2_s6_03/real/R_status.txt")]:
        fp = os.path.join(CODE, p)
        stamps, start = [], None
        method = "first and last dated line"
        if os.path.exists(fp):
            for line in open(fp):
                for d, t in dated.findall(line):
                    stamps.append(pd.Timestamp(d + " " + t))
                    if " START" in line and start is None:
                        start = pd.Timestamp(d + " " + t)
        if start is not None and stamps:
            stamps = [x for x in stamps if x >= start]
            method = "START line to last dated line (waiting time excluded)"
        if not stamps and p.startswith("logs_p2_s6_02/A_"):
            # A_driver.log is empty: first time stamp inside the job logs (date from file time) to last job-log write
            firsts, lasts = [], []
            for jl in glob.glob(os.path.join(CODE, "logs_p2_s6_02", "A_*.log")):
                if jl.endswith("A_driver.log"):
                    continue
                mt = pd.Timestamp(os.path.getmtime(jl), unit="s")
                lasts.append(mt)
                for line in open(jl):
                    m2 = re.match(r"^(\d{2}:\d{2}:\d{2}) ", line)
                    if m2:
                        firsts.append(pd.Timestamp(mt.strftime("%Y-%m-%d") + " " + m2.group(1)))
                        break
            if firsts and lasts:
                stamps = [min(firsts), max(lasts)]
                method = "first time stamp of the A_* job logs to last job-log write (file time)"
        rows.append({"driver": name, "source": p, "method": method, "first_utc": min(stamps) if stamps else pd.NaT,
                     "last_utc": max(stamps) if stamps else pd.NaT,
                     "wall_hours": ((max(stamps) - min(stamps)).total_seconds() / 3600.0) if stamps else np.nan})
    return pd.DataFrame(rows)


def bench(fn, reps=5):
    tsec = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        tsec.append(time.perf_counter() - t0)
    return float(np.median(tsec))


def inference_timing():
    d1 = os.path.join(BASE, "p2_s6_01", "IDN")
    od = os.path.join(BASE, "p2_s6_02", "IDN", "r1", "f0")
    F22 = pd.read_parquet(os.path.join(d1, "p2_features22_IDN.parquet")).drop(columns=["CNTSTUID"])
    F25 = pd.read_parquet(os.path.join(d1, "p2_features25_IDN.parquet")).drop(columns=["CNTSTUID"])
    st = json.load(open(os.path.join(od, "prep_state.json")))
    # prep_state.json was written with sort_keys=True: restore the column order of fit_prep (as p2_s6_03)
    st["nom"] = {c: st["nom"][c] for c in F22.columns if c in st["nom"]}
    st["num"] = [c for c in F22.columns if c in st["num"]]
    st["miss_ind"] = [c for c in F22.columns if c in st["miss_ind"]]
    X25, nm = apply_prep(F25, st)
    assert nm == open(os.path.join(od, "columns.txt")).read().split()
    X25 = X25.astype(np.float32)
    t0 = time.perf_counter()
    apply_prep(F25, st)
    prep_sec = time.perf_counter() - t0
    rows = []
    for dom in DOMAINS:
        bst = [lgb.Booster(model_file=os.path.join(od, "model_%s_pv1_k%d.txt" % (dom, k))) for k in range(4)]

        def f_m1():
            return m1_cum_to_class(np.column_stack([b.predict(X25, num_threads=1) for b in bst]))[0]
        P = f_m1()
        saved = np.load(os.path.join(od, "P25_%s_pv1.npy" % dom))
        maxdiff = float(np.abs(P - saved).max())
        s = bench(f_m1)
        rows.append({"model": "M1 (4 cumulative binary LightGBM boosters + rearrangement)", "domain": dom,
                     "country": "IDN", "repeat": 1, "fold": 0, "pv": 1, "n_2025": X25.shape[0],
                     "n_columns_design": X25.shape[1], "n_trees": int(sum(b.num_trees() for b in bst)),
                     "seconds_median_5": s, "ms_per_1000_students": 1000.0 * s / X25.shape[0] * 1000.0,
                     "threads": 1, "prep_sec_once": prep_sec, "max_abs_diff_vs_saved_P25": maxdiff,
                     "ensemble_seconds_all_folds_pvs": s * N_FOLDS * M_PV})
        log("inference %s: %.3f s for %d students; max |P - saved P25| %.2e" % (dom, s, X25.shape[0], maxdiff))
        assert maxdiff < 1e-5
    return pd.DataFrame(rows)


def complexity():
    rows = []
    for p in sorted(glob.glob(os.path.join(BASE, "p2_s6_02*", "*", "r*", "f*", "selected.json"))):
        rel = os.path.relpath(p, BASE).split(os.sep)
        variant = rel[0].replace("p2_s6_02", "").lstrip("_") or "main"
        s = json.load(open(p))
        for dom, v in s.items():
            cfg = v["config"]
            nt = int(sum(v["rounds"]))
            rows.append({"country": rel[1], "variant": variant, "repeat": int(rel[2][1:]), "fold": int(rel[3][1:]),
                         "domain": dom, "num_leaves": cfg["num_leaves"], "min_child_samples": cfg["min_child_samples"],
                         "feature_fraction": cfg["feature_fraction"], "trees_per_pv_4_boosters": nt,
                         "leaves_per_pv": nt * cfg["num_leaves"], "max_depth_bound": cfg["num_leaves"] - 1})
    C = pd.DataFrame(rows)
    S = C.groupby(["country", "variant", "domain"]).agg(
        fits=("fold", "size"), num_leaves_values=("num_leaves", lambda x: " ".join(str(v) for v in sorted(set(x)))),
        trees_per_pv_mean=("trees_per_pv_4_boosters", "mean"), trees_per_pv_min=("trees_per_pv_4_boosters", "min"),
        trees_per_pv_max=("trees_per_pv_4_boosters", "max"), leaves_per_pv_mean=("leaves_per_pv", "mean")).reset_index()
    return C, S


FLOPS_NOTE = ("FLOPS are not reported. M1 (the only model of P2) is a set of four cumulative binary gradient-boosted "
              "tree models per domain, PV and fold; inference is a sequence of threshold comparisons along root-to-leaf "
              "paths (at most num_leaves - 1 internal nodes per tree, num_leaves in {7, 15, 31}) plus additions of leaf "
              "values, so a floating-point operation count does not describe its cost. Tree and leaf counts "
              "(complexity_*.csv) and measured times (runtime_training_*.csv, runtime_analysis.csv, inference_timing.csv) "
              "are reported instead. One run holds 2 domains x 5 folds x 10 PVs x 4 boosters = 400 boosters. Training cost "
              "is dominated by tuning (12 configurations x inner folds x 4 binary models, as in P1). The cost of the 2025 "
              "evaluation (p2_s6_03) is dominated by repeating the estimators over 81 weight columns (full sample plus 80 "
              "Fay replicates), 10 PVs, 5 fold models, 200 link-error draws and 50 label draws of condition (d); it does not "
              "refit M1. A Pareto analysis of accuracy against cost is not reported for P2: every run uses the same model "
              "class, and the variants differ in feature sets fixed by the registration, not in a cost-accuracy choice.")


def setup_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import seaborn as sns
        sns.set_style("whitegrid")
        style = "seaborn " + sns.__version__
    except Exception as e:
        plt.style.use("default")
        style = "matplotlib fallback (%r)" % (e,)
    return plt, style


def forest(ax, labels, est, lo, hi, primary_idx, sep_after, margin, xlabel, title):
    y = np.arange(len(labels))[::-1]
    ax.axvspan(-margin, margin, color="#dfe9f5", zorder=0)
    for xv, ls in [(0.0, "-"), (-margin, "--"), (margin, "--")]:
        ax.axvline(xv, color="0.35", lw=0.9, ls=ls, zorder=1)
    for i in range(len(labels)):
        c = "#c44e52" if i == primary_idx else "#4c72b0"
        ax.errorbar(est[i], y[i], xerr=[[est[i] - lo[i]], [hi[i] - est[i]]], fmt="o", color=c, ms=4.5,
                    capsize=2.5, lw=1.2, zorder=3)
    if sep_after is not None:
        ax.axhline(y[sep_after] - 0.5, color="0.5", lw=0.8, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.set_title(title, fontsize=9.5)
    ax.tick_params(axis="x", labelsize=8)


def figures(SM):
    plt, style = setup_plot()
    log("plot style: %s" % style)
    os.makedirs(FIG_DIR, exist_ok=True)
    keys = [k for k, _, _ in RUNS]
    labels = [lab for _, lab, _ in RUNS]
    sep = [g for _, _, g in RUNS].index("REP") - 1
    rows = []
    # Figure 1: delta QWK
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.2), sharey=True)
    for ax, dom in zip(axes, DOMAINS):
        x = SM[SM.dom == dom].set_index("run").loc[keys]
        forest(ax, labels, x.dQWK.to_numpy(), x.d_lo90.to_numpy(), x.d_hi90.to_numpy(), 0, sep, MARGIN_QWK,
               "Delta QWK, 2025 minus out-of-fold 2022 (90% CI)", DOM_LABEL[dom])
        for k, lab in zip(keys, labels):
            rows.append({"figure": "rq1_dqwk_forest", "run": k, "label": lab, "domain": dom, "est": x.loc[k, "dQWK"],
                         "ci90_lo": x.loc[k, "d_lo90"], "ci90_hi": x.loc[k, "d_hi90"], "margin": MARGIN_QWK})
    fig.suptitle("RQ1: change in QWK from 2022 to 2025 (shaded band: equivalence margin +/-0.08; "
                 "red: primary analysis; dotted line separates descriptive replications)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(FIG_DIR, "fig_p2_s6_05_rq1_dqwk_forest.png"), dpi=300)
    plt.close(fig)
    # Figure 2: RQ2 conditions, IDN primary
    R2 = pd.read_csv(os.path.join(REAL, "rq2_IDN_main_r1.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, dom in zip(axes, DOMAINS):
        x = R2[R2.domain == dom].set_index("quantity").loc[[q for q, _ in COND]]
        forest(ax, [lab for _, lab in COND], 100 * x.est.to_numpy(), 100 * x.ci90_lo.to_numpy(),
               100 * x.ci90_hi.to_numpy(), 0, None, MARGIN_ERR_PP,
               "Error in the 2025 share below Level 2,\npredicted minus observed (pp, 90% CI)", DOM_LABEL[dom])
        for q, lab in COND:
            rows.append({"figure": "rq2_conditions", "run": "IDN_main_r1", "label": lab, "domain": dom,
                         "est": 100 * x.loc[q, "est"], "ci90_lo": 100 * x.loc[q, "ci90_lo"],
                         "ci90_hi": 100 * x.loc[q, "ci90_hi"], "ci95_lo": 100 * x.loc[q, "ci95_lo"],
                         "ci95_hi": 100 * x.loc[q, "ci95_hi"], "margin": MARGIN_ERR_PP})
    fig.suptitle("RQ2: error of the at-risk share in 2025 by adjustment condition, Indonesia primary analysis "
                 "(shaded band: margin +/-3 pp)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(FIG_DIR, "fig_p2_s6_05_rq2_conditions.png"), dpi=300)
    plt.close(fig)
    # Figure 3: RQ2 error (a), all runs
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.2), sharey=True)
    for ax, dom in zip(axes, DOMAINS):
        x = SM[SM.dom == dom].set_index("run").loc[keys]
        forest(ax, labels, 100 * x.e_a.to_numpy(), 100 * x.e_lo90.to_numpy(), 100 * x.e_hi90.to_numpy(), 0, sep,
               MARGIN_ERR_PP, "Error (a), predicted minus observed share below Level 2 (pp, 90% CI)", DOM_LABEL[dom])
        for k, lab in zip(keys, labels):
            rows.append({"figure": "rq2_error_runs", "run": k, "label": lab, "domain": dom, "est": 100 * x.loc[k, "e_a"],
                         "ci90_lo": 100 * x.loc[k, "e_lo90"], "ci90_hi": 100 * x.loc[k, "e_hi90"], "margin": MARGIN_ERR_PP})
    fig.suptitle("RQ2: error of the unadjusted model in all runs (shaded band: margin +/-3 pp; red: primary analysis; "
                 "dotted line separates descriptive replications)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(FIG_DIR, "fig_p2_s6_05_rq2_error_runs.png"), dpi=300)
    plt.close(fig)
    log("3 figures written to %s" % FIG_DIR)
    return pd.DataFrame(rows), style


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    log("p2_s6_05 VERSION_TAG %s" % VERSION_TAG)
    T, S, H, nfiles = versions_manifest()
    T.to_csv(os.path.join(OUT_DIR, "versions_manifest_long.csv"), index=False)
    S.to_csv(os.path.join(OUT_DIR, "versions_by_part.csv"))
    H.to_csv(os.path.join(OUT_DIR, "script_hashes_sha256.csv"), index=False)
    LV = live_versions()
    with open(os.path.join(OUT_DIR, "versions_environment_now.json"), "w") as fh:
        json.dump(LV, fh, indent=1)
    log("versions files read: %d; environment now: %s" % (nfiles, LV))
    log("versions by part:\n%s" % S.to_string())
    TR = training_rows()
    TR.to_csv(os.path.join(OUT_DIR, "runtime_training_jobs.csv"), index=False)
    TS = training_summary(TR)
    TS.to_csv(os.path.join(OUT_DIR, "runtime_training_summary.csv"), index=False)
    log("training jobs %d rows from %d timing files" % (len(TR), len(TR) // 2))
    log("training summary:\n%s" % TS.round(3).to_string(index=False))
    A = analysis_rows()
    A.to_csv(os.path.join(OUT_DIR, "runtime_analysis.csv"), index=False)
    log("analysis runtime (p2_s6_03 real):\n%s" % A.round(3).to_string(index=False))
    D = driver_walls()
    D.to_csv(os.path.join(OUT_DIR, "runtime_drivers.csv"), index=False)
    log("driver wall times:\n%s" % D.to_string(index=False))
    IT = inference_timing()
    IT.to_csv(os.path.join(OUT_DIR, "inference_timing.csv"), index=False)
    log("inference timing (single thread):\n%s" % IT.round(4).to_string(index=False))
    C, CS = complexity()
    C.to_csv(os.path.join(OUT_DIR, "complexity_by_fold.csv"), index=False)
    CS.to_csv(os.path.join(OUT_DIR, "complexity_summary.csv"), index=False)
    log("complexity:\n%s" % CS.round(1).to_string(index=False))
    with open(os.path.join(OUT_DIR, "flops_note.txt"), "w") as fh:
        fh.write(FLOPS_NOTE + "\n")
    SM = pd.read_csv(os.path.join(REAL, "summary_all_runs.csv"))
    missing = sorted(set(k for k, _, _ in RUNS) - set(SM.run))
    assert not missing, "runs missing in summary_all_runs.csv: %s" % missing
    assert len(SM) == 2 * len(RUNS)
    FD, style = figures(SM)
    FD.to_csv(os.path.join(OUT_DIR, "figure_data.csv"), index=False)
    with open(os.path.join(OUT_DIR, "versions.json"), "w") as fh:
        json.dump({"script": "p2_s6_05_runtime_versions_figures.py", "version_tag": VERSION_TAG,
                   "script_sha256": sha256_file(os.path.abspath(__file__)), "plot_style": style, **LV}, fh, indent=1)
    with open(os.path.join(OUT_DIR, "p2_s6_05_log.txt"), "w") as fh:
        fh.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
