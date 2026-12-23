# s8_rev2_p2_server.py
# VERSION_TAG: P2_S8_REV2_SERVER_V1 (2026-12-23)
# Project pisa_idn_xai, P2 (p2_crosscycle), stage S8, review round 2, decision D85. POST HOC, EXPLORATORY.
# Imports the registered module p2_s6_03_rq1_rq2.py (unchanged) and s8_rev1_p2_server.py (round 1).
# Parts:
#   F  artificial shift test inside PISA 2022 Indonesia (same source/target split, families, seeds and
#      resamples as the registered check) with the prior-shift variants of round 1: registered five-class
#      EM, binary EM on P(risk), EM after bias-corrected temperature scaling (BCTS) fitted on the source
#      OOF predictions, BBSE binary and five-class with weights clipped at zero. Uses 2022 data only.
#      Check: the unadjusted error a and the registered EM error c reproduce shift_test_raw_IDN.csv.
#   G  ordinal agreement diagnostics of round 1 (part D: QWK with 2025 reweighted to the 2022 class
#      distribution, ordinal C-index, fold-pooling variants) for each replication system (MYS, THA, PHL,
#      BRN), main model r = 1; registered QWK reproduced before anything new is computed.
# Run: OPENBLAS_NUM_THREADS=4 /opt/conda/bin/python s8_rev2_p2_server.py --part F --domain READ
#      OPENBLAS_NUM_THREADS=4 /opt/conda/bin/python s8_rev2_p2_server.py --part G --country MYS --domain READ
import os
import sys
import json
import time
import argparse
import platform
import numpy as np
import pandas as pd
import scipy

CODE = "/home/jovyan/0_azm/PISA/code"
sys.path.insert(0, CODE)
import p2_s6_03_rq1_rq2 as B  # noqa: E402
import s8_rev1_p2_server as S  # noqa: E402

OUT = os.path.join(CODE, "out", "p2_s8_rev2")
VERSION_TAG = "P2_S8_REV2_SERVER_V1"
RAW_SHIFT = os.path.join(CODE, "out", "p2_s6_03", "shift_test", "shift_test_raw_IDN.csv")
M, K = B.M_PV, B.N_CLASS
RK = B.RISK_MAX_CLASS + 1


def log(msg):
    B.log(msg)


# ---------------- part F ----------------
def source_state(ctx, dom, A):
    """Per PV: source priors, BCTS parameters, BBSE confusion matrices, all from source schools A
    (OOF predictions, labels, final weight)."""
    yA, PA = ctx["y22"][dom][:, A], ctx["P22"][dom][:, A]
    wA = ctx["W22"][A, 0]
    st = []
    for m in range(M):
        P = PA[m]
        y = yA[m].astype(int)
        r = B.risk_prob(P)
        ptr_ii = (wA @ P) / wA.sum()
        rb = float((wA @ r) / wA.sum())
        T, b, ok = S.bcts_fit(np.log(np.clip(P, 1e-12, 1.0)), y, wA)
        Pc = S.softmax(np.log(np.clip(P, 1e-12, 1.0)) / T + b)
        ptr_bcts = (wA @ Pc) / wA.sum()
        oh = np.eye(K)
        C5 = (oh[P.argmax(axis=1)] * wA[:, None]).T @ oh[y] / wA.sum()
        yh2 = 1 - (r >= 0.5).astype(int)
        y2 = 1 - (y <= B.RISK_MAX_CLASS).astype(int)
        C2 = (np.eye(2)[yh2] * wA[:, None]).T @ np.eye(2)[y2] / wA.sum()
        st.append({"ptr_ii": ptr_ii, "ptr_bin": np.array([rb, 1 - rb]), "T": T, "b": b, "bcts_ok": ok,
                   "ptr_bcts": ptr_bcts, "C5": C5, "ps5": C5.sum(axis=0), "C2": C2, "ps2": C2.sum(axis=0)})
    return st


def eval_target(ctx, dom, st, tid, WT):
    yT, PT = ctx["y22"][dom][:, tid], ctx["P22"][dom][:, tid]
    keys = ["truth", "a", "c", "cbin", "cbcts", "bbse2", "bbse5_clip", "nc_c", "nc_cbcts"]
    res = {k: [] for k in keys}
    for m in range(M):
        w = WT[m]
        W1 = w[:, None]
        P = PT[m]
        s = st[m]
        o = (yT[m] <= B.RISK_MAX_CLASS).astype(float)
        truth = float((o * w).sum() / w.sum())
        r = B.risk_prob(P)
        res["truth"].append(truth)
        res["a"].append(float((r * w).sum() / w.sum()) - truth)
        q, conv, _, _, _ = B.em_prior(P, W1, s["ptr_ii"][None, :])
        res["c"].append(float(q[0, :RK].sum()) - truth)
        res["nc_c"].append(float(not conv[0]))
        qb, _, _, _, _ = B.em_prior(np.column_stack([r, 1 - r]), W1, s["ptr_bin"][None, :])
        res["cbin"].append(float(qb[0, 0]) - truth)
        Pc = S.softmax(np.log(np.clip(P, 1e-12, 1.0)) / s["T"] + s["b"])
        qc, convc, _, _, _ = B.em_prior(Pc, W1, s["ptr_bcts"][None, :])
        res["cbcts"].append(float(qc[0, :RK].sum()) - truth)
        res["nc_cbcts"].append(float(not convc[0]))
        mu5 = (np.eye(K)[P.argmax(axis=1)] * w[:, None]).sum(axis=0) / w.sum()
        mu2 = (np.eye(2)[1 - (r >= 0.5).astype(int)] * w[:, None]).sum(axis=0) / w.sum()
        _, q5c = S.bbse(s["C5"], mu5, s["ps5"])
        q2, _ = S.bbse(s["C2"], mu2, s["ps2"])
        res["bbse5_clip"].append(float(q5c[:RK].sum()) - truth)
        res["bbse2"].append(float(q2[0]) - truth)
    return {k: float(np.mean(v)) for k, v in res.items()}


def part_F(ctx, dom):
    t0 = time.time()
    Amask = B.label_split(ctx["sch22"], ctx["strata22"], B.SHIFT_SEED, share_tenths=5)
    A = np.where(Amask)[0]
    Bt = np.where(~Amask)[0]
    w0 = ctx["W22"][:, 0]
    sch, strata = ctx["sch22"], ctx["strata22"]
    st = source_state(ctx, dom, A)
    log("F %s source state done; BCTS T per PV %s" % (dom, np.round([s["T"] for s in st], 3).tolist()))
    rows = []
    yB = ctx["y22"][dom][:, Bt]
    riskB = (yB <= B.RISK_MAX_CLASS).astype(float)
    base = float(np.mean(B.colmean(riskB.T, np.repeat(w0[Bt][:, None], M, axis=1))))
    sB = sch[Bt]
    us = np.unique(sB)
    qs = np.array([np.mean([np.sum(w0[Bt][sB == s] * riskB[m][sB == s]) / np.sum(w0[Bt][sB == s]) for m in range(M)]) for s in us])
    wsum = np.array([w0[Bt][sB == s].sum() for s in us])
    members = {s: Bt[sB == s] for s in us}
    for dlt in B.SHIFT_DELTAS:
        lam = B.school_tilt_lambda(qs, wsum, base + dlt)
        if not np.isfinite(lam):
            continue
        z = lam * (qs - qs.mean())
        pi = np.exp(z - z.max())
        pi /= pi.sum()
        for k in range(B.SHIFT_K):
            rng = np.random.default_rng(10000 + k)
            draw = rng.choice(len(us), size=len(us), replace=True, p=pi)
            tid = np.concatenate([members[us[j]] for j in draw])
            WT = np.repeat(w0[tid][None, :], M, axis=0)
            r = eval_target(ctx, dom, st, tid, WT)
            rows.append({"domain": dom, "family": "school_resample_prior", "param": dlt, "k": k,
                         "realised_shift": r["truth"] - base, **r})
    for dlt in B.LABEL_DELTAS:
        WT = np.zeros((M, len(Bt)))
        for m in range(M):
            p0 = float(np.sum(w0[Bt] * riskB[m]) / np.sum(w0[Bt]))
            p1 = p0 + dlt
            kap = p1 * (1 - p0) / (p0 * (1 - p1))
            WT[m] = w0[Bt] * np.where(riskB[m] == 1, kap, 1.0)
        r = eval_target(ctx, dom, st, Bt, WT)
        rows.append({"domain": dom, "family": "label_shift", "param": dlt, "k": 0, "realised_shift": r["truth"] - base, **r})
    ses = ctx["ses22"][Bt]
    zs = np.where(np.isnan(ses), 0.0, (ses - np.nanmean(ses)) / np.nanstd(ses))
    for gam in B.COV_GAMMAS:
        WT = np.repeat((w0[Bt] * np.exp(gam * zs))[None, :], M, axis=0)
        r = eval_target(ctx, dom, st, Bt, WT)
        rows.append({"domain": dom, "family": "covariate_shift_ses", "param": gam, "k": 0, "realised_shift": r["truth"] - base, **r})
    T = pd.DataFrame(rows)
    reg = pd.read_csv(RAW_SHIFT)
    reg = reg[reg.domain == dom]
    mg = T.merge(reg[["family", "param", "k", "a", "c"]], on=["family", "param", "k"], suffixes=("", "_reg"), validate="one_to_one")
    assert len(mg) == len(T), "row mismatch with the registered shift test"
    da, dc = float((mg.a - mg.a_reg).abs().max()), float((mg.c - mg.c_reg).abs().max())
    log("F %s check: max |a - registered a| = %.2e, max |c - registered c| = %.2e (%d rows)" % (dom, da, dc, len(mg)))
    assert da < 1e-10 and dc < 1e-8
    T.to_csv(os.path.join(OUT, "shift_variants_raw_%s.csv" % dom), index=False)
    agg = []
    for (fam, prm), g in T.groupby(["family", "param"]):
        row = {"domain": dom, "family": fam, "param": prm, "n_rep": len(g), "realised_shift_pp": 100 * g.realised_shift.mean(),
               "share_nonconv_c": g.nc_c.mean(), "share_nonconv_cbcts": g.nc_cbcts.mean()}
        for k in ["a", "c", "cbin", "cbcts", "bbse2", "bbse5_clip"]:
            row["mean_err_pp_" + k] = 100 * g[k].mean()
            row["sd_err_pp_" + k] = 100 * g[k].std(ddof=1) if len(g) > 1 else np.nan
        agg.append(row)
    TA = pd.DataFrame(agg)
    log("F %s done (%.0f s)" % (dom, time.time() - t0))
    return TA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["F", "G"])
    ap.add_argument("--domain", default="READ", choices=B.DOMAINS)
    ap.add_argument("--country", default="IDN")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    S.OUT = OUT    # round-1 helpers write their value files here, never into the round-1 folder
    versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "scipy": scipy.__version__, "script": "s8_rev2_p2_server.py", "version_tag": VERSION_TAG,
                "script_sha256": B.sha256_file(os.path.abspath(__file__)),
                "registered_module_sha256": B.sha256_file(B.__file__), "round1_module_sha256": B.sha256_file(S.__file__),
                "args": vars(args), "start_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
                "role": "post hoc, exploratory (D85)"}
    log("versions %s" % versions)
    if args.part == "F":
        assert args.country == "IDN"
        ctx = B.load_ctx("IDN", "", 1, "fake_identity")    # 2022 data only; no 2025 plausible value is opened
        T = part_F(ctx, args.domain)
        sfx = "F_%s" % args.domain
    else:
        ctx = B.load_ctx(args.country, "", 1, "real")
        ctx["shift"] = 0.0
        z = dict(np.load(os.path.join(CODE, "out", "p2_s6_03", "real", "thetas_%s_main_r1.npz" % args.country)))
        T = S.part_D(ctx, args.domain, z)
        T.insert(0, "country", args.country)
        src = os.path.join(OUT, "values_D_%s.npz" % args.domain)
        if os.path.exists(src):
            os.replace(src, os.path.join(OUT, "values_G_%s_%s.npz" % (args.country, args.domain)))
        sfx = "G_%s_%s" % (args.country, args.domain)
    T.insert(0, "role", "post_hoc_exploratory")
    T.to_csv(os.path.join(OUT, "s8_rev2_%s.csv" % sfx), index=False)
    log("RESULT %s:\n%s" % (sfx, T.round(4).to_string(index=False)))
    versions["end_utc"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    with open(os.path.join(OUT, "versions_%s.json" % sfx), "w") as fh:
        json.dump(versions, fh, indent=1, default=str)
    with open(os.path.join(OUT, "log_%s.txt" % sfx), "w") as fh:
        fh.write("\n".join(B.LINES) + "\n")
    log("done")


if __name__ == "__main__":
    main()
