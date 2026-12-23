# s8_rev1_p2_local.py  (P2, S8 round 1, D84; version S8_REV1_LOCAL_V1, 2026-12-22)
# Post hoc, exploratory analyses computed only from stored registered outputs (no model
# refit, no new estimation on 2025 labels beyond arithmetic on stored estimates):
#  (1) persistence baseline: error of carrying the observed 2022 share below Level 2 forward
#      to 2025, e_pers = share_2022 - share_2025 = -(delta of prop_below_L2_obs), with the
#      95% interval of that stored delta (Rubin + Fay BRR per cycle, no link-error term);
#  (2) smallest equivalence margin: the smallest symmetric margin at which the registered
#      Holm-level interval of delta QWK (H1) and of e_a (H2) would lie inside the margin.
# Usage: python s8_rev1_p2_local.py <dir_with_real_csv> <output_dir>
# ASCII only.
import os
import sys
import pandas as pd

RUNS = ["IDN_main_r1", "MYS_main_r1", "THA_main_r1", "PHL_main_r1", "BRN_main_r1"]


def persistence(real_dir):
    rows = []
    for run in RUNS:
        sec = pd.read_csv(os.path.join(real_dir, "rq1_secondary_metrics_%s.csv" % run))
        h2 = pd.read_csv(os.path.join(real_dir, "rq2_h2_tost_%s.csv" % run))
        for dom in ["READ", "MATH"]:
            o = sec[(sec.domain == dom) & (sec.metric == "prop_below_L2_obs")].iloc[0]
            e = h2[h2.domain == dom].iloc[0]
            rows.append({
                "run": run, "domain": dom,
                "share22_pct": 100 * o.est22, "share25_pct": 100 * o.est25,
                "e_pers_pp": -100 * o.delta,
                "e_pers_ci95_lo": -100 * o.delta_ci95_hi, "e_pers_ci95_hi": -100 * o.delta_ci95_lo,
                "e_a_pp": 100 * e.est, "e_a_ci95_lo": 100 * e.ci95_lo, "e_a_ci95_hi": 100 * e.ci95_hi,
                "abs_pers_minus_abs_ea_pp": abs(100 * o.delta) - abs(100 * e.est),
            })
    return pd.DataFrame(rows)


def smallest_margin(real_dir):
    rows = []
    rq1 = pd.read_csv(os.path.join(real_dir, "rq1_IDN_main_r1.csv"))
    h2 = pd.read_csv(os.path.join(real_dir, "rq2_h2_tost_IDN_main_r1.csv"))
    for name, df, unit in [("H1_delta_QWK", rq1, 1.0), ("H2_e_a_pp", h2, 100.0)]:
        for _, r in df.iterrows():
            m = unit * max(abs(r.ci_holm_lo), abs(r.ci_holm_hi))
            rows.append({"hypothesis": name, "domain": r.domain, "holm_level": r.ci_holm_level,
                         "ci_holm_lo": unit * r.ci_holm_lo, "ci_holm_hi": unit * r.ci_holm_hi,
                         "smallest_margin": m, "registered_margin": unit * r.margin})
    return pd.DataFrame(rows)


def main(real_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    p = persistence(real_dir)
    s = smallest_margin(real_dir)
    p.to_csv(os.path.join(out_dir, "s8_rev1_persistence_baseline.csv"), index=False)
    s.to_csv(os.path.join(out_dir, "s8_rev1_smallest_margin.csv"), index=False)
    pd.set_option("display.width", 200)
    print(p.round(2).to_string(index=False))
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
