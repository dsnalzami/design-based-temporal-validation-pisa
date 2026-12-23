# s8_rev1_figures_p2.py  (P2, S8 review round 2; version S8_REV1_FIG_V1, 2026-12-23)
# Redraws, at the manuscript text width (5.4 in, 400 dpi, smallest text 7 pt in print):
#   fig02_rq1_dqwk_forest.png  (main Fig. 1)  change in QWK, all runs
#   fig04_shift_test.png       (main Fig. 2)  artificial shift test inside PISA 2022
#   fig03_rq2_conditions.png   (Fig. S2)      RQ2 error by condition, Indonesian primary run
#   fig05_rq2_error_runs.png   (Fig. S3)      unadjusted RQ2 error, all runs
# Changes against the S6/S8 versions: no embedded titles; the margin band is drawn only over the
# Indonesian rows; condition labels as in the main text. Values are read from registered tables only.
# Usage: python s8_rev1_figures_p2.py <figure_data.csv (s6_05)> <shift_test_summary_IDN.csv> <out_dir>
# ASCII only.
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 8, "savefig.dpi": 400, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "xtick.direction": "out", "ytick.direction": "out"})
DOM = {"READ": "Reading", "MATH": "Mathematics"}
FOCAL, OTHER, REP = "#B2182B", "#2166AC", "#6B6B6B"
SHORT = {"IDN_main_r1": "IDN primary (r = 1)", "IDN_noG_r1": "IDN no gender", "IDN_noSch_r1": "IDN no school features",
         "IDN_noGSch_r1": "IDN no gender or school", "IDN_main_r1_cut+1.96LE": "IDN cut scores +1.96 LE",
         "IDN_main_r1_cut-1.96LE": "IDN cut scores -1.96 LE", "IDN_main_r2": "IDN split r = 2", "IDN_main_r3": "IDN split r = 3",
         "IDN_main_r4": "IDN split r = 4", "IDN_main_r5": "IDN split r = 5", "IDN_sesHisced_r1": "IDN SES + HISCED",
         "IDN_escs_r1": "IDN published ESCS", "MYS_main_r1": "Malaysia", "THA_main_r1": "Thailand",
         "PHL_main_r1": "Philippines", "BRN_main_r1": "Brunei Darussalam"}
CONDS = ["a, no adjustment", "b, covariate weighting", "c, EM prior adjustment", "d, recalibration, 30% of schools"]


def forest(ax, labels, est, lo, hi, n_idn, margin, title, ms=3.5):
    n = len(labels)
    y = np.arange(n)[::-1].astype(float)
    top, bot = y[0] + 0.5, y[n_idn - 1] - 0.5
    ax.fill_betweenx([bot, top], -margin, margin, color="#E3ECF6", zorder=0, lw=0)
    for xv in (-margin, margin):
        ax.plot([xv, xv], [bot, top], color="0.45", lw=0.8, ls="--", zorder=1)
    ax.axvline(0, color="0.35", lw=0.8, zorder=1)
    for i in range(n):
        c = FOCAL if i == 0 else (OTHER if i < n_idn else REP)
        ax.errorbar(est[i], y[i], xerr=[[est[i] - lo[i]], [hi[i] - est[i]]], fmt="o" if i < n_idn else "s",
                    color=c, ms=ms, capsize=1.6, lw=0.9, zorder=3)
    if n_idn < n:
        ax.axhline(y[n_idn - 1] - 0.5, color="0.5", lw=0.7, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_title(title, loc="left")
    ax.margins(x=0.04)
    ax.set_ylim(y[-1] - 0.7, y[0] + 0.7)


def two_panel(sub, labels, n_idn, margin, xlabel, fname, size, xticks=None, ms=3.5):
    fig, axes = plt.subplots(1, 2, figsize=size, sharey=True)
    for ax, d in zip(axes, ["READ", "MATH"]):
        x = sub[sub.domain == d]
        forest(ax, labels, x.est.to_numpy(), x.ci90_lo.to_numpy(), x.ci90_hi.to_numpy(), n_idn, margin, DOM[d], ms)
        ax.set_xlabel(xlabel)
        if xticks is not None:
            ax.set_xticks(xticks[d])
    fig.subplots_adjust(wspace=0.08)
    fig.savefig(fname)
    plt.close(fig)


def shift_figure(path, fname):
    st = pd.read_csv(path)
    d = st[st.family == "school_resample_prior"].copy()
    conds = [("a", CONDS[0], "#4D4D4D", "o", "-"), ("b", CONDS[1], "#1F77B4", "s", "--"),
             ("c", CONDS[2], "#D55E00", "^", ":"), ("d", CONDS[3], "#009E73", "D", "-.")]
    off = {"a": -0.45, "b": -0.15, "c": 0.15, "d": 0.45}
    fig, axes = plt.subplots(1, 2, figsize=(5.3, 2.75), sharey=True)
    for ax, (dom, name, let) in zip(axes, [("READ", "Reading", "a"), ("MATH", "Mathematics", "b")]):
        x = d[d.domain == dom].sort_values("realised_shift_pp")
        ax.axhspan(-3, 3, color="#E8E8E8", zorder=0, lw=0)
        ax.axhline(0, color="#6B6B6B", lw=0.8, zorder=1)
        for k, lab, col, mk, ls in conds:
            ax.errorbar(x.realised_shift_pp + off[k], x["mean_err_pp_%s" % k], yerr=x["sd_err_pp_%s" % k],
                        color=col, marker=mk, ms=3.5, lw=1.0, ls=ls, capsize=0, elinewidth=0.7, label=lab, zorder=3)
        ax.text(0.0, 1.03, let, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
        ax.text(0.07, 1.03, name, transform=ax.transAxes, fontsize=9, va="bottom", ha="left")
        ax.set_xlabel("Realised shift (pp)")
        ax.set_xticks([-10, -5, 0, 5, 10])
        ax.margins(0.04)
    axes[0].set_ylabel("Error of estimated share (pp)")
    axes[1].tick_params(labelleft=False)
    axes[0].text(-11.5, -2.85, "+/-3 pp margin", fontsize=7, color="#6B6B6B", va="bottom")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), fontsize=8, handlelength=2.2)
    fig.subplots_adjust(wspace=0.06, bottom=0.36)
    fig.savefig(fname)
    plt.close(fig)


def main(fd_path, shift_path, out):
    os.makedirs(out, exist_ok=True)
    fd = pd.read_csv(fd_path)
    q = fd[fd.figure == "rq1_dqwk_forest"]
    runs = q[q.domain == "READ"].run.tolist()
    labels = [SHORT[r] for r in runs]
    n_idn = sum(r.startswith("IDN") for r in runs)
    two_panel(q, labels, n_idn, 0.08, "Change in QWK (90% CI)", os.path.join(out, "fig02_rq1_dqwk_forest.png"),
              (5.2, 2.85), {"READ": [-0.1, -0.05, 0, 0.05], "MATH": [-0.15, -0.1, -0.05, 0, 0.05]}, ms=3)
    c = fd[fd.figure == "rq2_conditions"]
    two_panel(c, CONDS, 4, 3.0, "Error, pp (90% CI)", os.path.join(out, "fig03_rq2_conditions.png"),
              (4.75, 1.9), {"READ": [-20, -10, 0], "MATH": [-20, -10, 0]})
    e = fd[fd.figure == "rq2_error_runs"]
    two_panel(e, labels, n_idn, 3.0, "Error, pp (90% CI)", os.path.join(out, "fig05_rq2_error_runs.png"), (5.2, 3.5))
    shift_figure(shift_path, os.path.join(out, "fig04_shift_test.png"))
    print("4 figures written to", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
