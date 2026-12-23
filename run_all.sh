#!/usr/bin/env bash
# run_all.sh: runs every analysis step of the study in order.
#
#   bash run_all.sh local          recompute the pooled estimates and tests, the post hoc tables that are
#                                  computed from stored results, and the figures, from 06_results/tables
#                                  (about a minute, any machine)
#   bash run_all.sh server         rerun the full pipeline from the PISA 2022 and PISA 2025 public-use files
#                                  (written for a 56-core Linux server; many core-hours)
#   bash run_all.sh all            both, server first
#
# Environment variables
#   PISA_ROOT  working root for the server stage (default: $PWD/work). Put the OECD public-use files in
#              $PISA_ROOT/PISA: CY08MSP_STU_QQQ.SAV and CY08MSP_SCH_QQQ.SAV (PISA 2022), and
#              CY09_MS_STU_PUF.zip and CY09_MS_SCH_PUF.zip (PISA 2025).
#   PYTHON     Python interpreter (default: python3)
#   OUT        output folder of the local stage (default: $PWD/regenerated)
#
# The scripts in 05_code/server are the exact versions that produced the results. They contain the
# absolute paths of the analysis server (/home/jovyan/0_azm/PISA). The server stage copies them to
# $PISA_ROOT/code and replaces those paths there; the files in 05_code are not changed.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PYTHON="${PYTHON:-python3}"
PISA_ROOT="${PISA_ROOT:-$PWD/work}"
OUT="${OUT:-$PWD/regenerated}"

local_stage() {
  TAB="$HERE/06_results/tables"
  REAL="$TAB/s6_03/p2_s6_03/real"
  mkdir -p "$OUT/tables" "$OUT/figures"
  cd "$HERE/05_code"
  # Pooled estimates, intervals and TOST/Holm decisions of RQ1 and RQ2 for all 16 registered runs,
  # recomputed from the stored metric values per PV and replicate weight and compared with the stored tables.
  "$PYTHON" recompute_pooled_p2.py "$REAL" "$OUT/tables/recompute_check.csv"
  # Post hoc: persistence baseline and smallest equivalence margin.
  "$PYTHON" s8_rev1_p2_local.py "$REAL" "$OUT/tables/s8_rev1_local"
  # Figures 1 and 2 and Figures S2 and S3 of the article (Figure S1 is figures/fig01_protocol.mmd, drawn with mermaid-cli).
  "$PYTHON" s8_rev1_figures_p2.py "$TAB/s6_05/figure_data.csv" \
    "$TAB/s6_03/p2_s6_03/shift_test/shift_test_summary_IDN.csv" "$OUT/figures"
  echo "local stage done: $OUT"
}

server_stage() {
  mkdir -p "$PISA_ROOT/code"
  cp "$HERE"/05_code/server/* "$PISA_ROOT/code/"
  cd "$PISA_ROOT/code"
  PYBIN="$(command -v "$PYTHON")"
  sed -i -e "s#/home/jovyan/0_azm/PISA#$PISA_ROOT#g" \
         -e "s#/opt/conda/bin/python#$PYBIN#g" ./*.py ./*.sh
  mkdir -p logs_all logs_p2_s6_02 logs_p2_s6_03
  run() { echo "[$(date -u)] $*"; "$@" > "logs_all/$(echo "$*" | tr ' /' '__' | cut -c1-80).log" 2>&1; }

  # S5: extraction (2022 as in the companion study; 2025 without plausible values), audit, precision
  run "$PYBIN" s5_00_extract_2022.py
  run "$PYBIN" s5_02_p2_extract_2025_nopv.py
  run "$PYBIN" s5_03_p2_feature_audit.py
  run "$PYBIN" s5_04_p2_precision_2022.py
  run "$PYBIN" s5_04b_p2_precision_crossfit.py
  # S6 part 1: features, labels 2022, hashed school folds for the five systems
  run "$PYBIN" p2_s6_01_features_folds.py
  # S6 part 2: cross-fitted models. Timing run first (its tuning is reused for Indonesia), then repeat 1
  # for all systems and variants, repeats 2 to 5 for Indonesia, and the SES variants.
  bash run_p2_s6_02_timing.sh
  bash run_p2_s6_02_scopeA.sh
  bash run_p2_s6_02_split_r2to5.sh
  bash run_p2_s6_02b_ses.sh
  # S6 part 3, before the 2025 plausible values are read: checks with known answers and artificial shift test
  for m in fake_identity fake_insample shift_test; do run "$PYBIN" p2_s6_03_rq1_rq2.py --mode "$m" --country IDN; done
  # Unblinding (extracts the 2025 plausible values) and the 16 registered RQ1/RQ2 runs
  bash run_p2_step2_after_embargo.sh "${OSF_ID:-reproduction}" "$(date -u '+%Y-%m-%d %H:%M UTC')"
  # Runtime, versions and S6 figures
  run "$PYBIN" p2_s6_05_runtime_versions_figures.py
  # Post hoc analyses
  bash run_s8_rev1_p2.sh
  bash run_s8_rev2_p2.sh
  run "$PYBIN" run_s8_rev2_fakeid_v3.py
  echo "server stage done: outputs in $PISA_ROOT/code/out/p2_<step> (see README for the mapping to 06_results/tables)"
}

case "${1:-local}" in
  local)  local_stage ;;
  server) server_stage ;;
  all)    server_stage; local_stage ;;
  *) echo "usage: bash run_all.sh [local|server|all]"; exit 1 ;;
esac
