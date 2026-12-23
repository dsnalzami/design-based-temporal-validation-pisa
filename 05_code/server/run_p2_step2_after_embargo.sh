#!/bin/bash
# P2 S6 step 2. RUN ONLY after the authors report OSF status "Embargoed" (D33, session rule).
# Usage: setsid nohup bash run_p2_step2_after_embargo.sh <osf_id> "<reported time WIB>" &
#   1. Unblinding: p2_s6_04_extract_pv25.py (records open time UTC/WIB, OSF id and status, hashes).
#   2. Waits until the split (S) and SES (E) training drivers have finished.
#   3. RQ1/RQ2 analysis (p2_s6_03 mode real), 6 jobs in parallel x 8 BLAS threads, primary first:
#      IDN main r1 (primary); IDN noG, noSch, noGSch (D37); MYS, THA, PHL, BRN (replication);
#      IDN main r1 with cut shifts +1.96 and -1.96 LE; IDN main r2..r5 (split sensitivity);
#      IDN sesHisced and escs r1 (SES sensitivity).
set -u
OSF_ID="$1"
REPORTED="$2"
cd /home/jovyan/0_azm/PISA/code
L=logs_p2_s6_03
mkdir -p $L
: > $L/R_status.txt
echo "$(date -u +%Y-%m-%d_%H:%M:%S) START osf_id=$OSF_ID reported=$REPORTED" >> $L/R_status.txt
sha256sum p2_s6_03_rq1_rq2.py p2_s6_04_extract_pv25.py >> $L/R_status.txt
/opt/conda/bin/python p2_s6_04_extract_pv25.py --osf_id "$OSF_ID" --osf_status Embargoed --reported "$REPORTED" > $L/R_unblind.log 2>&1
rc=$?
echo "$(date -u +%Y-%m-%d_%H:%M:%S) unblinding exit $rc" >> $L/R_status.txt
if [ $rc -ne 0 ]; then echo "ABORTED" >> $L/R_status.txt; exit 1; fi
until grep -q ALLDONE logs_p2_s6_02/S_status.txt 2>/dev/null && grep -q ALLDONE logs_p2_s6_02/E_status.txt 2>/dev/null; do sleep 60; done
echo "$(date -u +%Y-%m-%d_%H:%M:%S) training drivers done; analysis starts" >> $L/R_status.txt
J=$L/jobs_real.txt
cat > $J <<EOF
IDN main 1 0
IDN noG 1 0
IDN noSch 1 0
IDN noGSch 1 0
MYS main 1 0
THA main 1 0
PHL main 1 0
BRN main 1 0
IDN main 1 1.96
IDN main 1 -1.96
IDN main 2 0
IDN main 3 0
IDN main 4 0
IDN main 5 0
IDN sesHisced 1 0
IDN escs 1 0
EOF
run_one() {
  set -- $1
  c=$1; t=$2; r=$3; s=$4
  extra=""
  tg=""
  if [ "$t" != "main" ]; then tg="--tag $t"; fi
  if [ "$t" = "sesHisced" ] || [ "$t" = "escs" ]; then extra="--in01 /home/jovyan/0_azm/PISA/code/out/p2_s6_01_ses/$t"; fi
  OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 /opt/conda/bin/python p2_s6_03_rq1_rq2.py --mode real --country $c $tg --repeat $r --cut_shift_le $s $extra \
    > $L/R_${c}_${t}_r${r}_cut${s}.log 2>&1
  echo "$(date -u +%Y-%m-%d_%H:%M:%S) exit $? $c $t r$r cut$s" >> $L/R_status.txt
}
export -f run_one
export L
cat $J | xargs -P 6 -I {} bash -c 'run_one "{}"'
echo "$(date -u +%Y-%m-%d_%H:%M:%S) ALLDONE" >> $L/R_status.txt
