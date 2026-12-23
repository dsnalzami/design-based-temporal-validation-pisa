#!/bin/bash
# P2 S6, registered SES sensitivity (Part 5 Reliability (4)), Indonesia, repeat 1.
# Waits until the split-sensitivity driver (run_p2_s6_02_split_r2to5.sh) has finished, then:
#   1. p2_s6_01b_ses_variants.py builds the feature files of the variants sesHisced and escs;
#   2. 10 worker jobs (2 variants x 5 folds) with p2_s6_02b_m1_crossfit_ses.py, 6 in parallel x 8 threads;
#   3. one summary (2022 OOF metrics + manifest) per variant.
# No 2025 label is read.
cd /home/jovyan/0_azm/PISA/code
L=logs_p2_s6_02
: > $L/E_status.txt
echo "$(date -u +%Y-%m-%d_%H:%M:%S) WAITING for split driver" >> $L/E_status.txt
until grep -q ALLDONE $L/S_status.txt 2>/dev/null; do sleep 60; done
echo "$(date -u +%Y-%m-%d_%H:%M:%S) START" >> $L/E_status.txt
sha256sum p2_s6_01b_ses_variants.py p2_s6_02b_m1_crossfit_ses.py >> $L/E_status.txt
/opt/conda/bin/python p2_s6_01b_ses_variants.py > $L/E_p2_s6_01b.log 2>&1
rc=$?
echo "$(date -u +%Y-%m-%d_%H:%M:%S) p2_s6_01b exit $rc" >> $L/E_status.txt
if [ $rc -ne 0 ]; then echo "ABORTED" >> $L/E_status.txt; exit 1; fi
J=$L/jobs_ses.txt
: > $J
for v in sesHisced escs; do for f in 0 1 2 3 4; do echo "$v $f" >> $J; done; done
run_one() {
  set -- $1
  v=$1; f=$2
  /opt/conda/bin/python p2_s6_02b_m1_crossfit_ses.py --country IDN --repeat 1 --fold $f --threads 8 --tag $v \
    --in_dir /home/jovyan/0_azm/PISA/code/out/p2_s6_01_ses/$v > $L/E_IDN_${v}_f$f.log 2>&1
  echo "$(date -u +%Y-%m-%d_%H:%M:%S) exit $? IDN $v f$f" >> $L/E_status.txt
}
export -f run_one
export L
cat $J | xargs -P 6 -I {} bash -c 'run_one "{}"'
for v in sesHisced escs; do
  /opt/conda/bin/python p2_s6_02b_m1_crossfit_ses.py --summarize --country IDN --repeat 1 --tag $v \
    --in_dir /home/jovyan/0_azm/PISA/code/out/p2_s6_01_ses/$v > $L/E_IDN_${v}_summary.log 2>&1
  echo "$(date -u +%Y-%m-%d_%H:%M:%S) summary $v exit $?" >> $L/E_status.txt
done
echo "$(date -u +%Y-%m-%d_%H:%M:%S) ALLDONE" >> $L/E_status.txt
