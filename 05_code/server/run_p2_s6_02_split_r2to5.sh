#!/bin/bash
# P2 S6, split sensitivity (registered Part 5 Reliability (2)): IDN primary feature set, repeats r = 2..5.
# Registered code p2_s6_02_m1_crossfit.py unchanged (SHA-256 6b360ec2...), fold files hashed before registration.
# No 2025 label is read (workers read features only; summaries compute 2022 metrics only).
# 20 worker jobs, 6 in parallel x 8 threads; then one summary (2022 OOF metrics + manifest) per repeat.
cd /home/jovyan/0_azm/PISA/code
L=logs_p2_s6_02
J=$L/jobs_split.txt
: > $J
for r in 2 3 4 5; do for f in 0 1 2 3 4; do echo "$r $f" >> $J; done; done
echo "$(sha256sum p2_s6_02_m1_crossfit.py)" > $L/S_code_hash.txt
run_one() {
  set -- $1
  r=$1; f=$2
  /opt/conda/bin/python p2_s6_02_m1_crossfit.py --country IDN --repeat $r --fold $f --threads 8 > $L/S_IDN_main_r${r}_f$f.log 2>&1
  echo "$(date -u +%Y-%m-%d_%H:%M:%S) exit $? IDN r$r f$f" >> $L/S_status.txt
}
export -f run_one
export L
: > $L/S_status.txt
echo "$(date -u +%Y-%m-%d_%H:%M:%S) START" >> $L/S_status.txt
cat $J | xargs -P 6 -I {} bash -c 'run_one "{}"'
for r in 2 3 4 5; do
  /opt/conda/bin/python p2_s6_02_m1_crossfit.py --summarize --country IDN --repeat $r > $L/S_IDN_main_r${r}_summary.log 2>&1
  echo "$(date -u +%Y-%m-%d_%H:%M:%S) summary r$r exit $?" >> $L/S_status.txt
done
echo "$(date -u +%Y-%m-%d_%H:%M:%S) ALLDONE" >> $L/S_status.txt
