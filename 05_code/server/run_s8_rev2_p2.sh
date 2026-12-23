#!/bin/bash
# P2 S8 review round 2 (D85), post hoc exploratory server analyses. Usage: setsid nohup bash run_s8_rev2_p2.sh &
set -u
cd /home/jovyan/0_azm/PISA/code
L=logs_p2_s8_rev2
mkdir -p $L
: > $L/status.txt
echo "$(date -u +%Y-%m-%d_%H:%M:%S) START" >> $L/status.txt
sha256sum s8_rev2_p2_server.py s8_rev1_p2_server.py p2_s6_03_rq1_rq2.py >> $L/status.txt
run_one() {
  set -- $1
  p=$1; c=$2; d=$3
  OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /opt/conda/bin/python s8_rev2_p2_server.py --part $p --country $c --domain $d > $L/${p}_${c}_${d}.log 2>&1
  echo "$(date -u +%Y-%m-%d_%H:%M:%S) exit $? $p $c $d" >> $L/status.txt
}
export -f run_one
export L
printf "F IDN READ\nF IDN MATH\nG MYS READ\nG MYS MATH\nG THA READ\nG THA MATH\nG PHL READ\nG PHL MATH\nG BRN READ\nG BRN MATH\n" | xargs -P 10 -I {} bash -c 'run_one "{}"'
echo "$(date -u +%Y-%m-%d_%H:%M:%S) ALLDONE" >> $L/status.txt
