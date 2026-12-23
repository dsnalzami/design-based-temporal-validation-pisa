#!/bin/bash
# P2 S8 round 1 (D84), post hoc exploratory server analyses. Usage: setsid nohup bash run_s8_rev1_p2.sh &
set -u
cd /home/jovyan/0_azm/PISA/code
L=logs_p2_s8_rev1
mkdir -p $L
: > $L/status.txt
echo "$(date -u +%Y-%m-%d_%H:%M:%S) START" >> $L/status.txt
sha256sum s8_rev1_p2_server.py p2_s6_03_rq1_rq2.py >> $L/status.txt
run_one() {
  set -- $1
  p=$1; d=$2
  OPENBLAS_NUM_THREADS=6 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 /opt/conda/bin/python s8_rev1_p2_server.py --part $p --domain $d > $L/${p}_${d}.log 2>&1
  echo "$(date -u +%Y-%m-%d_%H:%M:%S) exit $? $p $d" >> $L/status.txt
}
export -f run_one
export L
printf "A READ\nA MATH\nC READ\nC MATH\nD READ\nD MATH\nB READ\nB MATH\nE READ\n" | xargs -P 9 -I {} bash -c 'run_one "{}"'
echo "$(date -u +%Y-%m-%d_%H:%M:%S) ALLDONE" >> $L/status.txt
