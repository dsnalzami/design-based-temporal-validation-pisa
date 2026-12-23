#!/bin/bash
# timing test: IDN r=1, 5 folds in parallel, PV1 only, 8 threads each
cd /home/jovyan/0_azm/PISA/code
for f in 0 1 2 3 4; do
  /opt/conda/bin/python p2_s6_02_m1_crossfit.py --country IDN --repeat 1 --fold $f --pvs 1 --threads 8 > logs_p2_s6_02/timing_IDN_r1_f$f.log 2>&1 &
done
wait
echo ALLDONE > logs_p2_s6_02/timing_done.txt
