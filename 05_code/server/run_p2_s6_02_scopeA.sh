#!/bin/bash
# P2 S6 part 2, scope A (D61): repeat 1 only.
# IDN primary (tuning of the timing run reused; predictions identical by construction),
# IDN D37 variants noG, noSch, noGSch, replication MYS THA PHL BRN. 6 jobs in parallel x 8 threads.
cd /home/jovyan/0_azm/PISA/code
L=logs_p2_s6_02
J=$L/jobs_scopeA.txt
: > $J
for f in 0 1 2 3 4; do echo "IDN noG $f" >> $J; done
for f in 0 1 2 3 4; do echo "IDN noSch $f" >> $J; done
for f in 0 1 2 3 4; do echo "IDN noGSch $f" >> $J; done
for c in THA PHL MYS BRN; do for f in 0 1 2 3 4; do echo "$c - $f" >> $J; done; done
for f in 0 1 2 3 4; do echo "IDN reuse $f" >> $J; done
run_one() {
  set -- $1
  c=$1; t=$2; f=$3
  if [ "$t" = "reuse" ]; then
    /opt/conda/bin/python p2_s6_02_m1_crossfit.py --country $c --repeat 1 --fold $f --threads 8 --reuse_tuning > $L/A_${c}_main_f$f.log 2>&1
  elif [ "$t" = "-" ]; then
    /opt/conda/bin/python p2_s6_02_m1_crossfit.py --country $c --repeat 1 --fold $f --threads 8 > $L/A_${c}_main_f$f.log 2>&1
  else
    /opt/conda/bin/python p2_s6_02_m1_crossfit.py --country $c --repeat 1 --fold $f --threads 8 --tag $t > $L/A_${c}_${t}_f$f.log 2>&1
  fi
  echo "$(date -u +%H:%M:%S) exit $? $c $t $f" >> $L/A_status.txt
}
export -f run_one
export L
: > $L/A_status.txt
cat $J | xargs -P 6 -I {} bash -c 'run_one "{}"'
for c in IDN MYS THA PHL BRN; do
  /opt/conda/bin/python p2_s6_02_m1_crossfit.py --summarize --country $c --repeat 1 > $L/A_${c}_main_summary.log 2>&1; echo "summary $c main exit $?" >> $L/A_status.txt
done
for t in noG noSch noGSch; do
  /opt/conda/bin/python p2_s6_02_m1_crossfit.py --summarize --country IDN --repeat 1 --tag $t > $L/A_IDN_${t}_summary.log 2>&1; echo "summary IDN $t exit $?" >> $L/A_status.txt
done
echo ALLDONE >> $L/A_status.txt
