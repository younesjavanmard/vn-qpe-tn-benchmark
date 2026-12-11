#!/bin/bash
# H8 (ring-segment geometry) with the reproducible chi=4 DMRG input: composite TDVP (presat) + system-only autocorrelation.
cd ~/Documents/repos/vn-qpe-tn-benchmark
export PYTHONPATH=src OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5 MKL_NUM_THREADS=5 PRINT_EVERY=50
L=results/revision/logs; PY=~/miniconda3/envs/qusim/bin/python
while pgrep -f hchain_scan.py >/dev/null; do sleep 30; done
$PY scripts/revision/autocorr_tdvp.py H8 64 0.05 30 > $L/H8_autocorr64.log 2>&1 &
$PY scripts/revision/run_tdvp.py H8 100 0.05 30 presat > $L/H8_chi100_presat.log 2>&1
wait
echo done > results/revision/queue_h8.out
