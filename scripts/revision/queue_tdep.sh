#!/bin/bash
cd ~/Documents/repos/vn-qpe-tn-benchmark
export PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
while pgrep -f hchain_scan.py >/dev/null; do sleep 30; done
~/miniconda3/envs/qusim/bin/python scripts/revision/hchain_tdep.py > results/revision/logs/hchain_tdep.log 2>&1
