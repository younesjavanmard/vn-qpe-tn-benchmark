#!/bin/bash
cd "$(dirname "$0")"
export PYTHONPATH=$HOME/Documents/repos/vn-qpe-tn-benchmark/src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY=$HOME/miniconda3/envs/qusim/bin/python; LOG=../../results/revision/logs
for dt in 0.025 0.0125; do $PY -u trotter_circuit.py heisenberg $dt 2 10 > $LOG/trot_heis_${dt}_o2.log 2>&1; done
for dt in 0.025 0.01; do $PY -u trotter_circuit.py heisenberg $dt 1 10 > $LOG/trot_heis_${dt}.log 2>&1; done
$PY -u trotter_circuit.py heisenberg 0.00625 2 10 > $LOG/trot_heis_0.00625_o2.log 2>&1
echo TROTTER_HEIS_DONE
