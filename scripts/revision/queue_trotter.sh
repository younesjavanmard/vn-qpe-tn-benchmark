#!/bin/bash
cd "$(dirname "$0")"
export PYTHONPATH=$HOME/Documents/repos/vn-qpe-tn-benchmark/src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY=$HOME/miniconda3/envs/qusim/bin/python; LOG=../../results/revision/logs
for dt in 0.05 0.1 0.2; do $PY -u trotter_circuit.py heisenberg $dt 1 10 > $LOG/trot_heis_$dt.log 2>&1; done
for dt in 0.05 0.1 0.2; do $PY -u trotter_circuit.py heisenberg $dt 2 10 > $LOG/trot_heis_${dt}_o2.log 2>&1; done
$PY -u trotter_circuit.py pyridine 0.05 1 30 > $LOG/trot_pyr_0.05.log 2>&1
$PY -u trotter_circuit.py H8 0.05 1 30 > $LOG/trot_H8_0.05.log 2>&1
$PY -u trotter_circuit.py pyridine 0.05 2 30 > $LOG/trot_pyr_0.05_o2.log 2>&1
$PY -u trotter_circuit.py H8 0.05 2 30 > $LOG/trot_H8_0.05_o2.log 2>&1
echo TROTTER_DONE
