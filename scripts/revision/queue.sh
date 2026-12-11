#!/bin/bash
# overnight queue: two lanes of 8 threads each
cd "$(dirname "$0")"
export PYTHONPATH=$HOME/Documents/repos/vn-qpe-tn-benchmark/src OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
PY=$HOME/miniconda3/envs/qusim/bin/python
LOG=../../results/revision/logs; mkdir -p $LOG
lane_a() {
  $PY -u run_tdvp.py heisenberg 64 0.05 10 presat  > $LOG/heis_chi64_presat.log 2>&1
  $PY -u run_tdvp.py heisenberg 256 0.05 10 presat > $LOG/heis_chi256_presat.log 2>&1
}
lane_b() {
  export CHI_IN=j1j2_L40_J0.3=4
  $PY -u run_tdvp.py j1j2_L40_J0.3 128 0.05 10   > $LOG/j1j2_L40_chi128.log 2>&1
  $PY -u chain_reference.py j1j2_L40_J0.3 256    > $LOG/j1j2_L40_ref.log 2>&1
}
lane_a & lane_b & wait
echo QUEUE_DONE
