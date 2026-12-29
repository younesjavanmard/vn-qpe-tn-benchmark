#!/bin/bash
# Pointer readout of every stored autocorrelation function, then all figures of Sec. V and the time-resolved stacks.
# usage: bash make_all.sh [JOBS]      (figures -> ../../figures/large; needs only the data in results/large)
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
J=${1:-4}; OUT=../../figures/large; mkdir -p $OUT
ls ../../results/large/hchain/H{16,24,32}_*_half.npz ../../results/large/spin/*_half.npz | xargs -P "$J" -n 1 python analyze_ct.py
for f in entanglement routes quality ent_large large h2h; do python paperstyle.py 7.06 fig_$f.py $OUT/fig_$f.pdf; done
python fig_n2.py $OUT/fig_n2.pdf
python stack_figs.py $OUT heisenberg H8 pyridine BH3
