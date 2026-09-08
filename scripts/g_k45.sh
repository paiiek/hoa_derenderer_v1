#!/usr/bin/env bash
set -u; cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
C="--joint runs/joint_real_ft/last.pt --mixing session --levels authored --classic-spec nbmusic --n 160 --side val --seed 0"
i=0
for k in 4 5; do for arm in hard soft; do
  tr=$([ $arm = hard ] && echo gate || echo soft)
  /usr/bin/time -f "%e s wall" python3 -u tools/b4_real_eval.py $C --k $k --classic-ksub $k --classic-tracker $tr \
    --device cuda:$((i%2)) --out runs/b4_val_k${k}_${arm}.json > runs/k${k}_${arm}.out 2>&1 &
  i=$((i+1)); done; done
wait; echo ALL DONE
