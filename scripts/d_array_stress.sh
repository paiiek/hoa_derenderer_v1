#!/usr/bin/env bash
# D leg -- array non-ideality stress test (val ONLY; the test split is closed).
# Each condition is run for BOTH association arms (hard20 = --classic-tracker
# gate, soft = --classic-tracker soft) with the identical degradation
# realisation, so soft-vs-hard is paired within condition and window.
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4

run () {   # run <tag> <spec> <arm> <device>
  local tag=$1 spec=$2 arm=$3 dev=$4
  local out="runs/b4_val_deg_${tag}_${arm}.json"
  [ -s "$out" ] && { echo "skip $out"; return; }
  nohup python3 -u tools/b4_real_eval.py \
    --joint runs/joint_real_ft/last.pt --mixing session --levels authored \
    --classic-spec nbmusic --n 160 --side val --seed 0 \
    --classic-tracker "$( [ "$arm" = hard ] && echo gate || echo soft )" \
    --degrade "$spec" --degrade-seed 0 \
    --device "$dev" --out "$out" > "runs/deg_${tag}_${arm}.out" 2>&1 &
  echo "$tag/$arm -> $! ($dev)"
}
"$@"
