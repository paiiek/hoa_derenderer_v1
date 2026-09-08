#!/usr/bin/env bash
# The tracker-lever leg: four levers plus the budget-matched inverted control,
# all on val, all on the same gate and the same 64 escalated windows.
#
# Threads are pinned deliberately. Six of these at default BLAS threading put a
# 28-core box at load 100 and every run slowed down together -- the levers are
# small numpy eigendecompositions, so wall-clock here is contention, not compute.
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
COMMON="--joint runs/joint_real_ft/last.pt --mixing session --levels authored \
--classic-tracker gate --classic-spec nbmusic --n 160 --side val --escalate-move 15"

run () {  # name device extra-args...
  local name=$1 dev=$2; shift 2
  nohup python3 -u tools/b4_real_eval.py $COMMON --device "$dev" "$@" \
    --out "runs/b4_val_esc_${name}.json" > "runs/esc_val_${name}.out" 2>&1 &
  echo "$name -> $!"
}

# the budget-matched control: the 64 EASIEST windows (thresh = the 64th smallest
# disagreement), so it spends exactly the gate's budget in the wrong place
run inv_matched cuda:0 --escalate-thresh 15.868268716699067 --escalate-invert
run ctx2        cuda:0 --escalate-thresh 20.0 --escalate-ctx 2
run ctx3        cuda:0 --escalate-thresh 20.0 --escalate-ctx 3
run deflate     cuda:1 --escalate-thresh 20.0 --escalate-deflate
run bandw       cuda:1 --escalate-thresh 20.0 --escalate-bandweight
run soft        cuda:1 --escalate-thresh 20.0 --escalate-tracker soft

# --- the adversarial follow-up, once a lever wins. Two ways the win could be
# something less interesting than 'escalation works', both measured, not argued:
#   soft_cheap : the soft linker on the escalated windows WITHOUT the joint ML.
#                If this matches soft+AP-ML, the expensive path is decoration.
#   soft_all   : the soft linker everywhere, no escalation at all. If this
#                matches, the contribution is a better linker and the gate is
#                unnecessary -- the same trap the inverted control was built for.
run_followup () {
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
  run soft_cheap cuda:0 --escalate-thresh 20.0 --escalate-tracker soft --escalate-spec nbmusic
  nohup python3 -u tools/b4_real_eval.py \
    --joint runs/joint_real_ft/last.pt --mixing session --levels authored \
    --classic-tracker soft --classic-spec nbmusic --n 160 --side val \
    --device cuda:1 --out runs/b4_val_soft_all.json > runs/soft_all.out 2>&1 &
  echo "soft_all -> $!"
}
