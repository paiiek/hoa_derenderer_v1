#!/usr/bin/env bash
# One arm of the subspace method leg, end to end, resumable.
#
#   scripts/subspace_leg.sh <arm> <device>
#
# arm = bart | sub | both   (the head in runs/head_<arm> must already exist)
#
# Every stage skips itself if its output checkpoint is already there, so a
# killed run is restarted by re-invoking the identical command. Each stage
# appends a line to runs/SUBSPACE_LEG.log, which is the file to read after a
# disconnect.
set -u
ARM=$1; DEV=$2
LOG=runs/SUBSPACE_LEG.log
say() { echo "$(date +%H:%M:%S) [$ARM] $*" | tee -a "$LOG"; }

# 1. joint training, exactly the protocol that produced runs/joint_allcond2
if [ ! -f runs/joint_ac_$ARM/last.pt ]; then
  say "joint: start"
  python3 model/train_joint.py --head runs/head_$ARM/last.pt \
    --sep runs/oracle_traj_allcond/last.pt --steps 4000 --lr 1e-5 \
    --out runs/joint_ac_$ARM --device "$DEV" > runs/joint_ac_$ARM.out 2>&1 \
    || { say "joint: FAILED"; exit 1; }
  say "joint: done"
else say "joint: skip (exists)"; fi

# 2. real fine-tune, the DEFAULT protocol (offset/equal train, session/authored
#    val) -- condition matching was measured and hurt (condition_match_and_angle.md)
if [ ! -f runs/ft_$ARM/last.pt ]; then
  say "ft: start"
  python3 tools/b5_finetune_real.py --init runs/joint_ac_$ARM/last.pt --steps 600 \
    --out runs/ft_$ARM --device "$DEV" > runs/ft_$ARM.out 2>&1 \
    || { say "ft: FAILED"; exit 1; }
  say "ft: done"
else say "ft: skip (exists)"; fi

# 3. the test evaluation every claim in this project is quoted from
if [ ! -f runs/b4_test_$ARM.json ]; then
  say "eval: start"
  python3 tools/b4_real_eval.py --joint runs/ft_$ARM/last.pt --mixing session \
    --levels authored --classic-tracker gate --n 160 --side test \
    --device "$DEV" --out runs/b4_test_$ARM.json > runs/eval_$ARM.out 2>&1 \
    || { say "eval: FAILED"; exit 1; }
  say "eval: done"
else say "eval: skip (exists)"; fi
say "ARM COMPLETE"
