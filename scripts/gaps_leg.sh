#!/usr/bin/env bash
# The unpaid gaps, closed in two lanes, resumable.
#
#   scripts/gaps_leg.sh [device0] [device1]
#
# Lane 0 = P4 (does the gain survive reverberation?). Lane 1 = P7 then P2
# (retrain against the front end we actually ship, then repeat it). Every step
# skips itself if its output is already there, so a killed session resumes by
# re-running this identical command.
#
# Status/verdicts: docs/30_results/SUBSPACE_LEG_STATUS.md
set -u
D0=${1:-cuda:0}
D1=${2:-cuda:1}
LOG=runs/GAPS_LEG.log
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }
CK=runs/joint_real_ft/last.pt
REAL_ARGS="--mixing session --levels authored --classic-tracker gate --n 160 --side test"
# NOTE: REAL carries the headline ckpt; any arm with its OWN ckpt must use
# REAL_ARGS, else the trailing --joint here wins in argparse and silently
# evaluates the headline instead (this bit P2 on 2026-08-20).
REAL="--joint $CK $REAL_ARGS"

# ---- lane 0: P4 -- the same front-end comparison under three reverb conditions.
# Paired via --dump: the scenes are deterministic from the seed, so bartlett and
# nbmusic see the SAME scenes and the margin is a paired one, never a difference
# of medians.
p4() {  # p4 <cond-tag> <spec> <extra args...>
  local tag=$1 spec=$2; shift 2
  if [ -f "runs/p4_${tag}_${spec}.json" ]; then say "p4 $tag/$spec: skip"; return; fi
  say "p4 $tag/$spec: start"
  # --blind is not optional here: without it the classical arm gets its
  # frame-to-frame assignment from the truth, and the real-data leg reads its
  # front end through the GATED linker. Comparing a truth-linked synthetic arm
  # against a blind real one would measure the linker, not the reverberation.
  python3 tools/eval_joint.py --joint "$CK" --n 200 --device "$D0" --blind \
      --classic-spec "$spec" "$@" --dump "runs/p4_${tag}_${spec}.json" \
      > "runs/p4_${tag}_${spec}.out" 2>&1 \
      || { say "p4 $tag/$spec: FAILED"; return 1; }
  say "p4 $tag/$spec: done"
}
lane0() {
  for spec in bartlett nbmusic; do
    p4 anechoic "$spec" --anechoic-only
    p4 mildrev  "$spec" --drr 10
    p4 hardrev  "$spec" --drr 0
    p4 room     "$spec" --drr 0 --room 7 5 3
  done
  say "LANE0 (P4) COMPLETE"
}

# ---- lane 1: P7 then P2.
# P7: SB12 said conditioning the fine-tune on classical tracks buys +0.08 dB,
# but it read the BROADBAND arm. The shipped front end is the narrowband one,
# so the retrain owes the same re-measurement against it.
lane1() {
  if [ ! -f runs/ft_condnb/last.pt ]; then
    say "p7 ft_condnb: start"
    python3 tools/b5_finetune_real.py --init runs/joint_allcond2/last.pt \
        --steps 600 --batch 2 --lr 1e-5 --cond music --cond-spec nbmusic \
        --out runs/ft_condnb --device "$D1" > runs/ft_condnb.out 2>&1 \
        || { say "p7 ft_condnb: FAILED"; return 1; }
    say "p7 ft_condnb: done"
  else say "p7 ft_condnb: skip"; fi
  if [ ! -f runs/b4_test_condnb.json ]; then
    say "p7 eval: start"
    python3 tools/b4_real_eval.py --joint runs/ft_condnb/last.pt --mixing session \
        --levels authored --classic-tracker gate --n 160 --side test \
        --classic-spec nbmusic --device "$D1" --out runs/b4_test_condnb.json \
        > runs/eval_condnb.out 2>&1 || { say "p7 eval: FAILED"; return 1; }
    say "p7 eval: done"
  else say "p7 eval: skip"; fi

  # P2: two more full replicates of the trained half (joint -> real fine-tune ->
  # eval). SB0 estimated run-to-run spread from ONE replicate; a methods paper
  # cannot rest a margin on that.
  for S in 1 2; do
    if [ ! -f "runs/joint_s${S}/last.pt" ]; then
      say "p2 joint seed $S: start"
      python3 model/train_joint.py --head runs/traj_head_v2_big/last.pt \
          --sep runs/oracle_traj_allcond/last.pt --steps 4000 --lr 1e-5 \
          --seed "$S" --out "runs/joint_s${S}" --device "$D1" \
          > "runs/joint_s${S}.out" 2>&1 || { say "p2 joint $S: FAILED"; return 1; }
      say "p2 joint seed $S: done"
    else say "p2 joint seed $S: skip"; fi
    if [ ! -f "runs/ft_s${S}/last.pt" ]; then
      say "p2 ft seed $S: start"
      python3 tools/b5_finetune_real.py --init "runs/joint_s${S}/last.pt" \
          --steps 600 --batch 2 --lr 1e-5 --seed "$S" \
          --out "runs/ft_s${S}" --device "$D1" > "runs/ft_s${S}.out" 2>&1 \
          || { say "p2 ft $S: FAILED"; return 1; }
      say "p2 ft seed $S: done"
    else say "p2 ft seed $S: skip"; fi
    if [ ! -f "runs/b4_test_s${S}.json" ]; then
      say "p2 eval seed $S: start"
      python3 tools/b4_real_eval.py --joint "runs/ft_s${S}/last.pt" $REAL_ARGS \
          --classic-spec nbmusic --device "$D1" --out "runs/b4_test_s${S}.json" \
          > "runs/eval_s${S}.out" 2>&1 || { say "p2 eval $S: FAILED"; return 1; }
      say "p2 eval seed $S: done"
    else say "p2 eval seed $S: skip"; fi
  done
  say "LANE1 (P7+P2) COMPLETE"
}

lane0 &
lane1 &
wait
say "GAPS LEG COMPLETE"
