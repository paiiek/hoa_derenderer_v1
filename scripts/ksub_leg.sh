#!/usr/bin/env bash
# P3 remainder: the narrowband front-end has one free parameter left unaudited --
# the subspace rank k_sub. Headline uses 3. This sweeps 2/4/5 on the SAME test
# scenes (deterministic from the seed), so every margin below is paired.
#
# Verdict: python3 tools/ksub_table.py
set -u
D=${1:-cuda:0}
LOG=runs/KSUB_LEG.log
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }
CK=runs/joint_real_ft/last.pt
# NOTE: no --joint in here. An arm with its own ckpt puts its own --joint first
# and argparse would let a trailing one win (this bit P2 on 2026-08-20).
ARGS="--mixing session --levels authored --classic-tracker gate --n 160 --side test"
for K in 2 4 5; do
  OUT="runs/b4_test_ksub${K}.json"
  if [ ! -f "$OUT" ]; then
    say "ksub $K: start"
    python3 tools/b4_real_eval.py --joint "$CK" $ARGS --classic-spec nbmusic \
        --classic-ksub "$K" --device "$D" --out "$OUT" \
        > "runs/eval_ksub${K}.out" 2>&1 || { say "ksub $K: FAILED"; exit 1; }
    say "ksub $K: done"
  else say "ksub $K: skip"; fi
done
say "KSUB LEG COMPLETE"
