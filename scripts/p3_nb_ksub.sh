#!/usr/bin/env bash
# P3's remainder: the k_sub ablation, re-measured on the front end we ship.
#
# SB14 answered "is k_sub=3 the right constant?" on the BROADBAND MUSIC arm and
# found 3 optimal with every alternative's CI excluding zero. The shipped front
# end is the narrowband one (SB17), where the covariance is per band and the
# subspace rank means something slightly different, so the constant owes the
# same ablation there. Resumable: each spec skips if its json exists.
set -u
D0=${1:-cuda:0}
D1=${2:-cuda:1}
LOG=runs/GAPS_LEG.log
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }
BASE="--joint runs/joint_real_ft/last.pt --mixing session --levels authored \
      --classic-tracker gate --n 160 --side test --classic-spec nbmusic"
run() {
  local ks=$1 dev=$2
  if [ -f "runs/b4_test_nbk${ks}.json" ]; then say "nbk${ks}: skip"; return; fi
  say "nbk${ks}: start"
  python3 tools/b4_real_eval.py $BASE --classic-ksub "$ks" --device "$dev" \
      --out "runs/b4_test_nbk${ks}.json" > "runs/eval_nbk${ks}.out" 2>&1 \
      || { say "nbk${ks}: FAILED"; return 1; }
  say "nbk${ks}: done"
}
run 2 "$D0" &
run 4 "$D1" &
wait
run 5 "$D0"
say "P3-NB COMPLETE"
