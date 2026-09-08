#!/usr/bin/env bash
# The front-end leg, end to end, resumable.
#
#   scripts/frontend_leg.sh [device0] [device1]
#
# Every step skips itself if its output json is already there, so a killed
# session is resumed by re-running this identical command. Nothing here trains;
# these are all evaluations of the FIXED headline checkpoint, which is what makes
# the leg cheap to restart.
#
# Read docs/30_results/SUBSPACE_LEG_STATUS.md first -- the top of that file says
# where the leg stands and what the last verdict was.
set -u
D0=${1:-cuda:0}
D1=${2:-cuda:1}
CK=runs/joint_real_ft/last.pt          # the headline checkpoint every margin is quoted from
LOG=runs/FRONTEND_LEG.log
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }

BASE="--joint $CK --mixing session --levels authored --classic-tracker gate \
      --n 160 --side test"

run() {   # run <out-tag> <device> <extra args...>
  local tag=$1 dev=$2; shift 2
  if [ -f "runs/b4_test_${tag}.json" ]; then say "$tag: skip (exists)"; return; fi
  say "$tag: start"
  python3 tools/b4_real_eval.py $BASE "$@" --device "$dev" \
      --out "runs/b4_test_${tag}.json" > "runs/eval_${tag}.out" 2>&1 \
      || { say "$tag: FAILED (see runs/eval_${tag}.out)"; return 1; }
  say "$tag: done"
}

# 1. the front-end comparison the paper is built on. dpd is the open question;
#    everything above it is measured and written up already.
run dpd      "$D0" --classic-spec dpd &
run dpd6     "$D1" --classic-spec dpd --dpd-thresh 6 &
wait
# the threshold sweep downward, plus soft accumulation: thresh=3 keeps so few
# blocks that the vote histogram is sparse, so both levers attack the same
# sparsity from opposite ends.
run dpd20    "$D0" --classic-spec dpd --dpd-thresh 2 &
run dpd15    "$D1" --classic-spec dpd --dpd-thresh 1.5 &
wait
run dpdsoft  "$D0" --classic-spec dpd --dpd-soft &
wait

# 2. once a winner is known, the two conditions D-3 quoted have to be remeasured
#    against IT, the same way they were remeasured against music (SB6). Set WIN
#    to the winning spec before running these.
WIN=${WIN:-nbmusic}
run "ft_cequal_${WIN}"  "$D0" --classic-spec "$WIN" --mixing offset --levels equal --n 60 &
run "ft_cblind_${WIN}"  "$D1" --classic-spec "$WIN" --blind-k --n 60 &
wait

say "FRONTEND LEG COMPLETE"
