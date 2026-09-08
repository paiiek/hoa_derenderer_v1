#!/usr/bin/env bash
# Wait for `train_traj --out runs/head_<arm>` to exit, then run that arm's leg.
# Separate from subspace_leg.sh so the leg script stays re-runnable by hand.
set -u
ARM=$1; DEV=$2
while pgrep -f "train_traj.*head_$ARM" > /dev/null; do sleep 60; done
echo "$(date +%H:%M:%S) [$ARM] head training exited, starting leg" >> runs/SUBSPACE_LEG.log
exec scripts/subspace_leg.sh "$ARM" "$DEV"
