#!/usr/bin/env bash
# A3 — order ablation. §3d claims the close-source collapse is the order-5 beam's
# resolution limit, so the prediction is: order up -> collapse down AND joint gain down.
# This is the only experiment that puts that claim at risk.
#
# usage: tools/order_ablation.sh <order> <device>
# Mirrors the anechoic order-5 recipe exactly; only --order changes.
set -euo pipefail
cd "$(dirname "$0")/.."

O=$1
DEV=$2
TAG=ord${O}

sep=runs/ab_sep_${TAG}
head=runs/ab_head_${TAG}
joint=runs/ab_joint_${TAG}

echo "[$(date +%T)] order=$O sep"
python3 model/train.py --order "$O" --steps 4000 --anechoic-only \
    --traj oracle --out "$sep" --device "$DEV"

echo "[$(date +%T)] order=$O head"
python3 model/train_traj.py --order "$O" --steps 3000 --anechoic-only \
    --out "$head" --device "$DEV"

echo "[$(date +%T)] order=$O joint"
python3 model/train_joint.py --sep "$sep/last.pt" --head "$head/last.pt" \
    --steps 2000 --lr 1e-5 --anechoic-only --out "$joint" --device "$DEV"

echo "[$(date +%T)] order=$O eval (baseline arm, then joint arm)"
python3 tools/eval_joint.py --sep "$sep/last.pt" --head "$head/last.pt" \
    --anechoic-only --blind --k-thresh 15 --gate-deg 20 --n 200 \
    --dump "runs/ab_dump_base_${TAG}.json" --device "$DEV"
python3 tools/eval_joint.py --joint "$joint/last.pt" \
    --anechoic-only --blind --k-thresh 15 --gate-deg 20 --n 200 \
    --dump "runs/ab_dump_joint_${TAG}.json" --device "$DEV"

echo "[$(date +%T)] order=$O paired delta"
python3 tools/compare_dumps.py "runs/ab_dump_joint_${TAG}.json" \
    --vs "runs/ab_dump_base_${TAG}.json" | tee "runs/ab_cmp_${TAG}.md"

echo "[$(date +%T)] order=$O angle decomposition (n=96; n<96 is not decision-grade)"
python3 tools/analyse_joint_traj.py --joint "$joint/last.pt" \
    --baseline "$head/last.pt" --n 96 --device "$DEV" | tee "runs/ab_traj_${TAG}.md"

echo "[$(date +%T)] order=$O DONE"
