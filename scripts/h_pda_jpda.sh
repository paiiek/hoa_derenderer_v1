#!/usr/bin/env bash
# H: textbook PDA / JPDA association baselines.
#
#   stage 1  parameter choice on the TUNING split, angular error only
#   stage 2  one full tuning-split separator run per arm at the chosen setting
#   stage 3  the single held-out read -- NOT run here, see
#            docs/40_novelty/H_pda_jpda_prereg.md, and only after the author says go
#
# Everything below is tuning split. Nothing here touches the held-out split.
set -euo pipefail
cd "$(dirname "$0")/.."

G="flock /home/seung/.gpu0.lock $HOME/bin/oomguard -m 8G -H 7G -n 15 --"
E="env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0"
mkdir -p runs/pda_jpda_tune

# ---- stage 1: the grid (front end run ONCE per window, scored by angle) -----
$G $E python3 -u tools/nov_pdajpda_tune.py --stage A \
    --out runs/pda_jpda_tune/tuneA.json > runs/pda_jpda_tune/tuneA.out 2>&1
$G $E python3 -u tools/nov_pdajpda_tune.py --stage A --modes pda \
    --q-grid 0.001 0.003 0.01 0.03 \
    --out runs/pda_jpda_tune/tuneA2.json > runs/pda_jpda_tune/tuneA2.out 2>&1
$G $E python3 -u tools/nov_pdajpda_tune.py --stage B --modes jpda \
    --fix-q 1 --fix-r 10 \
    --out runs/pda_jpda_tune/tuneB_jpda.json > runs/pda_jpda_tune/tuneB_jpda.out 2>&1
$G $E python3 -u tools/nov_pdajpda_tune.py --stage B --modes jpda \
    --fix-q 1 --fix-r 10 --lam-grid 1e-6 1e-5 1e-4 \
    --out runs/pda_jpda_tune/tuneB_jpda_lam.json > runs/pda_jpda_tune/tuneB_jpda_lam.out 2>&1
$G $E python3 -u tools/nov_pdajpda_tune.py --stage B --modes pda \
    --fix-q 0.03 --fix-r 5 \
    --out runs/pda_jpda_tune/tuneB_pda.json > runs/pda_jpda_tune/tuneB_pda.out 2>&1

# ---- stage 2: one full tuning-split separator run per arm ------------------
# The selected settings are written into docs/40_novelty/H_pda_jpda_tune.md and
# are repeated verbatim in the pre-registration.
$G $E python3 -u tools/b4_real_eval.py --joint runs/joint_real_ft/last.pt \
    --mixing session --levels authored --classic-spec nbmusic --n 160 \
    --side val --seed 0 --device cuda:0 --classic-tracker truepda \
    --pda-q 0.03 --pda-r 5 --pda-gate 0.99 --pda-clutter 1e-3 --pda-pd 0.99 \
    --out runs/b4_val_truepda.json > runs/pda_jpda_tune/val_truepda.out 2>&1

$G $E python3 -u tools/b4_real_eval.py --joint runs/joint_real_ft/last.pt \
    --mixing session --levels authored --classic-spec nbmusic --n 160 \
    --side val --seed 0 --device cuda:0 --classic-tracker truejpda \
    --pda-q 1 --pda-r 10 --pda-gate 0.999 --pda-clutter 1e-4 --pda-pd 0.9 \
    --out runs/b4_val_truejpda.json > runs/pda_jpda_tune/val_truejpda.out 2>&1

python3 tools/pda_true_report.py > runs/pda_jpda_tune/report.out 2>&1
