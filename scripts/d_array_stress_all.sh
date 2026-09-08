#!/usr/bin/env bash
# Runs all 10 conditions x 2 arms with a concurrency cap, alternating GPUs.
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
MAXJ=${MAXJ:-6}
i=0
while read -r tag spec; do
  for arm in hard soft; do
    out="runs/b4_val_deg_${tag}_${arm}.json"
    [ -s "$out" ] && { echo "skip $out"; continue; }
    while [ "$(jobs -rp | wc -l)" -ge "$MAXJ" ]; do sleep 20; done
    dev="cuda:$((i % 2))"; i=$((i+1))
    tr=$([ "$arm" = hard ] && echo gate || echo soft)
    python3 -u tools/b4_real_eval.py \
      --joint runs/joint_real_ft/last.pt --mixing session --levels authored \
      --classic-spec nbmusic --n 160 --side val --seed 0 \
      --classic-tracker "$tr" --degrade "$spec" --degrade-seed 0 \
      --device "$dev" --out "$out" > "runs/deg_${tag}_${arm}.out" 2>&1 &
    echo "$(date +%H:%M) start $tag/$arm on $dev pid $!"
  done
done <<'CONDS'
combined snr=20,gain=1,phase=10,order=3,ddr=-10
snr20 snr=20
snr30 snr=30
snr10 snr=10
mm1 gain=1,phase=10
mm05 gain=0.5,phase=5
mm2 gain=2,phase=20
ord3 order=3
ddr0 ddr=0
ddrm10 ddr=-10
CONDS
wait
echo "$(date +%H:%M) ALL DONE"
