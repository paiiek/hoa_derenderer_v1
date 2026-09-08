#!/usr/bin/env python3
"""N1: calibrate the soft-existence thresholds on SYNTHETIC val scenes.

The expensive thing about the real val run is the separator, not the tracker, and
the tracker is the only thing being tuned here -- so the birth/death thresholds
are fitted on `model.dataset.SceneDataset` scenes drawn from the VAL seed range
(1e7, the same range `tools/count_k.py` calibrated the d13 counter on) where the
true k is known and no separator has to run. The per-frame MUSIC peaks are
computed ONCE per scene and every threshold combination is scored on the cached
peaks, so the grid costs nothing after the front end.

Reported quantity is k-hat accuracy against the true k, with the majority
baseline (a constant predictor) alongside, because k is binary here.

    python3 tools/nov_softbd_calib.py --n 96
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.dataset import SceneDataset                       # noqa: E402
from spatial.doa import narrowband_music_peaks_scored        # noqa: E402
from spatial.tracking import link_frames_soft_bd             # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--order", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=10 ** 7)
    ap.add_argument("--out", default="runs/nov_softbd_calib_coh.json")
    args = ap.parse_args()

    cf = f"runs/nov_softbd_peaks2_{args.seed0}_{args.n}.npz"
    if os.path.exists(cf):
        z = np.load(cf)
        cache = [(z[f"az{i}"], z[f"el{i}"], z[f"sc{i}"], int(z["k"][i]),
                  z[f"co{i}"]) for i in range(args.n)]
        print(f"loaded cached peaks from {cf}")
        ks_done = True
    else:
        ks_done = False
    ds = SceneDataset(args.n, order=args.order, seed0=args.seed0)
    cache = cache if ks_done else []
    for i in range(args.n if not ks_done else 0):
        b = ds[i]
        mix = b["mixture"]
        mix = mix.numpy() if hasattr(mix, "numpy") else np.asarray(mix)
        if mix.shape[0] < mix.shape[1]:
            mix = mix.T
        t, az, el, sc, co = narrowband_music_peaks_scored(
            mix, ds.sr, args.order, 3, return_coh=True)
        cache.append((az, el, sc, int(b["k"]), co))
        if (i + 1) % 8 == 0:
            print(f"  peaks {i + 1}/{args.n}", flush=True)

    if not ks_done:
        np.savez(cf, k=np.array([c[3] for c in cache]),
                 **{f"{n}{i}": c[j] for i, c in enumerate(cache)
                    for j, n in ((0, "az"), (1, "el"), (2, "sc"), (4, "co"))})
    ks = [c[3] for c in cache]
    maj = float(max(np.mean([k == 2 for k in ks]), np.mean([k == 3 for k in ks])))
    print(f"n={len(ks)} k=3 share {np.mean([k == 3 for k in ks]):.2f} "
          f"majority {maj:.1%}")

    # ITERATION 2: the birth_score/frames/floor/keep point is the one run 1
    # already fixed on these same scenes; the only NEW knob swept here is the
    # across-band coherence test at birth (`birth_coh`), whose job is the k=2->3
    # over-count. The run-1 point is included as birth_coh = 0.
    grid = list(itertools.product([1.3],                       # birth_score
                                  [12],                        # birth_frames
                                  [0.25],                      # e_floor
                                  [0.50],                      # e_keep
                                  [0.0, 0.5, 0.7, 0.8, 0.9, 1.0,
                                   1.1, 1.2, 1.4, 1.6]))       # birth_coh
    rows = []
    for bs, bf, ef, ek, bc in grid:
        pred = []
        for az, el, sc, _k, co in cache:
            _, _, info = link_frames_soft_bd(az, el, sc, gate_deg=20.0,
                                             birth_score=bs, birth_frames=bf,
                                             e_floor=ef, e_keep=ek,
                                             coh=co, birth_coh=bc)
            pred.append(info["k_hat"])
        acc = float(np.mean([p == k for p, k in zip(pred, ks)]))
        under = float(np.mean([p < k for p, k in zip(pred, ks)]))
        over = float(np.mean([p > k for p, k in zip(pred, ks)]))
        rows.append({"birth_score": bs, "birth_frames": bf, "e_floor": ef,
                     "e_keep": ek, "birth_coh": bc, "acc": acc, "under": under,
                     "over": over, "mean_khat": float(np.mean(pred))})
    for r in sorted(rows, key=lambda r: r["birth_coh"]):
        print(f"  bs={r['birth_score']:.1f} bf={r['birth_frames']} "
              f"ef={r['e_floor']:.2f} ek={r['e_keep']:.2f} coh={r['birth_coh']:.2f} "
              f"-> acc {r['acc']:.1%} "
              f"(under {r['under']:.1%}, over {r['over']:.1%}, "
              f"mean k-hat {r['mean_khat']:.2f})")
    json.dump({"majority": maj, "n": len(ks), "k": ks, "grid": rows},
              open(args.out, "w"), indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
