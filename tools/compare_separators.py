#!/usr/bin/env python
"""Compare separator checkpoints on the same scenes, under several metrics.

Written after doing the same thing inline three times, and after the day's
lesson: two checkpoints must be run over the SAME scenes in one pass and compared
per item, because subtracting two medians from two runs is what produced a 4.6 dB
result that did not exist.

Reports SI-SDR, CI-SDR and SA-SDR together. They disagree, and the disagreement
is the point: SI-SDR forgives a per-source gain and ignores spurious outputs,
CI-SDR additionally forgives a filter, SA-SDR forgives neither. A model tuned on
one of them can collapse on another -- the CI-SDR-trained separator wins its own
metric by 2.4 dB while losing 18 on SI-SDR -- so a single number here would be a
claim about the metric rather than about the model.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.dataset import SceneDataset  # noqa: E402
from model.separator import (  # noqa: E402
    TrajectorySeparator, ci_sdr, sa_sdr, si_sdr_loss,
)


def load(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck["args"]
    m = TrajectorySeparator(order=a["order"], hidden=a["hidden"],
                            film=a.get("film", False), ar=a.get("ar", False)).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, a


def boot(d, n_boot=10000, seed=0):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if not d.size:
        return (np.nan,) * 4
    rng = np.random.default_rng(seed)
    b = np.array([np.median(rng.choice(d, size=len(d), replace=True))
                  for _ in range(n_boot)])
    return (float(np.median(d)), float(np.percentile(b, 2.5)),
            float(np.percentile(b, 97.5)), float(np.std(d, ddof=1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="the checkpoint everything is compared TO")
    ap.add_argument("--others", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--seed0", type=int, default=3 * 10 ** 7)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--anechoic-only", action="store_true")
    ap.add_argument("--traj", default="oracle", choices=("oracle", "gate"),
                    help="conditioning quality is the axis these techniques are "
                         "supposed to help on, so it has to be selectable")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    base, ba = load(args.base, device)
    models = {"unit": None, "base": base}
    for p in args.others:
        models[os.path.basename(os.path.dirname(p))] = load(p, device)[0]

    cond = dict(rho=(0.0,), drr_db=(None,)) if args.anechoic_only else {}
    ds = SceneDataset(args.n, order=ba["order"], dur=ba["dur"], seed0=args.seed0,
                      traj=args.traj, **cond)
    res = {n: {"si": [], "ci": [], "sa": []} for n in models}

    for i in range(args.n):
        b = ds[i]
        mix = b["mixture"].unsqueeze(0).to(device)
        dry = b["dry"].unsqueeze(0).to(device)
        az, el = b["az"].unsqueeze(0).to(device), b["el"].unsqueeze(0).to(device)
        v = b["valid"].unsqueeze(0).to(device)
        k, length = int(v.sum()), mix.shape[-1]
        with torch.no_grad():
            for name, m in models.items():
                net = base if m is None else m
                y = net.separate(mix, az, el, length=length, mask=m is not None)
                _, per = si_sdr_loss(y, dry, v)
                res[name]["si"] += per[v > 0].cpu().tolist()
                res[name]["ci"] += ci_sdr(y[0, :k], dry[0, :k], taps=512).cpu().tolist()
                res[name]["sa"].append(float(sa_sdr(y[0, :k], dry[0, :k])))

    print(f"# Separator comparison on identical scenes\n")
    print(f"n={args.n}, seed0={args.seed0}, "
          f"{'anechoic' if args.anechoic_only else 'all conditions'}, "
          f"{args.traj} trajectory.\n")
    print("| model | SI-SDR | CI-SDR | SA-SDR |")
    print("|---|---|---|---|")
    for n in models:
        print(f"| {n} | {np.median(res[n]['si']):+.2f} | {np.median(res[n]['ci']):+.2f} "
              f"| {np.median(res[n]['sa']):+.2f} |")

    print("\nPaired per-item deltas against `base`:\n")
    print("| model | metric | delta dB | 95% CI | paired SD |")
    print("|---|---|---|---|---|")
    for n in models:
        if n in ("base", "unit"):
            continue
        for met in ("si", "ci", "sa"):
            d = np.asarray(res[n][met]) - np.asarray(res["base"][met])
            m, lo, hi, sd = boot(d)
            star = "**" if (np.isfinite(lo) and np.isfinite(hi) and lo * hi > 0) else ""
            print(f"| {n} | {met.upper()}-SDR | {star}{m:+.2f}{star} "
                  f"| [{lo:+.2f}, {hi:+.2f}] | {sd:.1f} |")
    print("\nBold = CI excludes zero.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
