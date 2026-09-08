#!/usr/bin/env python3
"""N4/N5 novelty arms against their baselines, tuning split only.

Pairs each new run window-by-window with the three reference val runs (same
seed, same 160 draws) and prints paired means with percentile-bootstrap CIs
(10^4, seed 0), medians, sign counts and the paired angular error. Same
statistics as `tools/assoc_jpda_report.py`, of which this is the N4/N5 sibling;
re-aggregation only, nothing is re-run here.

    python3 tools/nov_assoc_report.py runs/b4_val_nov_softadapt.json ...
"""
import json
import os
import sys

import numpy as np

BASE = {"hard20": "runs/b4_val_nbmusic_dis.json",
        "soft": "runs/b4_val_soft_all.json",
        "softfb": "runs/b4_val_softfb.json"}


def load(path):
    return json.load(open(path))["rows"]


def key(r):
    return (tuple(r["ids"]), round(r["offset_s"], 6))


def pair(a, b):
    ka = {key(r): r for r in a}
    out = [(ka[key(r)], r) for r in b if key(r) in ka]
    assert len(out) == len(a) == len(b), (len(out), len(a), len(b))
    return out


def boot(d, n=10000, seed=0, alpha=0.05):
    rs = np.random.default_rng(seed)
    s = d[rs.integers(0, len(d), (n, len(d)))].mean(1)
    return (float(d.mean()), float(np.percentile(s, 100 * alpha / 2)),
            float(np.percentile(s, 100 * (1 - alpha / 2))))


def report(name_a, a, name_b, b):
    p = pair(a, b)
    d = np.array([x["classic_cond"]["si_sdr"] - y["classic_cond"]["si_sdr"]
                  for x, y in p])
    ang = np.array([x["classic_deg"] - y["classic_deg"] for x, y in p])
    mu, lo, hi = boot(d)
    amu, alo, ahi = boot(ang)
    w, l = int((d > 0).sum()), int((d < 0).sum())
    print(f"  {name_a} - {name_b}: paired mean {mu:+.2f} [{lo:+.2f}, {hi:+.2f}] dB  "
          f"median {np.median(d):+.2f}  wins/losses {w}/{l} "
          f"({100.0 * w / max(w + l, 1):.1f}%)  "
          f"angle {amu:+.2f} [{alo:+.2f}, {ahi:+.2f}] deg")


def main(paths):
    base = {k: load(v) for k, v in BASE.items()}
    for nm, rows in base.items():
        v = np.array([r["classic_cond"]["si_sdr"] for r in rows])
        g = np.array([r["classic_deg"] for r in rows])
        print(f"{nm:14s} n={len(rows):3d} mean {v.mean():+.2f} "
              f"median {np.median(v):+.2f}  angle median {np.median(g):.2f}")
    print()
    for p in paths:
        rows = load(p)
        v = np.array([r["classic_cond"]["si_sdr"] for r in rows])
        g = np.array([r["classic_deg"] for r in rows])
        nm = os.path.basename(p).replace("b4_val_nov_", "").replace(".json", "")
        print(f"{nm:14s} n={len(rows):3d} mean {v.mean():+.2f} "
              f"median {np.median(v):+.2f}  angle median {np.median(g):.2f}")
        for bn, br in base.items():
            report(nm, rows, bn, br)
        print()


if __name__ == "__main__":
    main(sys.argv[1:] or ["runs/b4_val_nov_softadapt.json",
                          "runs/b4_val_nov_softglobal.json"])
