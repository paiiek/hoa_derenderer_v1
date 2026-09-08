#!/usr/bin/env python3
"""Paired soft-vs-hard statistics for the STARSS23 sign check (E).

Re-aggregation only; nothing is re-run. Same statistics as the paper's
`tools/nov_assoc_report.py`: paired per-window difference, 10^4 percentile
bootstrap (seed 0), plus a two-sided sign test.

    python3 tools/starss23_report.py runs/e_starss23_train.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.stats import binomtest


def boot(d, n=10000, seed=0, alpha=0.05):
    rs = np.random.default_rng(seed)
    s = d[rs.integers(0, len(d), (n, len(d)))].mean(1)
    return (float(d.mean()), float(np.percentile(s, 100 * alpha / 2)),
            float(np.percentile(s, 100 * (1 - alpha / 2))))


def report(path):
    blob = json.load(open(path))
    rows = blob["rows"]
    print(f"== {path}  split={blob['split']}  n={len(rows)} windows ==")
    for kk in (None, 1, 2):
        r = rows if kk is None else [x for x in rows if x["k"] == kk]
        if not r:
            continue
        h = np.array([x["hard"]["deg"] for x in r])
        s = np.array([x["soft"]["deg"] for x in r])
        d = s - h
        mu, lo, hi = boot(d)
        w, l = int((d < 0).sum()), int((d > 0).sum())
        p = binomtest(w, w + l, 0.5).pvalue if w + l else float("nan")
        lh = np.array([x["hard"]["loc20"] for x in r]).mean()
        ls = np.array([x["soft"]["loc20"] for x in r]).mean()
        tag = "all " if kk is None else f"k={kk}"
        print(f"  {tag} n={len(r):5d}  hard {h.mean():6.2f} (med {np.median(h):5.2f})"
              f"  soft {s.mean():6.2f} (med {np.median(s):5.2f})")
        print(f"        soft-hard {mu:+.2f} [{lo:+.2f}, {hi:+.2f}] deg   "
              f"median {np.median(d):+.2f}   wins/losses {w}/{l}  sign p={p:.3g}")
        print(f"        loc@20deg  hard {lh:.3f}  soft {ls:.3f}  "
              f"delta {ls - lh:+.3f}")


if __name__ == "__main__":
    for p in sys.argv[1:] or ["runs/e_starss23_train.json"]:
        report(p)
