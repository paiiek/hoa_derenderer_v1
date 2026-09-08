#!/usr/bin/env python3
"""Cluster bootstrap over scenes/sources, not windows.

Every CI in this project so far resamples WINDOWS, which assumes windows are
independent. They are not: the corpus is effectively one multitrack work (S1),
the 160 windows are cuts from it, and source ids repeat across windows. A
reviewer who notices that is right, and the honest answer is to resample the
unit that actually repeats and report whatever the CI does.

Two clusterings, because neither is obviously the right one:
  by-scene  : windows sharing an offset/scene are one unit
  block     : a moving-block bootstrap over the piece's timeline. The corpus is
              one 314 s work cut into windows, so adjacent windows share content;
              resampling contiguous blocks keeps that dependence instead of
              assuming it away. Block length is swept, not chosen.

  (a "shares a source id" component grouping was tried first and is DEGENERATE
  here -- all 160 windows land in one component because the work has 11 sources
  that recur throughout, which would print a zero-width CI. Reported as
  degenerate rather than quietly dropped.)

    python3 tools/cluster_boot.py runs/b4_test_system.json runs/b4_test_esc.json
"""
import json
import sys

import numpy as np


def load(p):
    return json.load(open(p))["rows"]


def arm(rows, key="classic_cond"):
    return np.array([r.get(key, r["classic_cond"])["si_sdr"] for r in rows], float)


def boot(x, groups, n=10000, rs=0):
    """Resample CLUSTERS with replacement, then take the mean of the pooled rows."""
    r = np.random.default_rng(rs)
    uniq = np.unique(groups)
    idx = [np.where(groups == g)[0] for g in uniq]
    out = np.empty(n)
    for b in range(n):
        pick = r.integers(0, len(uniq), len(uniq))
        out[b] = np.mean(np.concatenate([idx[i] for i in pick]) * 0
                         + x[np.concatenate([idx[i] for i in pick])])
    return float(np.mean(x)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def block_boot(x, order, block, n=10000, rs=0):
    """Moving-block bootstrap: resample contiguous runs of `block` windows."""
    r = np.random.default_rng(rs)
    x = x[order]
    m = len(x)
    nb = int(np.ceil(m / block))
    starts = np.arange(m - block + 1)
    out = np.empty(n)
    for b in range(n):
        s = r.choice(starts, nb)
        out[b] = np.mean(np.concatenate([x[i:i + block] for i in s])[:m])
    return float(np.mean(x)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def source_components(rows):
    """Connected components of the 'shares a source id' graph."""
    parent = list(range(len(rows)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    seen = {}
    for i, r in enumerate(rows):
        for s in r["ids"]:
            if s in seen:
                a, b = find(i), find(seen[s])
                if a != b:
                    parent[a] = b
            seen[s] = i
    return np.array([find(i) for i in range(len(rows))])


def main():
    new, ship = load(sys.argv[1]), load(sys.argv[2])
    assert len(new) == len(ship)
    d = arm(new, "classic_esc") - arm(ship)
    soft = arm(new) - arm(ship)
    scene = np.array([round(r["offset_s"], 3) for r in ship])
    comp = source_components(ship)
    print(f"n={len(d)} windows | {len(np.unique(scene))} scenes | "
          f"{len(np.unique(comp))} source-components")
    if len(np.unique(comp)) == 1:
        print("  by source-component: DEGENERATE (one component -- the work's "
              "sources recur throughout), not reportable")
    for name, g in (("by window (as reported)", np.arange(len(d))),
                    ("by scene", scene)):
        a, b = boot(d, g), boot(soft, g)
        print(f"  {name:26s} system {a[0]:+.2f} [{a[1]:+.2f}, {a[2]:+.2f}]   "
              f"linker only {b[0]:+.2f} [{b[1]:+.2f}, {b[2]:+.2f}]")
    order = np.argsort(scene)
    for block in (5, 10, 20):
        a, b = block_boot(d, order, block), block_boot(soft, order, block)
        print(f"  block bootstrap (L={block:2d})  system {a[0]:+.2f} [{a[1]:+.2f}, {a[2]:+.2f}]   "
              f"linker only {b[0]:+.2f} [{b[1]:+.2f}, {b[2]:+.2f}]")


if __name__ == "__main__":
    main()
