#!/usr/bin/env python3
"""EX-2: the real JPDA arm against its siblings, tuning split only.

Pairs `b4_val_softjpda.json` window-by-window with the hard-20 base run, the
shipped soft run and the PDA-shaped run (all val, same seed, same 160 draws),
and prints paired means with percentile-bootstrap CIs (10^4, seed 0), the
Bonferroni-corrected CI at alpha=0.05/7 (the six Table 2 comparisons plus this
one), sign counts and the paired angular error. Re-aggregation only.

    python3 tools/assoc_jpda_report.py
"""
import json
import sys

import numpy as np

R = "runs/"


def load(name):
    return json.load(open(R + name))["rows"]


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
    return float(d.mean()), float(np.percentile(s, 100 * alpha / 2)), float(np.percentile(s, 100 * (1 - alpha / 2)))


def report(name_a, a, name_b, b, m=7):
    p = pair(a, b)
    d = np.array([x["classic_cond"]["si_sdr"] - y["classic_cond"]["si_sdr"] for x, y in p])
    ang = np.array([x["classic_deg"] - y["classic_deg"] for x, y in p])
    mu, lo, hi = boot(d)
    _, blo, bhi = boot(d, alpha=0.05 / m)
    amu, alo, ahi = boot(ang)
    print(f"{name_a} - {name_b}: paired mean {mu:+.2f} [{lo:+.2f}, {hi:+.2f}]  "
          f"Bonferroni(m={m}) [{blo:+.2f}, {bhi:+.2f}]  median {np.median(d):+.2f}  "
          f"wins/losses {(d > 0).sum()}/{(d < 0).sum()}  angle {amu:+.2f} [{alo:+.2f}, {ahi:+.2f}] deg")
    return d


def main():
    hard = load("b4_val_nbmusic_dis.json")
    soft = load("b4_val_soft_all.json")
    pda = load("b4_val_softpda.json")
    jpda = load("b4_val_softjpda.json")
    for nm, rows in (("hard20", hard), ("soft", soft), ("pda", pda), ("jpda", jpda)):
        v = np.array([r["classic_cond"]["si_sdr"] for r in rows])
        g = np.array([r["classic_deg"] for r in rows])
        print(f"{nm:6s} arm mean {v.mean():+.2f} median {np.median(v):+.2f}  angle median {np.median(g):.2f}")
    print()
    report("jpda", jpda, "hard20", hard)
    report("soft", soft, "jpda", jpda)
    report("jpda", jpda, "pda", pda)
    report("soft", soft, "pda", pda)
    # where does jpda differ from pda: by k
    p = pair(jpda, pda)
    for kk in (2, 3):
        d = np.array([x["classic_cond"]["si_sdr"] - y["classic_cond"]["si_sdr"] for x, y in p if x["k"] == kk])
        print(f"  jpda - pda, k={kk}: n={len(d)} mean {d.mean():+.2f} median {np.median(d):+.2f}")
    p = pair(soft, jpda)
    for kk in (2, 3):
        d = np.array([x["classic_cond"]["si_sdr"] - y["classic_cond"]["si_sdr"] for x, y in p if x["k"] == kk])
        print(f"  soft - jpda, k={kk}: n={len(d)} mean {d.mean():+.2f} median {np.median(d):+.2f}")


if __name__ == "__main__":
    main()
