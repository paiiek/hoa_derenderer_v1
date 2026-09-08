#!/usr/bin/env python3
"""Third pre-registered test read (paper/SKELETON_v2.md, 2026-08-28): H1-H5.

Re-aggregation only. Pairs every arm window-by-window on (ids, offset_s),
prints paired mean with 95% and Bonferroni(m=5, alpha=0.01) percentile
bootstrap CIs (10^4, seed 0), paired median, tie-excluded sign wins, paired
angular error, and the k-hat confusion of the two-stage arm.

    python3 tools/nov_test_report.py
"""
import json
import math

import numpy as np

R = "runs/"
M = 5


def load(name, field="classic_cond"):
    d = json.load(open(R + name))
    return {(tuple(r["ids"]), round(r["offset_s"], 6)): r for r in d["rows"]}, field


def boot(d, alpha, n=10000, seed=0):
    rs = np.random.default_rng(seed)
    s = d[rs.integers(0, len(d), (n, len(d)))].mean(1)
    return float(np.percentile(s, 100 * alpha / 2)), float(np.percentile(s, 100 * (1 - alpha / 2)))


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def pair(a, b, mask=None):
    (ra, fa), (rb, fb) = a, b
    keys = [k for k in ra if k in rb]
    assert len(keys) == len(ra) == len(rb) == 160, (len(keys), len(ra), len(rb))
    if mask is not None:
        keys = [k for k in keys if mask(ra[k])]
    d = np.array([ra[k][fa]["si_sdr"] - rb[k][fb]["si_sdr"] for k in keys])
    ang = np.array([ra[k]["classic_deg"] - rb[k]["classic_deg"] for k in keys])
    return d, ang


def line(tag, d, ang, thr=0.0):
    mu = d.mean()
    lo, hi = boot(d, 0.05)
    blo, bhi = boot(d, 0.05 / M)
    w, l, t = int((d > 1e-9).sum()), int((d < -1e-9).sum()), int((np.abs(d) <= 1e-9).sum())
    alo, ahi = boot(ang, 0.05)
    print(f"{tag:<28} n={len(d):3d}  mean {mu:+.2f} [{lo:+.2f},{hi:+.2f}]  "
          f"Bonf(m={M}) [{blo:+.2f},{bhi:+.2f}]  median {np.median(d):+.2f}  "
          f"wins/losses/ties {w}/{l}/{t} ({100*w/max(w+l,1):.1f}%)  "
          f"angle {ang.mean():+.2f} [{alo:+.2f},{ahi:+.2f}]")
    return blo


def main():
    soft_k = load("b4_test_system.json")          # classic_cond = soft, all windows, pre-escalation
    hard_k = load("b4_test_esc.json")             # classic_cond = shipped hard gate
    a1 = load("b4_test_nov_bk3_soft.json")
    a2 = load("b4_test_nov_bk3_gated.json")
    a3 = load("b4_test_nov_bk2_soft.json")
    a4 = load("b4_test_nov_softglobal16.json")
    a5 = load("b4_test_nov_softlearn.json")

    print("arm means / medians (classic_cond SI-SDR):")
    for nm, (rows, f) in [("soft_knownk", soft_k), ("hard_knownk", hard_k), ("A1 bk3_soft", a1),
                          ("A2 bk3_gated", a2), ("A3 bk2_soft(d13)", a3), ("A4 softglobal16", a4),
                          ("A5 softlearn", a5)]:
        v = np.array([r[f]["si_sdr"] for r in rows.values()])
        g = np.array([r["classic_deg"] for r in rows.values()])
        print(f"  {nm:<18} mean {v.mean():+.2f}  median {np.median(v):+.2f}  angle median {np.median(g):.2f}")

    rows1 = a1[0]
    hits = sum(r["k_use"] == r["k"] for r in rows1.values())
    lo, hi = wilson(hits, 160)
    conf = {(k, kh): 0 for k in (2, 3) for kh in (1, 2, 3)}
    for r in rows1.values():
        conf[(r["k"], r["k_use"])] += 1
    print(f"\nA1 k-hat accuracy {hits}/160 = {100*hits/160:.1f}% [{100*lo:.1f}%, {100*hi:.1f}%]  "
          f"confusion k=2 -> {[conf[(2,j)] for j in (1,2,3)]}, k=3 -> {[conf[(3,j)] for j in (1,2,3)]}")
    r3 = a3[0]
    h3 = sum(r["k_use"] == r["k"] for r in r3.values())
    print(f"A3 (d13) k-hat accuracy {h3}/160 = {100*h3/160:.1f}%; counters agree on "
          f"{sum(rows1[k]['k_use'] == r3[k]['k_use'] for k in rows1)}/160 windows")

    print("\nPre-registered hypotheses (verdict on the Bonferroni CI):")
    b = line("H1 A1 - soft_knownk", *pair(a1, soft_k))
    print(f"   H1 non-inferiority (Bonf lower > -0.5): {'PASS' if b > -0.5 else 'FAIL'}")
    d, g = pair(a1, soft_k, lambda r: r["k_use"] == r["k"]); line("   ... counted right", d, g)
    d, g = pair(a1, soft_k, lambda r: r["k_use"] != r["k"]); line("   ... counted wrong", d, g)
    b = line("H2 A1 - A2", *pair(a1, a2)); print(f"   H2 soft>hard under blind k: {'PASS' if b > 0 else 'FAIL'}")
    b = line("H3 A1 - A3", *pair(a1, a3)); print(f"   H3 existence counter > d13: {'PASS' if b > 0 else 'FAIL'}")
    b = line("H4 A4 - soft_knownk", *pair(a4, soft_k)); print(f"   H4 smoothness prior: {'PASS' if b > 0 else 'FAIL'}")
    b = line("H5 A5 - soft_knownk", *pair(a5, soft_k)); print(f"   H5 learned weight: {'PASS' if b > 0 else 'FAIL'}")

    print("\nContext (not hypotheses):")
    line("A1 - hard_knownk", *pair(a1, hard_k))
    line("A2 - hard_knownk", *pair(a2, hard_k))
    line("A3 - hard_knownk", *pair(a3, hard_k))
    line("A4 - hard_knownk", *pair(a4, hard_k))
    line("A5 - hard_knownk", *pair(a5, hard_k))
    line("soft_knownk - hard_knownk", *pair(soft_k, hard_k))


if __name__ == "__main__":
    main()
