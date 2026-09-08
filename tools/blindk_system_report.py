#!/usr/bin/env python3
"""EX-4: the blind-k limitation measured at the SYSTEM operating point.

Sec. 6 reports the count-estimator limitation at the +0.55 dB linker-only
point (`b4_val_bk2_soft` vs `b4_val_bk2_gated`). This pairs the full system
(soft everywhere + jitter-gated AP-ML escalation, the configuration behind the
held-out +1.21 dB) under the same estimated k against the hard-gate arm under
estimated k, and against a hard-gate arm that also gets the escalation
(disagreement gate, 20 deg). Tuning split only; re-aggregation of the four
`b4_val_bk2_*.json` runs plus the known-k pair for scale.

    python3 tools/blindk_system_report.py
"""
import json

import numpy as np

R = "runs/"


def load(n):
    return json.load(open(R + n))["rows"]


def key(r):
    return (tuple(r["ids"]), round(r["offset_s"], 6))


def pair(a, b):
    ka = {key(r): r for r in a}
    p = [(ka[key(r)], r) for r in b if key(r) in ka]
    assert len(p) == len(a) == len(b), (len(p), len(a), len(b))
    return p


def boot(d, n=10000, seed=0):
    rs = np.random.default_rng(seed)
    s = d[rs.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def fmt(d):
    m, lo, hi = boot(d)
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}] median {np.median(d):+.2f} wins/losses {(d > 0).sum()}/{(d < 0).sum()} n={len(d)}"


def report(title, a, ka, b, kb, split=True):
    p = pair(a, b)
    d = np.array([x[ka]["si_sdr"] - y[kb]["si_sdr"] for x, y in p])
    print(f"{title}: {fmt(d)}")
    if split:
        ok = np.array([x["k_use"] == x["k"] for x, _ in p])
        print(f"    correctly counted: {fmt(d[ok])}")
        print(f"    miscounted:        {fmt(d[~ok])}")
    return d


def main():
    hard = load("b4_val_bk2_gated.json")
    soft = load("b4_val_bk2_soft.json")
    sysb = load("b4_val_bk2_system.json")
    hesc = load("b4_val_bk2_hardesc.json")
    # the counter is the same function in all four runs; check it agreed
    for nm, rows in (("soft", soft), ("system", sysb), ("hardesc", hesc)):
        p = pair(hard, rows)
        assert all(x["k_use"] == y["k_use"] for x, y in p), nm
    wrong = sum(r["k_use"] != r["k"] for r in hard)
    print(f"estimated k wrong on {wrong}/{len(hard)} windows (identical across the four runs)")
    print(f"system escalated {sum(bool(r.get('escalated')) for r in sysb)}/160, "
          f"hard+esc escalated {sum(bool(r.get('escalated')) for r in hesc)}/160")
    print()
    print("-- blind k, tuning split --")
    report("soft - hard (linker only, = Sec.6 row)", soft, "classic_cond", hard, "classic_cond")
    report("system - hard (soft + jitter-gated AP-ML vs shipped hard gate)", sysb, "classic_esc", hard, "classic_cond")
    report("system - hard+esc (both get AP-ML on their own gate)", sysb, "classic_esc", hesc, "classic_esc")
    report("hard+esc - hard (escalation alone under blind k)", hesc, "classic_esc", hard, "classic_cond")
    report("system - soft (escalation on top of soft under blind k)", sysb, "classic_esc", soft, "classic_cond")
    print()
    print("-- known k, tuning split, for scale --")
    hk = load("b4_val_nbmusic_dis.json")
    sk = load("b4_val_soft_jgate.json")
    ss = load("b4_val_soft_all.json")
    report("system - hard", sk, "classic_esc", hk, "classic_cond", split=False)
    report("soft - hard", ss, "classic_cond", hk, "classic_cond", split=False)
    for nm, rows, kk in (("hard blind", hard, "classic_cond"), ("system blind", sysb, "classic_esc"),
                         ("hard known", hk, "classic_cond"), ("system known", sk, "classic_esc")):
        v = np.array([r[kk]["si_sdr"] for r in rows])
        print(f"  arm {nm:13s} mean {v.mean():+.2f} median {np.median(v):+.2f}")


if __name__ == "__main__":
    main()
