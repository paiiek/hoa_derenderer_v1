#!/usr/bin/env python3
"""Pair `runs/val_burstiness.json` with the val SI-SDR runs and print X24.

    python3 tools/burstiness_report.py
"""
import json

import numpy as np
from scipy.stats import spearmanr

rng = np.random.default_rng(0)


def ci(d, B=10000):
    idx = rng.integers(0, len(d), (B, len(d)))
    s = d[idx].mean(1)
    return f"{d.mean():+.3f} [{np.percentile(s, 2.5):+.3f}, {np.percentile(s, 97.5):+.3f}]"


def key(r):
    return tuple(r["ids"]), round(r["offset_s"], 3)


def load(p):
    return {key(r): r for r in json.load(open(p))["rows"]}


def main():
    prof = json.load(open("runs/val_burstiness.json"))
    fps = prof["fps"]
    rows = prof["rows"]
    soft = load("runs/b4_val_soft_all.json")
    for arm, path in (("hard", "runs/b4_val_nbmusic_dis.json"),
                      ("hard180", "runs/b4_val_hard180.json")):
        base = load(path)
        m = [r for r in rows if key(r) in soft and key(r) in base]
        chk = max(abs(r[arm]["median"] - base[key(r)]["classic_deg"]) for r in m)
        dsi = np.array([soft[key(r)]["classic_cond"]["si_sdr"] - base[key(r)]["classic_cond"]["si_sdr"]
                        for r in m])
        print(f"\n== soft vs {arm}: n={len(m)}, replay check max|dmedian|={chk:.3f}, "
              f"dSI-SDR {ci(dsi)}")
        for st in ("median", "p90", "frac_bad", "longest_bad_run", "jitter"):
            h = np.array([r[arm][st] for r in m], float)
            s = np.array([r["soft"][st] for r in m], float)
            rho, p = spearmanr(s - h, dsi)
            print(f"  {st:16s} {arm} mean {h.mean():6.2f} soft mean {s.mean():6.2f}  "
                  f"paired {ci(s - h):32s} rho(dstat,dSI)={rho:+.3f} p={p:.1e}")
        lr = np.array([r[arm]["longest_bad_run"] for r in m]) / fps
        ls = np.array([r["soft"]["longest_bad_run"] for r in m]) / fps
        long = lr >= 1.0
        if long.sum() > 1:
            print(f"  windows with a >=1 s run above {prof['bad_deg']} deg: {int(long.sum())}; "
                  f"dSI there {ci(dsi[long])}, elsewhere {ci(dsi[~long])}; "
                  f"soft removes the run in {int((long & (ls < 1)).sum())}")
        else:
            print(f"  windows with a >=1 s run: {int(long.sum())} (no burst regime)")


if __name__ == "__main__":
    main()
