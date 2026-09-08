#!/usr/bin/env python3
"""N5 iteration 2: the lam curve, and the gain split by reference motion.

Re-aggregation only -- every input is an existing val run JSON, nothing is
re-run and the test split is not touched.

  * lam curve: paired mean vs shipped soft and vs softfb for every lam tried,
    with a Bonferroni interval over the whole grid.
  * motion split: the softglobal-minus-soft gain by tercile of the reference
    trajectory's mean angular speed (`runs/val_refspeed.json`, tools/nov_speed.py).
  * burst split: the same gain on the X24 burst set (hard-20 windows carrying a
    >20 deg run of at least 1 s in `runs/val_burstiness.json`) vs the rest.

    python3 tools/nov_split_report.py
"""
import json

import numpy as np

LAMS = ["0.5", "1", "2", "4", "8", "16", "32", "64"]
SOFT = "runs/b4_val_soft_all.json"
SOFTFB = "runs/b4_val_softfb.json"
HARD = "runs/b4_val_nbmusic_dis.json"
BURST_FRAMES = 50           # 1 s at CTRL_FPS = 50, the X24 definition


def rows(p):
    return json.load(open(p))["rows"]


def key(r):
    return (tuple(r["ids"]), round(r["offset_s"], 6))


def lam_path(lam):
    return ("runs/b4_val_nov_softglobal.json" if lam == "1"
            else f"runs/b4_val_nov_softglobal_lam{lam}.json")


def delta(a, b):
    """SI-SDR difference a - b over the paired windows, ordered by b."""
    ka = {key(r): r for r in rows(a)}
    rb = rows(b)
    assert len(ka) == len(rb) == 160
    return (np.array([ka[key(r)]["classic_cond"]["si_sdr"]
                      - r["classic_cond"]["si_sdr"] for r in rb]),
            [key(r) for r in rb])


def boot(d, alpha=0.05):
    rs = np.random.default_rng(0)
    s = d[rs.integers(0, len(d), (10000, len(d)))].mean(1)
    return (float(d.mean()), float(np.percentile(s, 100 * alpha / 2)),
            float(np.percentile(s, 100 * (1 - alpha / 2))))


def line(tag, d, alpha=0.05):
    m, lo, hi = boot(d, alpha)
    w, l = int((d > 0).sum()), int((d < 0).sum())
    print(f"  {tag:34s} n={len(d):3d}  {m:+.3f} [{lo:+.3f},{hi:+.3f}]  "
          f"median {np.median(d):+.3f}  wins {w}/{l} "
          f"({100.0 * w / max(w + l, 1):.1f}%)")


def main():
    m = len(LAMS)
    print(f"lam curve (paired vs shipped soft; Bonferroni m={m})")
    curve = {}
    for lam in LAMS:
        d, _ = delta(lam_path(lam), SOFT)
        curve[lam] = float(d.mean())
        mu, lo, hi = boot(d)
        _, blo, bhi = boot(d, 0.05 / m)
        w = int((d > 0).sum())
        print(f"  lam={lam:>4s}  vs soft {mu:+.3f} [{lo:+.3f},{hi:+.3f}]  "
              f"Bonf [{blo:+.3f},{bhi:+.3f}]  wins {100.0 * w / len(d):.1f}%")
    print()
    print("lam curve (paired vs softfb)")
    for lam in LAMS:
        d, _ = delta(lam_path(lam), SOFTFB)
        mu, lo, hi = boot(d)
        print(f"  lam={lam:>4s}  vs softfb {mu:+.3f} [{lo:+.3f},{hi:+.3f}]")
    best = max(curve, key=curve.get)
    interior = best not in (LAMS[0], LAMS[-1])
    print(f"\nbest lam on the curve = {best} ({curve[best]:+.3f} dB); "
          f"{'INTERIOR' if interior else 'AT AN ENDPOINT -- lam is not bracketed'}")

    sp = {key(r): r["speed_deg_s"] for r in rows("runs/val_refspeed.json")}
    bz = {key(r): r["hard"]["longest_bad_run"] >= BURST_FRAMES
          for r in rows("runs/val_burstiness.json")}
    print(f"\nreference speed deg/s: median {np.median(list(sp.values())):.1f}  "
          f"terciles at {np.percentile(list(sp.values()), [100/3, 200/3]).round(1)}  "
          f"max {max(sp.values()):.1f}")
    print(f"X24 burst windows: {sum(bz.values())}/{len(bz)}")

    for lam in sorted({best, "4"}, key=lambda x: float(x)):
        d, ks = delta(lam_path(lam), SOFT)
        v = np.array([sp[k] for k in ks])
        q1, q2 = np.percentile(v, [100 / 3, 200 / 3])
        print(f"\nsoftglobal(lam={lam}) - soft, split by reference speed")
        line("slow tercile", d[v <= q1])
        line("medium tercile", d[(v > q1) & (v <= q2)])
        line("fast tercile", d[v > q2])
        print(f"  corr(speed, gain) = {np.corrcoef(v, d)[0, 1]:+.3f}")
        b = np.array([bz[k] for k in ks])
        line("X24 burst windows", d[b])
        line("non-burst windows", d[~b])


if __name__ == "__main__":
    main()
