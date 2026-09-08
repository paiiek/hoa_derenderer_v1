#!/usr/bin/env python3
"""N3: the learned association scorer against hard-20 and the shipped soft arm.

Pairs `b4_val_nov_softlearn.json` window-by-window with the two baselines (all
val, seed 0, the same 160 draws) and prints paired means with percentile
bootstrap CIs (10^4, seed 0), medians, sign counts and the paired angular error.

`classic_deg` is reported as prominently as SI-SDR here on purpose: the scorer
was trained on trajectory error and on nothing else, so the trajectory metric is
where its effect must show up first. A separation delta that does not have an
angular delta behind it would be noise, not a mechanism.

    python3 tools/nov_softlearn_report.py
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
    return (float(d.mean()), float(np.percentile(s, 100 * alpha / 2)),
            float(np.percentile(s, 100 * (1 - alpha / 2))))


def report(name_a, a, name_b, b):
    p = pair(a, b)
    d = np.array([x["classic_cond"]["si_sdr"] - y["classic_cond"]["si_sdr"]
                  for x, y in p])
    ang = np.array([x["classic_deg"] - y["classic_deg"] for x, y in p])
    mu, lo, hi = boot(d)
    amu, alo, ahi = boot(ang)
    print(f"{name_a} - {name_b}:")
    print(f"    SI-SDR  paired mean {mu:+.3f} [{lo:+.3f}, {hi:+.3f}] dB  "
          f"median {np.median(d):+.3f}  wins/losses {(d > 0).sum()}/{(d < 0).sum()}"
          f"  ({100 * (d > 0).mean():.1f}% wins)")
    print(f"    angle   paired mean {amu:+.3f} [{alo:+.3f}, {ahi:+.3f}] deg  "
          f"median {np.median(ang):+.3f}  "
          f"better/worse {(ang < 0).sum()}/{(ang > 0).sum()}")
    return d, ang


def main():
    runs = [("hard20", "b4_val_nbmusic_dis.json"),
            ("soft", "b4_val_soft_all.json"),
            ("softlearn", "b4_val_nov_softlearn.json")]
    rows = {}
    for nm, fn in runs:
        try:
            rows[nm] = load(fn)
        except FileNotFoundError:
            print(f"missing {fn}", file=sys.stderr)
            return 1
        v = np.array([r["classic_cond"]["si_sdr"] for r in rows[nm]])
        g = np.array([r["classic_deg"] for r in rows[nm]])
        print(f"{nm:10s} n={len(v):3d}  SI-SDR mean {v.mean():+.3f} "
              f"median {np.median(v):+.3f}   classic_deg mean {g.mean():.3f} "
              f"median {np.median(g):.3f}")
    print()
    report("softlearn", rows["softlearn"], "soft", rows["soft"])
    print()
    report("softlearn", rows["softlearn"], "hard20", rows["hard20"])
    print()
    # THE NULL CONTROL. `softlearn` reaches the linker through its own module
    # (tools/softlearn_arm.py), which re-implements the NaN fill and the control
    # grid interpolation that `classic_tracks` does for every other arm. If that
    # re-implementation differed anywhere, the delta above would be an artefact
    # of the code path rather than of the learned alpha. A scorer with a zero
    # residual IS the Cauchy weight, so this run must reproduce `soft` exactly.
    try:
        zero = load("b4_val_nov_softlearn_zero.json")
    except FileNotFoundError:
        print("null control b4_val_nov_softlearn_zero.json not present")
    else:
        d, a = report("softlearn(zero residual)", zero, "soft", rows["soft"])
        print(f"    -> max |SI-SDR difference| over windows: {np.abs(d).max():.2e} dB"
              f"   max |angle difference|: {np.abs(a).max():.2e} deg")
    print()
    # by source count, because the scorer's k feature makes this the first place
    # a real effect would be uneven
    p = pair(rows["softlearn"], rows["soft"])
    for kk in (2, 3):
        d = np.array([x["classic_cond"]["si_sdr"] - y["classic_cond"]["si_sdr"]
                      for x, y in p if x["k"] == kk])
        a = np.array([x["classic_deg"] - y["classic_deg"]
                      for x, y in p if x["k"] == kk])
        if len(d):
            print(f"  softlearn - soft, k={kk}: n={len(d)} "
                  f"SI-SDR mean {d.mean():+.3f} median {np.median(d):+.3f}  "
                  f"angle mean {a.mean():+.3f}")
    # ---- iteration 2 -------------------------------------------------------
    def opt(fn):
        try:
            return load(fn)
        except FileNotFoundError:
            return None

    seeds = {0: rows["softlearn"],
             1: opt("b4_val_nov_softlearn_s1.json"),
             2: opt("b4_val_nov_softlearn_s2.json")}
    if all(v is not None for v in seeds.values()):
        print("\n=== seed robustness (vs soft) ===")
        per = []
        for sd, r in seeds.items():
            d, a = report(f"softlearn seed {sd}", r, "soft", rows["soft"])
            per.append(d)
        m = np.mean([x.mean() for x in per])
        print(f"  3-seed mean of the paired means: {m:+.3f} dB   "
              f"positive seeds: {sum(x.mean() > 0 for x in per)}/3")
        # the mean ARM over the three seeds, window by window: what an ensemble
        # of the three scorers would be worth, and a variance-free read of the
        # effect
        stack = np.mean([x for x in per], axis=0)
        mu, lo, hi = boot(stack)
        print(f"  window-wise mean over seeds: {mu:+.3f} [{lo:+.3f}, {hi:+.3f}] dB"
              f"  wins/losses {(stack > 0).sum()}/{(stack < 0).sum()}")

    abl = {"no contention (feat 4)": opt("b4_val_nov_softlearn_noct.json"),
           "no peak score (feat 2,3)": opt("b4_val_nov_softlearn_nosc.json")}
    if all(v is not None for v in abl.values()):
        print("\n=== feature ablation (vs soft) ===")
        full = pair(rows["softlearn"], rows["soft"])
        fm = np.array([x["classic_cond"]["si_sdr"] - y["classic_cond"]["si_sdr"]
                       for x, y in full]).mean()
        for nm, r in abl.items():
            d, _ = report(nm, r, "soft", rows["soft"])
            print(f"    -> retains {100 * d.mean() / fm:.0f}% of the full "
                  f"scorer's {fm:+.3f} dB")

    gl = {4: opt("b4_val_nov_softlearnglobal_lam4.json"),
          8: opt("b4_val_nov_softlearnglobal_lam8.json"),
          16: opt("b4_val_nov_softlearnglobal_lam16.json")}
    sg4 = opt("b4_val_nov_softglobal_lam4.json")
    if gl[4] is not None:
        print("\n=== stack with N5 (softlearn -> global IRLS) ===")
        for lam, r in gl.items():
            if r is None:
                continue
            report(f"softlearnglobal lam={lam}", r, "soft", rows["soft"])
            report(f"softlearnglobal lam={lam}", r, "softlearn", rows["softlearn"])
            ctl = sg4 if lam == 4 else opt(f"b4_val_nov_softglobal_lam{lam}.json")
            if ctl is not None:
                report(f"softlearnglobal lam={lam}", r,
                       f"softglobal lam={lam}", ctl)
        for lam in (4, 8, 16):
            ctl = sg4 if lam == 4 else opt(f"b4_val_nov_softglobal_lam{lam}.json")
            if ctl is not None:
                report(f"softglobal lam={lam}", ctl, "soft", rows["soft"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
