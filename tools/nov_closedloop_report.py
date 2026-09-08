#!/usr/bin/env python3
"""N2: the closed-loop EM arm against its open-loop self, tuning split only.

Pairs `b4_val_nov_closedloop.json` window-by-window with the shipped soft run
and the hard-20 base run (all val, same seed, same 160 draws) and prints, per
EM iteration, the paired mean with a percentile-bootstrap CI (10^4, seed 0),
the median, sign counts and the paired angular error. Iteration 0 of the
closed-loop run IS the shipped soft arm and is checked to be bit-identical --
if that check fails the loop is not additive and nothing below means anything.

Splits: by k, and by the windows where the shipped soft linker LOST more than
1 dB to the hard gate. Those are the windows the loop was built for, and a
direction that only helps on average by helping where soft already won would
be answering a different question. Re-aggregation only.

    python3 tools/nov_closedloop_report.py
"""
import json
import sys

import numpy as np

R = "runs/"


def load(name):
    return json.load(open(R + name))["rows"]


def key(r):
    return (tuple(r["ids"]), round(r["offset_s"], 6))


def pair(*runs):
    maps = [{key(r): r for r in rows} for rows in runs]
    ks = set(maps[0])
    for m in maps[1:]:
        ks &= set(m)
    ks = sorted(ks)
    return [tuple(m[k] for m in maps) for k in ks]


def boot(d, n=10000, seed=0, alpha=0.05):
    d = np.asarray(d, float)
    rs = np.random.default_rng(seed)
    s = d[rs.integers(0, len(d), (n, len(d)))].mean(1)
    return (float(d.mean()), float(np.percentile(s, 100 * alpha / 2)),
            float(np.percentile(s, 100 * (1 - alpha / 2))))


def line(name, d, ang=None):
    mu, lo, hi = boot(d)
    d = np.asarray(d)
    txt = (f"{name:34s} n={len(d):3d} paired mean {mu:+.2f} [{lo:+.2f}, {hi:+.2f}]  "
           f"median {np.median(d):+.2f}  wins/losses {(d > 0).sum()}/{(d < 0).sum()}")
    if ang is not None:
        amu, alo, ahi = boot(ang)
        txt += f"  angle {amu:+.2f} [{alo:+.2f}, {ahi:+.2f}] deg"
    print(txt)
    return mu, lo, hi


def main():
    cl = load("b4_val_nov_closedloop.json")
    soft = load("b4_val_soft_all.json")
    hard = load("b4_val_nbmusic_dis.json")
    n_it = len(cl[0]["classic_cond_iter"]) - 1
    trip = pair(cl, soft, hard)
    print(f"{len(cl)} closed-loop rows, {len(trip)} paired with soft and hard20, "
          f"{n_it} EM iterations\n")

    # additivity: iteration 0 must BE the shipped arm
    d0 = np.array([c["classic_cond_iter"][0]["si_sdr"] - s["classic_cond"]["si_sdr"]
                   for c, s, _ in trip])
    print(f"additivity check: max |iter0 - shipped soft| = {np.abs(d0).max():.2e} dB "
          f"({'IDENTICAL' if np.abs(d0).max() < 1e-9 else 'NOT ADDITIVE -- STOP'})\n")

    print("arm means")
    for nm, rows in (("hard20", hard), ("soft", soft)):
        v = np.array([r["classic_cond"]["si_sdr"] for r in rows])
        g = np.array([r["classic_deg"] for r in rows])
        print(f"  {nm:10s} mean {v.mean():+.2f} median {np.median(v):+.2f} "
              f"angle median {np.median(g):.2f}")
    for i in range(n_it + 1):
        v = np.array([r["classic_cond_iter"][i]["si_sdr"] for r in cl])
        g = np.array([r["classic_cond_iter"][i]["deg"] for r in cl])
        print(f"  closed-loop it{i} mean {v.mean():+.2f} median {np.median(v):+.2f} "
              f"angle median {np.median(g):.2f}")
    print()

    print("vs shipped soft (the plan's N2 baseline)")
    for i in range(1, n_it + 1):
        d = [c["classic_cond_iter"][i]["si_sdr"] - s["classic_cond"]["si_sdr"]
             for c, s, _ in trip]
        a = [c["classic_cond_iter"][i]["deg"] - s["classic_deg"] for c, s, _ in trip]
        line(f"  it{i} - soft", d, a)
    print("\nvs hard20")
    for i in range(1, n_it + 1):
        d = [c["classic_cond_iter"][i]["si_sdr"] - h["classic_cond"]["si_sdr"]
             for c, _, h in trip]
        a = [c["classic_cond_iter"][i]["deg"] - h["classic_deg"] for c, _, h in trip]
        line(f"  it{i} - hard20", d, a)

    print("\nby k, vs shipped soft")
    for kk in (2, 3):
        sub = [t for t in trip if t[0]["k"] == kk]
        if not sub:
            continue
        for i in range(1, n_it + 1):
            d = [c["classic_cond_iter"][i]["si_sdr"] - s["classic_cond"]["si_sdr"]
                 for c, s, _ in sub]
            line(f"  k={kk} it{i} - soft", d)

    # the target set: where soft LOST more than 1 dB to the hard gate
    is_tgt = [t[2]["classic_cond"]["si_sdr"] - t[1]["classic_cond"]["si_sdr"] > 1.0
              for t in trip]
    tgt = [t for t, m in zip(trip, is_tgt) if m]
    print(f"\nTARGET SET -- windows where soft lost > 1 dB to hard20 (n={len(tgt)}, "
          f"{100 * len(tgt) / max(len(trip), 1):.0f}% of val)")
    if tgt:
        for i in range(1, n_it + 1):
            d = [c["classic_cond_iter"][i]["si_sdr"] - s["classic_cond"]["si_sdr"]
                 for c, s, _ in tgt]
            a = [c["classic_cond_iter"][i]["deg"] - s["classic_deg"] for c, s, _ in tgt]
            line(f"  it{i} - soft", d, a)
        n3 = sum(1 for t in tgt if t[0]["k"] == 3)
        print(f"  ({n3}/{len(tgt)} of the target windows are k=3)")

    # complement, so a gain on the target set cannot hide a loss elsewhere
    rest = [t for t, m in zip(trip, is_tgt) if not m]
    print(f"\nCOMPLEMENT (n={len(rest)})")
    for i in range(1, n_it + 1):
        d = [c["classic_cond_iter"][i]["si_sdr"] - s["classic_cond"]["si_sdr"]
             for c, s, _ in rest]
        line(f"  it{i} - soft", d)

    print("\nDecision rule (PLAN_NOVELTY_2026-08-28): promotable only if the paired-"
          "mean CI\nlower bound vs shipped soft is > 0 AND sign wins > 50%.")


if __name__ == "__main__":
    main()
