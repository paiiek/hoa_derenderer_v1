#!/usr/bin/env python3
"""N2 iteration 2, Run A: the GATED closed loop, by re-aggregation only.

Iterations of the closed loop are computed per window, so applying one
iteration to a subset of windows needs no new separator call: the gated arm is
exactly `classic_cond_iter[1]` on flagged windows and `classic_cond_iter[0]`
(which is bit-identical to the shipped soft arm) everywhere else. This script
does that arithmetic on `runs/b4_val_nov_closedloop.json` and nothing else.

Gates (both truth-free, both already in every row):
  classic_jitter_deg  -- the soft linker's own frame-to-frame jitter (X28)
  disagree_bart_deg   -- Bartlett-vs-MUSIC front-end disagreement, model-free
Budgets fixed by fraction before looking at any outcome: top 25%, top 40%.
Four configurations, all reported, Bonferroni m = 4.

    python3 tools/nov_closedloop_gate_report.py
"""
import numpy as np

from nov_closedloop_report import boot, load, pair

BUDGETS = (0.25, 0.40)
GATES = ("classic_jitter_deg", "disagree_bart_deg")
M = 4


def main():
    cl = load("b4_val_nov_closedloop.json")
    soft = load("b4_val_soft_all.json")
    hard = load("b4_val_nbmusic_dis.json")
    trip = pair(cl, soft, hard)
    n = len(trip)
    print(f"{n} paired val windows, re-aggregation only (no new separator calls)\n")

    d0 = np.array([c["classic_cond_iter"][0]["si_sdr"] - s["classic_cond"]["si_sdr"]
                   for c, s, _ in trip])
    print(f"additivity: max |iter0 - shipped soft| = {np.abs(d0).max():.2e} dB "
          f"-- unflagged windows are exact ties by construction\n")

    is_tgt = np.array([t[2]["classic_cond"]["si_sdr"] - t[1]["classic_cond"]["si_sdr"] > 1.0
                       for t in trip])
    print(f"target set (soft loses > 1 dB to hard20): n={int(is_tgt.sum())}\n")

    for g in GATES:
        stat = np.array([c[g] for c, _, _ in trip], float)
        for b in BUDGETS:
            thr = float(np.quantile(stat, 1.0 - b))
            flag = stat >= thr
            d = np.array([(c["classic_cond_iter"][1]["si_sdr"] if f
                           else c["classic_cond_iter"][0]["si_sdr"])
                          - s["classic_cond"]["si_sdr"]
                          for (c, s, _), f in zip(trip, flag)])
            ang = np.array([(c["classic_cond_iter"][1]["deg"] if f
                             else c["classic_cond_iter"][0]["deg"]) - s["classic_deg"]
                            for (c, s, _), f in zip(trip, flag)])
            mu, lo, hi = boot(d)
            _, blo, bhi = boot(d, alpha=0.05 / M)
            amu, alo, ahi = boot(ang)
            df = d[flag]
            caught = int((flag & is_tgt).sum())
            print(f"{g} top {int(b * 100)}%  (thr {thr:.4f}, {int(flag.sum())} flagged)")
            print(f"   vs soft, all {n}: mean {mu:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
                  f"Bonf(m={M}) [{blo:+.3f}, {bhi:+.3f}]  "
                  f"wins/losses {(d > 0).sum()}/{(d < 0).sum()}  "
                  f"angle {amu:+.3f} [{alo:+.3f}, {ahi:+.3f}] deg")
            print(f"   among flagged (n={len(df)}): mean {df.mean():+.3f}  "
                  f"median {np.median(df):+.3f}  "
                  f"wins/losses {(df > 0).sum()}/{(df < 0).sum()} "
                  f"= {100 * (df > 0).sum() / max((df != 0).sum(), 1):.1f}% of non-ties")
            print(f"   target-set recall: {caught}/{int(is_tgt.sum())} caught; "
                  f"their mean gain {d[flag & is_tgt].mean() if caught else 0:+.2f} dB; "
                  f"gate precision {100 * caught / max(int(flag.sum()), 1):.1f}%")
            k3 = np.array([c["k"] == 3 for c, _, _ in trip])
            print(f"   k=3 subset: mean {d[k3].mean():+.3f}  "
                  f"k=2 subset: mean {d[~k3].mean():+.3f}\n")

    # is either gate related to the target set at all?
    print("gate-vs-target association (does the gate know where the loop pays?)")
    for g in GATES:
        stat = np.array([c[g] for c, _, _ in trip], float)
        print(f"  {g}: median on target {np.median(stat[is_tgt]):.4f} vs "
              f"{np.median(stat[~is_tgt]):.4f} elsewhere; "
              f"rank-corr with the it1 gain "
              f"{np.corrcoef(np.argsort(np.argsort(stat)), np.argsort(np.argsort(np.array([c['classic_cond_iter'][1]['si_sdr'] - s['classic_cond']['si_sdr'] for c, s, _ in trip]))))[0, 1]:+.3f}")

    print("\nRule A (pre-stated): promotable only if the Bonferroni m=4 CI lower "
          "bound\nvs shipped soft is > 0 over all 160 AND sign wins > 50% among "
          "flagged windows.")


if __name__ == "__main__":
    main()
