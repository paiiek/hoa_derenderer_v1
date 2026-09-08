#!/usr/bin/env python3
"""N2 iteration 2, Run B: context-pooled masked covariance (--closed-loop-ctx 1).

Pairs `b4_val_nov_closedloop2.json` (N=1, binary mask, ctx=1) with the shipped
soft run, the hard-20 base run, and the un-pooled iteration-1 run so the fix is
measured against BOTH the arm it must beat and the version it was meant to
repair. Same estimator everywhere: 10^4 percentile bootstrap, seed 0.
Re-aggregation only.

    PYTHONPATH=tools python3 tools/nov_closedloop2_report.py
"""
import numpy as np

from nov_closedloop_report import boot, load, pair


def rep(name, d, ang=None):
    mu, lo, hi = boot(d)
    d = np.asarray(d)
    s = (f"{name:30s} n={len(d):3d} mean {mu:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
         f"median {np.median(d):+.3f}  wins/losses {(d > 0).sum()}/{(d < 0).sum()}")
    if ang is not None:
        amu, alo, ahi = boot(ang)
        s += f"  angle {amu:+.3f} [{alo:+.3f}, {ahi:+.3f}] deg"
    print(s)


def main():
    ctx = load("b4_val_nov_closedloop2.json")
    old = load("b4_val_nov_closedloop.json")
    soft = load("b4_val_soft_all.json")
    hard = load("b4_val_nbmusic_dis.json")
    q = pair(ctx, soft, hard, old)
    print(f"{len(q)} paired val windows (ctx=1 / soft / hard20 / ctx=0)\n")

    d0 = np.array([c["classic_cond_iter"][0]["si_sdr"] - s["classic_cond"]["si_sdr"]
                   for c, s, _, _ in q])
    print(f"additivity: max |iter0 - shipped soft| = {np.abs(d0).max():.2e} dB\n")

    print("arm means")
    for nm, v in (("hard20", [h["classic_cond"]["si_sdr"] for _, _, h, _ in q]),
                  ("soft", [s["classic_cond"]["si_sdr"] for _, s, _, _ in q]),
                  ("ctx=0 it1", [o["classic_cond_iter"][1]["si_sdr"] for _, _, _, o in q]),
                  ("ctx=1 it1", [c["classic_cond_iter"][1]["si_sdr"] for c, _, _, _ in q])):
        v = np.array(v)
        print(f"  {nm:10s} mean {v.mean():+.3f} median {np.median(v):+.3f}")
    print()

    g_ctx = np.array([c["classic_cond_iter"][1]["si_sdr"] - s["classic_cond"]["si_sdr"]
                      for c, s, _, _ in q])
    g_old = np.array([o["classic_cond_iter"][1]["si_sdr"] - s["classic_cond"]["si_sdr"]
                      for _, s, _, o in q])
    a_ctx = np.array([c["classic_cond_iter"][1]["deg"] - s["classic_deg"]
                      for c, s, _, _ in q])
    kk = np.array([c["k"] for c, _, _, _ in q])
    is_tgt = np.array([h["classic_cond"]["si_sdr"] - s["classic_cond"]["si_sdr"] > 1.0
                       for _, s, h, _ in q])

    print("ctx=1 it1 vs shipped soft (the plan's headline rule)")
    rep("  overall", g_ctx, a_ctx)
    print("\nby k -- rule B is about this line")
    for k in (2, 3):
        rep(f"  k={k} ctx=1 - soft", g_ctx[kk == k])
        rep(f"  k={k} ctx=0 - soft (it1)", g_old[kk == k])
    print(f"\nTARGET SET (soft loses > 1 dB to hard20, n={int(is_tgt.sum())})")
    rep("  ctx=1 - soft", g_ctx[is_tgt])
    rep("  ctx=0 - soft", g_old[is_tgt])
    print("\ndoes pooling change anything at all?")
    rep("  ctx=1 - ctx=0 (both it1)", g_ctx - g_old)
    for k in (2, 3):
        rep(f"  k={k} ctx=1 - ctx=0", (g_ctx - g_old)[kk == k])
    print("\nRule B (pre-stated): the fix works on its own terms if the k=3 paired "
          "mean\nvs soft is no longer negative -- CI lower bound above -0.42 AND "
          "point estimate >= 0.\nHeadline promotion still needs the plan's "
          "original rule over all 160.")


if __name__ == "__main__":
    main()
