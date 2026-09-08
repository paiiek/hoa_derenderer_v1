#!/usr/bin/env python3
"""Headroom gate: how much of the oracle-trajectory gap lives in a few windows?

The remaining gap on the shipped pipeline is `oracle_ref - classic_cond`
(SB16: +3.64 dB, rho=+0.796 against classical angular error, concentrated in the
top quartile). The method-paper bet is *selective escalation*: spend an expensive
tracker only on the hard windows. Before building that tracker we measure its
CEILING -- replace the classical trajectory with the ORACLE one on the selected
windows only, leave every other window exactly as shipped, and report the paired
dB against classic-everywhere.

Two families of selector are reported and they must not be confused:

  oracle selectors (gap, classic_deg) -- upper bound. They peek at the truth, so
    they answer only "is the loss localised?", never "can we find those windows?".
  observable selectors (k_use, sir_db, classic_filled) -- deployable. They use
    only what the pipeline already computes at test time, so their number is what
    a real escalation gate could get if its policy were this crude.

Paired bootstrap throughout. Never a difference of medians (this project got
burned by that four times).

    python3 tools/headroom.py [runs/b4_test_nbmusic.json] [--frac 0.25]
"""
import argparse
import json

import numpy as np

ORACLE, CLASSIC = "oracle_ref", "classic_cond"


def boot(x, rs=0, n=10000, stat=np.median):
    r = np.random.default_rng(rs)
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if not len(x):
        return float("nan"), float("nan"), float("nan")
    bs = stat(r.choice(x, (n, len(x)), replace=True), axis=1)
    return float(stat(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


# A sparse intervention leaves 75% of the paired differences at EXACTLY zero, so
# the paired MEDIAN is structurally 0 and says nothing. For "did escalation move
# the system" the statistic has to be the paired MEAN (total dB recovered) plus
# the arm's own median, which is how this paper quotes headline numbers. The
# paired median is still reported, restricted to the escalated windows, because
# that is where the intervention actually happened.
mean = lambda a, axis=None: np.mean(a, axis=axis)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default="runs/b4_test_nbmusic.json")
    ap.add_argument("--frac", type=float, default=0.25,
                    help="fraction of windows escalated to the oracle trajectory")
    args = ap.parse_args()

    rows = json.load(open(args.path))["rows"]
    cl = np.array([r[CLASSIC]["si_sdr"] for r in rows], float)
    orc = np.array([r[ORACLE]["si_sdr"] for r in rows], float)
    gap = orc - cl
    n = len(rows)
    n_esc = max(1, int(round(args.frac * n)))

    full = boot(gap, stat=mean)
    full_med = boot(gap)
    print(f"{args.path}  n={n}  escalating {n_esc} windows ({args.frac:.0%})\n")
    print(f"full oracle everywhere -- paired MEAN {full[0]:+.2f} dB "
          f"[{full[1]:+.2f}, {full[2]:+.2f}]  |  paired median "
          f"{full_med[0]:+.2f} [{full_med[1]:+.2f}, {full_med[2]:+.2f}]")
    print(f"arm medians: classic_cond {np.median(cl):+.2f} dB, "
          f"oracle_ref {np.median(orc):+.2f} dB\n")

    # --- selector signals. Higher = escalate first.
    sel = {
        "[oracle] gap itself": gap,
        "[oracle] classical angular error (deg)":
            np.array([r["classic_deg"] for r in rows], float),
        "[observable] k_use==3, then low SIR":
            np.array([(1e3 if r["k_use"] >= 3 else 0.0) - r["sir_db"] for r in rows]),
        "[observable] low SIR alone":
            np.array([-r["sir_db"] for r in rows], float),
        "[observable] classical NaN-filled frames":
            np.array([r["classic_filled"] for r in rows], float),
        # only present in runs made after the headroom gate added them
        **({"[observable] head-vs-classic disagreement":
            np.array([r["disagree_deg"] for r in rows], float),
            "[observable] disagreement, one perm per window":
            np.array([r["disagree_deg_scene"] for r in rows], float),
            "[observable] classical jitter":
            np.array([r["classic_jitter_deg"] for r in rows], float),
            "[observable] disagreement, k=3 windows first":
            np.array([(1e3 if r["k_use"] >= 3 else 0.0) + r["disagree_deg"]
                      for r in rows], float)}
           if "disagree_deg" in rows[0] else {}),
        # the same gate with NO learned model anywhere in it
        **({"[observable, model-free] bartlett-vs-nbmusic disagreement":
            np.array([r["disagree_bart_deg"] for r in rows], float),
            "[observable, model-free] same, one perm per window":
            np.array([r["disagree_bart_deg_scene"] for r in rows], float)}
           if "disagree_bart_deg" in rows[0] else {}),
        "[control] random":
            np.random.default_rng(0).permutation(n).astype(float),
    }

    print("| selector | paired MEAN dB [95% CI] | % of full gap | arm median | "
          "paired median ON escalated | hit-rate |")
    print("|---|---|---|---|---|---|")
    truth = set(np.argsort(-gap)[:n_esc].tolist())
    for name, sig in sel.items():
        s = np.nan_to_num(np.asarray(sig, float), nan=-np.inf)
        if np.nanstd(s) == 0:
            # a constant signal is not a selector; reporting it would print the
            # index order dressed up as a result (this is what `classic_jitter`
            # did -- the classical arm never NaN-fills on this corpus)
            print(f"| {name} | DEGENERATE (constant signal) | | | | |")
            continue
        # ties broken deterministically by index so reruns agree
        idx = np.lexsort((np.arange(n), -s))[:n_esc]
        mask = np.zeros(n, bool)
        mask[idx] = True
        esc = np.where(mask, orc, cl)          # oracle only on the selected windows
        d = boot(esc - cl, stat=mean)
        on = boot(gap[mask])                   # where the intervention happened
        frac = 100.0 * d[0] / full[0] if np.isfinite(full[0]) and full[0] else float("nan")
        hit = 100.0 * len(truth & set(idx.tolist())) / n_esc
        print(f"| {name} | {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}] | {frac:5.1f}% | "
              f"{np.median(esc):+.2f} | {on[0]:+.2f} [{on[1]:+.2f}, {on[2]:+.2f}] | "
              f"{hit:4.0f}% |")

    # --- concentration: quartiles of the gap, as SB16 reported them
    q = np.argsort(-gap)
    print("\nquartile of the gap (hardest first):")
    for i in range(4):
        part = gap[q[i * n // 4:(i + 1) * n // 4]]
        print(f"  Q{i + 1}: median {np.median(part):+6.2f} dB  "
              f"(share of summed gap {100 * part.sum() / gap.sum():4.1f}%)")

    # --- is the best deployable gate better than spending the same budget at
    # random? A single random draw is not a control -- this project has been
    # fooled by one-draw comparisons before. Permutation null + a paired
    # bootstrap where both gates are applied to the SAME resample.
    if "disagree_deg" in rows[0]:
        sig = np.array([r["disagree_deg"] for r in rows], float)
        idx = np.lexsort((np.arange(n), -np.nan_to_num(sig, nan=-np.inf)))[:n_esc]
        m = np.zeros(n, bool)
        m[idx] = True
        obs = float((np.where(m, orc, cl) - cl).mean())
        rng = np.random.default_rng(0)
        null = np.array([gap[rng.choice(n, n_esc, replace=False)].sum() / n
                         for _ in range(20000)])
        b = []
        for _ in range(10000):
            r_ = rng.integers(0, n, n)
            g, mm = gap[r_], m[r_]
            rm = np.zeros(n, bool)
            rm[rng.choice(n, n_esc, replace=False)] = True
            b.append((g * mm).mean() - (g * rm).mean())
        b = np.array(b)
        print(f"\nbest deployable gate (head-vs-classic disagreement) vs the "
              f"same budget spent at random:")
        print(f"  observed {obs:+.2f} dB | random null {null.mean():+.2f} "
              f"[{np.percentile(null, 2.5):+.2f}, {np.percentile(null, 97.5):+.2f}]"
              f" | permutation p = {(null >= obs).mean():.4f}")
        print(f"  paired bootstrap gated - random: {np.median(b):+.2f} dB "
              f"[{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]")

    print("\nreading: the oracle rows bound what ANY escalation tracker can win;"
          "\nthe observable rows are what this pipeline's existing signals already buy.")


if __name__ == "__main__":
    main()
