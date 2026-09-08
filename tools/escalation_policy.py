#!/usr/bin/env python3
"""Choose the escalation policy on val, then read test once.

The rule this project already lives by (k_sub, SB14/P3): a knob that is chosen by
looking at test is a knob fitted to test. The escalation gate has two of them --
the disagreement threshold and the AP-ML refinement radius -- so both are picked
here, on val, and the test split is read a single time with the winner.

    python3 tools/escalation_policy.py --val runs/b4_val_nbmusic_dis.json
    python3 tools/escalation_policy.py --val ... --test runs/b4_test_esc.json

What it reports, in the order a reviewer asks for it:

  1. does the LOCALISATION finding replicate on val at all (SB23 was test-only)?
  2. what threshold does a given escalation budget correspond to, in degrees?
  3. is the gate just a k=3 detector wearing a different hat?
  4. the negative control -- escalate the EASIEST windows and confirm it buys ~0
  5. what the escalation actually bought, paired, and what it cost in seconds
"""
import argparse
import json

import numpy as np

ORACLE, CLASSIC, ESC = "oracle_ref", "classic_cond", "classic_esc"


def boot(x, rs=0, n=10000, stat=np.mean):
    r = np.random.default_rng(rs)
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if not len(x):
        return float("nan"), float("nan"), float("nan")
    bs = stat(r.choice(x, (n, len(x)), replace=True), axis=1)
    return float(stat(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def load(p):
    return json.load(open(p))["rows"]


def localisation(rows, tag):
    cl = np.array([r[CLASSIC]["si_sdr"] for r in rows])
    orc = np.array([r[ORACLE]["si_sdr"] for r in rows])
    gap = orc - cl
    n = len(rows)
    full = boot(gap)
    q = np.argsort(-gap)
    share = [100 * gap[q[i * n // 4:(i + 1) * n // 4]].sum() / gap.sum() for i in range(4)]
    print(f"[{tag}] n={n}  whole gap (paired mean) {full[0]:+.2f} dB "
          f"[{full[1]:+.2f}, {full[2]:+.2f}]")
    print(f"[{tag}] quartile share of the gap: "
          + " / ".join(f"{s:.1f}%" for s in share))
    if "disagree_deg" in rows[0]:
        from scipy.stats import spearmanr
        d = np.array([r["disagree_deg"] for r in rows])
        rho, p = spearmanr(d, gap)
        print(f"[{tag}] rho(gap, disagreement) = {rho:+.3f}  p={p:.2g}")
    return gap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", default="runs/b4_val_nbmusic_dis.json")
    ap.add_argument("--test", default=None)
    ap.add_argument("--frac", type=float, nargs="+", default=[0.10, 0.25, 0.40])
    args = ap.parse_args()

    val = load(args.val)
    gap = localisation(val, "val")
    d = np.array([r["disagree_deg"] for r in val])
    n = len(val)

    print("\n--- escalation budget -> threshold, chosen on VAL only")
    print("| budget | disagreement thresh (deg) | oracle-gate ceiling | share of gate that is k=3 |")
    print("|---|---|---|---|")
    k3 = np.array([r["k_use"] >= 3 for r in val])
    for f in args.frac:
        ne = max(1, int(round(f * n)))
        thr = float(np.sort(d)[::-1][ne - 1])
        m = d >= thr
        ceil = (gap * m).mean()
        print(f"| {f:.0%} | {thr:.1f} | {ceil:+.2f} dB | {100 * k3[m].mean():.0f}% "
              f"(base rate {100 * k3.mean():.0f}%) |")

    # the gate is only interesting if it is not the source count in disguise
    if k3.any() and not k3.all():
        from scipy.stats import spearmanr
        print(f"\ngate vs count: rho(disagreement, k_use) = "
              f"{spearmanr(d, k3.astype(float))[0]:+.3f}; "
              f"rho(gap, disagreement) WITHIN k=3 windows = "
              f"{spearmanr(d[k3], gap[k3])[0]:+.3f} (n={int(k3.sum())})")

    if args.test is None:
        print("\n(no --test given: policy only. Read test ONCE, with the chosen row.)")
        return

    rows = load(args.test)
    if ESC not in rows[0]:
        print(f"\n{args.test} has no escalation arm -- run with --escalate-thresh")
        return
    localisation(rows, "test")
    cl = np.array([r[CLASSIC]["si_sdr"] for r in rows])
    es = np.array([r[ESC]["si_sdr"] for r in rows])
    orc = np.array([r[ORACLE]["si_sdr"] for r in rows])
    m = np.array([r.get("escalated", False) for r in rows])
    print(f"\n--- ESCALATION on test: {m.sum()}/{len(rows)} windows "
          f"({100 * m.mean():.0f}%) took the expensive path")
    dd = boot(es - cl)
    print(f"paired mean escalated - shipped: {dd[0]:+.2f} dB [{dd[1]:+.2f}, {dd[2]:+.2f}]")
    if m.any():
        on = boot((es - cl)[m], stat=np.median)
        print(f"  on the escalated windows only (paired median): "
              f"{on[0]:+.2f} dB [{on[1]:+.2f}, {on[2]:+.2f}]")
        ceil = boot((orc - cl)[m])
        got = dd[0] / ceil[0] * 100 if ceil[0] else float("nan")
        print(f"  oracle ceiling on those same windows: {ceil[0]:+.2f} dB "
              f"=> AP-ML realises {got:.0f}% of what a perfect tracker would")
    print(f"arm medians: shipped {np.median(cl):+.2f} | escalated {np.median(es):+.2f} "
          f"| oracle {np.median(orc):+.2f}")
    # ON THE ESCALATED WINDOWS ONLY. Over all windows this median is structurally
    # zero -- 75% of the rows were never touched -- and the first version of this
    # tool duly printed "+0.00 [+0.00, +0.00]", which reads as "the expensive path
    # changed nothing" when in fact every escalated window changed.
    if m.any():
        da = np.array([r["classic_esc_deg"] - r["classic_deg"] for r in rows])[m]
        a_mean, a_med = boot(da), boot(da, stat=np.median)
        print(f"angular error on escalated windows, escalated - shipped: "
              f"mean {a_mean[0]:+.2f} deg [{a_mean[1]:+.2f}, {a_mean[2]:+.2f}], "
              f"median {a_med[0]:+.2f}")
        ds = (es - cl)[m]
        print(f"  dB on those windows: mean {ds.mean():+.2f}, median "
              f"{np.median(ds):+.2f}, range {ds.min():+.2f} .. {ds.max():+.2f} "
              f"-- a high-variance lever, not a uniform one")

    # negative control: same budget spent on the EASIEST windows
    dts = np.array([r["disagree_deg"] for r in rows])
    ne = int(m.sum())
    easy = np.zeros(len(rows), bool)
    easy[np.argsort(dts)[:ne]] = True
    print(f"\nnegative control (same budget, EASIEST windows, oracle-substituted): "
          f"{boot((orc - cl) * easy)[0]:+.2f} dB")

    sec = [r["esc_seconds"] for r in rows if "esc_seconds" in r]
    if sec:
        print(f"\ncost: AP-ML front end {np.median(sec):.1f} s/window on "
              f"{len(sec)} windows; amortised over all {len(rows)} windows that is "
              f"{np.sum(sec) / len(rows):.1f} s/window of extra compute.")


if __name__ == "__main__":
    main()
