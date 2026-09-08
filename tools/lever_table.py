#!/usr/bin/env python3
"""Compare tracker levers against the pre-registered escalation arm, on val.

Every lever here changes ONLY what happens inside a window the truth-free gate
already flagged. The gate, the budget, the seed and the shipped arm are held
fixed, so a lever run and the baseline run are paired window by window and the
difference between them is the tracker and nothing else.

What it prints, and why each line is there:

  * a PAIRING CHECK first. If the shipped arm moved between two runs they are not
    paired and every number below is meaningless -- this project has already been
    burnt once by comparing arms that were not the same measurement, so the tool
    refuses rather than warns.
  * paired mean over ALL windows (what the escalation buys the system), because
    on a sparse intervention the all-window median is structurally zero.
  * the escalated windows' own median, because a mean is hostage to the tail and
    the levers here are known to be high-variance.
  * lever MINUS the pre-registered AP-ML, on the escalated windows only. That is
    the only quantity that says whether the lever is worth reporting.
  * angular error, which for this corpus has been the more honest of the two.

Nothing here is allowed to touch test. Levers are chosen on val; the winner (if
any) is carried to test in a single pre-registered read, as SB24 was.

    python3 tools/lever_table.py --base runs/b4_val_esc_mv15q.json \\
        --lever ctx2=runs/b4_val_esc_ctx2.json ...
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


def arm(rows, key):
    return np.array([r[key]["si_sdr"] for r in rows], float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="runs/b4_val_esc_mv15q.json",
                    help="the pre-registered escalation run the levers are "
                         "measured against (same gate, same budget)")
    ap.add_argument("--lever", nargs="+", default=[],
                    help="name=path pairs")
    args = ap.parse_args()

    base = json.load(open(args.base))["rows"]
    cl = arm(base, CLASSIC)
    orc = arm(base, ORACLE)
    m0 = np.array([r.get("escalated", False) for r in base])
    es0 = arm(base, ESC)

    print(f"baseline {args.base}: {int(m0.sum())}/{len(base)} escalated")
    d0 = boot(es0 - cl)
    a0 = boot(np.array([r["classic_esc_deg"] - r["classic_deg"] for r in base])[m0])
    print(f"  paired mean vs shipped {d0[0]:+.2f} dB [{d0[1]:+.2f}, {d0[2]:+.2f}]"
          f" | angle on escalated {a0[0]:+.2f} deg")
    ceil = boot((orc - cl)[m0])
    print(f"  oracle ceiling on those windows {ceil[0]:+.2f} dB\n")

    print("| lever | escalated | paired mean vs shipped (dB) | esc-window median (dB) "
          "| vs pre-registered AP-ML (dB) | angle vs shipped (deg) | ceiling realised |")
    print("|---|---|---|---|---|---|---|")
    row0 = (f"| **[pre-reg] AP-ML** | {int(m0.sum())} | **{d0[0]:+.2f} "
            f"[{d0[1]:+.2f}, {d0[2]:+.2f}]** | "
            f"{boot((es0 - cl)[m0], stat=np.median)[0]:+.2f} | -- | "
            f"{a0[0]:+.2f} | {100 * d0[0] / ceil[0]:.0f}% |")
    print(row0)

    for spec in args.lever:
        name, path = spec.split("=", 1)
        rows = json.load(open(path))["rows"]
        if len(rows) != len(base):
            print(f"| {name} | UNPAIRED: {len(rows)} rows vs {len(base)} | | | | | |")
            continue
        clx = arm(rows, CLASSIC)
        drift = float(np.nanmax(np.abs(clx - cl)))
        mx = np.array([r.get("escalated", False) for r in rows])
        if drift > 1e-6 or not np.array_equal(mx, m0):
            print(f"| {name} | **NOT PAIRED** (shipped arm max drift {drift:.3g} dB, "
                  f"gate sets equal={np.array_equal(mx, m0)}) -- refusing to score | "
                  "| | | | |")
            continue
        es = arm(rows, ESC)
        d = boot(es - cl)
        med = boot((es - cl)[m0], stat=np.median)
        vs = boot((es - es0)[m0])
        ang = boot(np.array([r["classic_esc_deg"] - r["classic_deg"] for r in rows])[m0])
        print(f"| {name} | {int(mx.sum())} | {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}] | "
              f"{med[0]:+.2f} | **{vs[0]:+.2f} [{vs[1]:+.2f}, {vs[2]:+.2f}]** | "
              f"{ang[0]:+.2f} [{ang[1]:+.2f}, {ang[2]:+.2f}] | "
              f"{100 * d[0] / ceil[0]:.0f}% |")

    print("\nReading rule, written before the runs finished: a lever is reported as a "
          "\nwin only if 'vs pre-registered AP-ML' excludes 0. Anything else is a "
          "\nmeasured null and goes in the ablation table, not the headline.")


if __name__ == "__main__":
    main()
