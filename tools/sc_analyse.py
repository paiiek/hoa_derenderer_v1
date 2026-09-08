#!/usr/bin/env python
"""Did the re-encoder self-consistency term buy anything, on the same mixtures?

Paired per mixture -- never median minus median, the mistake this project has
made three times. The comparison that counts is sc vs a sc=0 fine-tune trained
under the IDENTICAL current protocol (same val condition, same code), not vs the
older headline checkpoint whose validation split used different settings.

Angle is reported alongside dB because the term's whole claim is that it
constrains the direction where the stem loss cannot: if it works and the project's
headline holds, the angle should move and the dB need not.

    python3 tools/sc_analyse.py b4_test_sc00_session_cgate_n160 \
        b4_test_sc01_session_cgate_n160
"""
from __future__ import annotations

import json
import sys

import numpy as np

RNG = np.random.default_rng(0)


def boot(d, n=10000):
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return float("nan"), float("nan"), float("nan"), 0
    m = float(np.median(d))
    bs = np.median(RNG.choice(d, (n, len(d)), replace=True), axis=1)
    return m, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(d)


def rows(p):
    return json.load(open(f"runs/{p}.json"))["rows"]


def key(r):
    return (tuple(r["ids"]), round(r["offset_s"], 3))


def field(r, arm, name):
    """Metrics live two ways in these files: dB under an arm dict, angles at the
    top level as `<arm>_deg`. One accessor so the pairing code sees one shape."""
    if name == "ang_deg":
        return r.get({"head_blind": "head_deg",
                      "classic_cond": "classic_deg"}.get(arm, "_"), float("nan"))
    v = r.get(arm, {})
    return v.get(name, float("nan")) if isinstance(v, dict) else float("nan")


def paired(a, b, arm, name):
    B = {key(r): r for r in rows(b)}
    return boot([field(r, arm, name) - field(B[key(r)], arm, name)
                 for r in rows(a) if key(r) in B])


def main(a, b):
    print(f"paired: {a}  minus  {b}\n")
    for name in ("si_sdr", "ang_deg", "sa_sdr"):
        for arm in ("head_blind", "oracle_ref", "classic_cond"):
            try:
                m, lo, hi, n = paired(a, b, arm, name)
            except KeyError:
                continue
            if not np.isfinite(m):
                continue
            flag = "" if lo * hi > 0 else "   (CI spans 0)"
            print(f"  {name:8s} {arm:13s} n={n:3d}  {m:+6.2f} [{lo:+.2f}, {hi:+.2f}]{flag}")
        print()
    # absolute medians, so a paired win on a negative absolute is not read as a win
    for tag, p in ((a, a), (b, b)):
        for arm in ("head_blind", "oracle_ref", "classic_cond"):
            v = [field(r, arm, "si_sdr") for r in rows(p)]
            v = [x for x in v if np.isfinite(x)]
            if v:
                print(f"  abs {tag:42s} {arm:13s} {np.median(v):+6.2f} dB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
