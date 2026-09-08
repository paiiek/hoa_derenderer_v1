#!/usr/bin/env python
"""Every front-end variant in one table, paired against the narrowband arm.

The comparison this project keeps getting wrong is median-minus-median, so
everything here is paired per mixture. And on this corpus the two-source windows
are already solved by every variant, which drags the OVERALL paired median to
zero and hides a real gain in the three-source windows -- so the k=3 column is
printed separately and is the one to read.

    python3 tools/frontend_compare.py [--base nbmusic]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sc_analyse import boot  # noqa: E402

VARIANTS = [
    ("bartlett   (SB6 이전 headline)", "ft_session_cgate_n160"),
    ("broadband MUSIC", "ft_session_cmusic_n160"),
    ("  + deflation", "cmusic_def"),
    ("  k_sub=2", "cmusic_k2"),
    ("  k_sub=4", "cmusic_k4"),
    ("  k_sub=5", "cmusic_k5"),
    ("  cone=15", "cmusic_cone15"),
    ("  cone=10", "cmusic_cone10"),
    ("narrowband MUSIC", "nbmusic"),
    ("DPD thresh=3", "dpd"),
    ("DPD thresh=6", "dpd6"),
    ("DPD thresh=2", "dpd20"),
    ("DPD thresh=1.5", "dpd15"),
    ("DPD soft accum", "dpdsoft"),
]


def rows(tag):
    with open(f"runs/b4_test_{tag}.json") as fh:
        return json.load(fh)["rows"]


def key(r):
    return (tuple(r["ids"]), round(r["offset_s"], 3))


def main(base_tag):
    base = {key(r): r for r in rows(base_tag)}
    print(f"paired against: {base_tag}   (dB = classic_cond, the separator "
          f"conditioned on that front end)\n")
    print(f"{'variant':32s} {'abs dB':>8s} {'abs deg':>8s} "
          f"{'k=3 deg':>8s} {'paired dB (all)':>22s} {'paired dB (k=3)':>22s}")
    for label, tag in VARIANTS:
        if not os.path.exists(f"runs/b4_test_{tag}.json"):
            print(f"{label:32s} {'--':>8s}   (없음)")
            continue
        cur = {key(r): r for r in rows(tag)}
        ks = [k for k in base if k in cur]
        if not ks:
            continue
        R = [cur[k] for k in ks]
        d = np.array([cur[k]["classic_cond"]["si_sdr"]
                      - base[k]["classic_cond"]["si_sdr"] for k in ks])
        k3 = np.array([base[k]["k"] == 3 for k in ks])
        a, lo, hi, _ = boot(d)
        a3, lo3, hi3, _ = boot(d[k3]) if k3.any() else (np.nan,) * 4
        f = "" if lo * hi > 0 else "*"
        f3 = "" if lo3 * hi3 > 0 else "*"
        print(f"{label:32s} "
              f"{np.median([r['classic_cond']['si_sdr'] for r in R]):+8.2f} "
              f"{np.median([r['classic_deg'] for r in R]):8.1f} "
              f"{np.median([r['classic_deg'] for r in R if r['k'] == 3]):8.1f} "
              f"{a:+8.2f} [{lo:+.2f},{hi:+.2f}]{f:1s}"
              f"{a3:+9.2f} [{lo3:+.2f},{hi3:+.2f}]{f3:1s}")
    ref = [base[k] for k in base]
    print(f"\n* = CI spans 0.   참고: head_blind "
          f"{np.median([r['head_blind']['si_sdr'] for r in ref]):+.2f} dB, "
          f"oracle_ref {np.median([r['oracle_ref']['si_sdr'] for r in ref]):+.2f} dB "
          f"(n={len(ref)})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="nbmusic")
    main(ap.parse_args().base)
