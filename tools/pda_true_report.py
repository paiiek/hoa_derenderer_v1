#!/usr/bin/env python3
"""H: the textbook PDA / JPDA arms against their siblings.

Pairs `runs/b4_val_truepda.json` and `runs/b4_val_truejpda.json` window-by-window
with the hard-20 base run, the shipped soft run and the two "-shaped" proxy arms
(all val, same seed, same 160 draws) and prints paired means with percentile
bootstrap CIs (10^4, seed 0), the Bonferroni-corrected CI, sign counts and the
paired angular error. Re-aggregation only: this tool never evaluates anything,
it reads run JSONs that already exist.

    python3 tools/pda_true_report.py               # tuning split
    python3 tools/pda_true_report.py --side test  # the pre-registered read

On the tuning split every arm has its own run. On the held-out split the shaped
proxies do not exist and the soft and hard arms are read out of the two
already-read headline JSONs; see TEST_RUNS below.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from assoc_jpda_report import boot, load, pair                 # noqa: E402

M = 9          # tuning split: the 7 of X25 plus true PDA and true JPDA


def report(name_a, a, name_b, b, m=None):
    m = M if m is None else m
    p = pair(a, b)
    d = np.array([x["classic_cond"]["si_sdr"] - y["classic_cond"]["si_sdr"]
                  for x, y in p])
    ang = np.array([x["classic_deg"] - y["classic_deg"] for x, y in p])
    mu, lo, hi = boot(d)
    _, blo, bhi = boot(d, alpha=0.05 / m)
    amu, alo, ahi = boot(ang)
    print(f"{name_a} - {name_b}: paired mean {mu:+.2f} [{lo:+.2f}, {hi:+.2f}]  "
          f"Bonferroni(m={m}) [{blo:+.2f}, {bhi:+.2f}]  median {np.median(d):+.2f}  "
          f"wins/losses {(d > 0).sum()}/{(d < 0).sum()}  "
          f"angle {amu:+.2f} [{alo:+.2f}, {ahi:+.2f}] deg")
    return d


# The tuning split has a dedicated run per arm. The HELD-OUT split does not:
# the shaped proxies were never run there (Table 2 is val, X21/X25), and the
# soft and hard arms live inside the two already-read headline JSONs. Which
# field is which is fixed by the ledger, not guessed here:
#
#   b4_test_system.json  classic_cond = SOFT linker, known k, BEFORE escalation
#                        (`classic_esc` is the shipped system, soft+escalation)
#   b4_test_esc.json     classic_cond = HARD 20 deg gate, known k
#
# (SKELETON_v2.md "이미 읽힌 기준", tools/nov_test_report.py, X27, X33 — the
# same pair X1/X2/X33 are re-aggregated from, at the same setting as the
# pre-registered PDA/JPDA commands: session mixing, authored levels, nbmusic,
# joint_real_ft, n = 160, seed 0.) Both are ALREADY-READ runs; pairing with
# them is re-aggregation, not a new read.
VAL_RUNS = {"hard20": "b4_val_nbmusic_dis.json",
            "soft": "b4_val_soft_all.json",
            "pdashaped": "b4_val_softpda.json",
            "jpdashaped": "b4_val_softjpda.json",
            "truepda": "b4_val_truepda.json",
            "truejpda": "b4_val_truejpda.json"}
TEST_RUNS = {"hard20": "b4_test_esc.json",
             "soft": "b4_test_system.json",
             "truepda": "b4_test_truepda.json",
             "truejpda": "b4_test_truejpda.json"}


def main():
    side = "test" if "--side" in sys.argv and "test" in sys.argv else "val"
    runs = TEST_RUNS if side == "test" else VAL_RUNS
    # m is the multiplicity of the family being read. On the tuning split that
    # is the 7 comparisons of X25 plus these 2 arms; the held-out family is the
    # four pre-registered hypotheses H6a-H6d (H_pda_jpda_prereg.md, amended
    # 2026-09-08), so m = 4 there.
    global M
    M = 4 if side == "test" else 9
    print(f"side = {side}, Bonferroni m = {M}")
    if side == "test":
        print("soft = b4_test_system.json classic_cond (pre-escalation), "
              "hard20 = b4_test_esc.json classic_cond; both already read.")
    rows = {}
    for nm, f in runs.items():
        if not os.path.exists("runs/" + f):
            print(f"missing runs/{f} -- skipped")
            continue
        rows[nm] = load(f)
    print("unpaired means (classical arm SI-SDR, dB) and median angle:")
    for nm, r in rows.items():
        v = np.array([x["classic_cond"]["si_sdr"] for x in r])
        g = np.array([x["classic_deg"] for x in r])
        print(f"  {nm:11s} n={len(r):3d}  mean {v.mean():+6.2f}  "
              f"median {np.median(v):+6.2f}  median angle {np.median(g):6.2f}")
    print()
    for arm in ("truepda", "truejpda"):
        if arm not in rows:
            continue
        for base in ("hard20", "soft", "pdashaped", "jpdashaped"):
            if base not in rows:
                continue
            if base == "soft":
                report("soft", rows["soft"], arm, rows[arm])
            else:
                report(arm, rows[arm], base, rows[base])
        print()
    if "truepda" in rows and "truejpda" in rows:
        report("truejpda", rows["truejpda"], "truepda", rows["truepda"])


if __name__ == "__main__":
    main()
