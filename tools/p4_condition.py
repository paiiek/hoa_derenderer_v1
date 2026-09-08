"""P4: does the front-end gain survive reverberation?

The whole real-data leg is measured on one corpus in one room, so the gain from
the narrowband front end has never been read as a function of the acoustic
condition. The probe warned about exactly this -- its merge-rate improvement was
99->47% anechoic but 99->84% across conditions -- and a methods paper that sells
a front end owes the condition axis in dB, not in merge rates.

`scripts/gaps_leg.sh` writes one dump per (condition, spectrum) from the SAME
seeds, so bartlett and nbmusic saw the same scenes and the margin is paired.
Conditions are NOT compared to each other -- different scenes, different
difficulty; only the within-condition margin is quoted.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

CONDS = [("anechoic", "무향"), ("mildrev", "DRR 10"), ("hardrev", "DRR 0"),
         ("room", "DRR 0 + 반사 7x5x3")]
# the arm the real leg reads: classical peaks linked by the gate, separator on top
ARM = "classical_gate+model"
HEAD = "head_blind+model"


def boot(x, rs=0, n=4000):
    r = np.random.default_rng(rs)
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return float("nan"), float("nan"), float("nan")
    m = [np.median(r.choice(x, len(x))) for _ in range(n)]
    return np.median(x), np.percentile(m, 2.5), np.percentile(m, 97.5)


def fmt(t):
    return "%+.2f [%+.2f,%+.2f]" % t


def load(tag, spec):
    p = f"runs/p4_{tag}_{spec}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    print("P4 -- 조건별 프론트엔드 이득. 조건끼리는 비교하지 않는다 (씬이 다르다).\n")
    print(f"{'조건':22}{'nbmusic abs':>16}{'bartlett abs':>16}"
          f"{'nbmusic - bartlett (짝지음)':>34}")
    rows = []
    for tag, label in CONDS:
        a, b = load(tag, "nbmusic"), load(tag, "bartlett")
        if a is None or b is None:
            print(f"{label:22}{'(미완)':>16}")
            continue
        na, nb = np.array(a["arms"][ARM], float), np.array(b["arms"][ARM], float)
        if len(na) != len(nb):
            print(f"{label:22}  길이 불일치 {len(na)} vs {len(nb)} -- 짝지음 불가")
            continue
        d = na - nb
        print(f"{label:22}{'%+.2f' % np.median(na):>16}{'%+.2f' % np.median(nb):>16}"
              f"{fmt(boot(d)):>34}")
        rows.append((label, boot(d), np.median(na), np.median(nb),
                     np.median(np.array(a["arms"][HEAD], float))))
    if not rows:
        return 1
    print("\n같은 조건 안에서 classic(nbmusic) − head_blind:")
    for tag, label in CONDS:
        a = load(tag, "nbmusic")
        if a is None:
            continue
        c = np.array(a["arms"][ARM], float)
        h = np.array(a["arms"][HEAD], float)
        print(f"  {label:22}{fmt(boot(c - h)):>28}"
              f"   (classic {np.median(c):+.2f} / head {np.median(h):+.2f})")
    print("\nCI가 0을 포함하면 무승부다. 조건 간 '이득이 반감했다'는 주장은 "
          "각 조건의 CI가 서로 겹치지 않을 때만 쓴다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
