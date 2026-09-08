"""P5: is `both` (bartlett + MUSIC evidence) really worse than `sub`?

The leg recorded `both` as the arm whose head val was best and whose pipeline
gain was smallest, and called that "combining does not pay". But the two arms
were only ever compared THROUGH bart -- +1.13 (SB1) against +0.81 (SB2) -- and
never against each other on the same windows. Differencing two margins is the
same error as differencing two medians, which this repo has now made four
times. This script pairs them directly.
"""
import json
import sys

import numpy as np
from scipy.stats import spearmanr

L = lambda t: json.load(open(f"runs/b4_test_{t}.json"))["rows"]
key = lambda r: (tuple(r["ids"]), round(r["offset_s"], 3))


def boot(x, rs=0):
    r = np.random.default_rng(rs)
    x = np.asarray(x)
    m = [np.median(r.choice(x, len(x))) for _ in range(4000)]
    return "%+.2f [%+.2f,%+.2f]" % (np.median(x), np.percentile(m, 2.5),
                                    np.percentile(m, 97.5))


def main():
    sub = {key(r): r for r in L("sub")}
    both = {key(r): r for r in L("both")}
    bart = {key(r): r for r in L("bart")}
    ks = [k for k in sub if k in both and k in bart]
    d = np.array([both[k]["head_deg"] - sub[k]["head_deg"] for k in ks])
    db = np.array([both[k]["head_blind"]["si_sdr"] - sub[k]["head_blind"]["si_sdr"]
                   for k in ks])
    print(f"n={len(ks)} paired windows")
    print("both - sub  SI-SDR %s dB" % boot(db))
    print("both - sub  angle  %s deg" % boot(d))
    print("both better in %d/%d windows" % ((d < 0).sum(), len(ks)))

    # the dilution hypothesis: half of `both`'s input is the bartlett spectrum,
    # which collapses on real data (SB11), so `both` should lose most where that
    # half is worst. The bartlett classical arm's own error is that quality.
    q = np.array([bart[k]["classic_deg"] for k in ks])
    rho, p = spearmanr(d, q)[:2]
    print(f"\ndilution test: spearman(both-sub, bartlett-arm deg) = {rho:.3f} (p={p:.2g})")
    med = np.median(q)
    for name, m in (("GOOD", q <= med), ("BAD ", q > med)):
        print(f"  bartlett evidence {name} half: both-sub {boot(d[m])} deg (n={m.sum()})")


if __name__ == "__main__":
    sys.exit(main())
