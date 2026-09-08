#!/usr/bin/env python3
"""N1: the soft-existence arm against its blind-k and known-k siblings (val).

Pairs `b4_val_nov_softbd.json` window-by-window with

  * `b4_val_bk2_gated.json`   -- hard association, blind k from the d13 counter
  * `b4_val_bk2_soft.json`    -- soft association, blind k from the d13 counter
  * `b4_val_bk2_system.json`  -- the shipped system, blind k
  * `b4_val_soft_all.json`    -- soft association, KNOWN k (the headline arm)
  * `b4_val_nbmusic_dis.json` -- hard association, KNOWN k

and prints paired means with percentile-bootstrap CIs (10^4, seed 0), medians,
sign counts and the paired angular error -- the pattern of
`tools/assoc_jpda_report.py`. Also splits every comparison by whether softbd
counted the window correctly, and prints the k-hat confusion matrix against the
true k and against the d13 counter. Re-aggregation only; no model runs.

    python3 tools/nov_softbd_report.py
"""
import json
import os
import sys

import numpy as np

R = "runs/"


def load(name):
    return json.load(open(R + name))["rows"]


def key(r):
    return (tuple(r["ids"]), round(r["offset_s"], 6))


def pair(a, b):
    ka = {key(r): r for r in a}
    return [(ka[key(r)], r) for r in b if key(r) in ka]


def boot(d, n=10000, seed=0, alpha=0.05):
    rs = np.random.default_rng(seed)
    s = d[rs.integers(0, len(d), (n, len(d)))].mean(1)
    return (float(d.mean()), float(np.percentile(s, 100 * alpha / 2)),
            float(np.percentile(s, 100 * (1 - alpha / 2))))


def sdr(r, strict=False):
    """The arm's SI-SDR under the shipped metric, or the no-free-stem one.

    `score_arm` picks the best k of k_out outputs, so an OVER-counting arm's
    surplus stem costs nothing (`_assignments` never has to use it). `strict`
    reads `classic_cond_strict`, in which every output must answer for itself.
    The two are identical by construction whenever k_out == k_ref, and the
    strict field falls back to the shipped value when k_out < k_ref, so this
    only ever differs on over-counted windows.
    """
    if not strict:
        return r["classic_cond"]["si_sdr"]
    if "classic_cond_strict" in r:
        return r["classic_cond_strict"]["si_sdr"]
    if r["k_use"] <= r["k"]:          # no surplus output: the metrics coincide
        return r["classic_cond"]["si_sdr"]
    return float("nan")


def report(name_a, a, name_b, b, subset=None, tag="", strict=False):
    p = pair(a, b)
    if subset is not None:
        p = [(x, y) for x, y in p if subset(x)]
    p = [(x, y) for x, y in p
         if np.isfinite(sdr(x, strict)) and np.isfinite(sdr(y, strict))]
    if len(p) < 2:
        print(f"{name_a} - {name_b}{tag}: n={len(p)}, nothing to report")
        return
    d = np.array([sdr(x, strict) - sdr(y, strict) for x, y in p])
    ang = np.array([x["classic_deg"] - y["classic_deg"] for x, y in p])
    mu, lo, hi = boot(d)
    amu, alo, ahi = boot(ang)
    print(f"{name_a} - {name_b}{tag}: n={len(d)} paired mean {mu:+.2f} "
          f"[{lo:+.2f}, {hi:+.2f}]  median {np.median(d):+.2f}  "
          f"wins/losses {(d > 0).sum()}/{(d < 0).sum()}  "
          f"angle {amu:+.2f} [{alo:+.2f}, {ahi:+.2f}] deg")


def main():
    have = {}
    for nm, fn in (("softbd", "b4_val_nov_softbd.json"),
                   ("softbd2", "b4_val_nov_softbd2.json"),
                   ("softbd1s", "b4_val_nov_softbd1s.json"),
                   ("softbd3", "b4_val_nov_softbd3.json"),
                   ("bk3_soft", "b4_val_nov_bk3_soft.json"),
                   ("bk3_gated", "b4_val_nov_bk3_gated.json"),
                   ("bk2_gated", "b4_val_bk2_gated.json"),
                   ("bk2_soft", "b4_val_bk2_soft.json"),
                   ("bk2_system", "b4_val_bk2_system.json"),
                   ("soft_knownk", "b4_val_soft_all.json"),
                   ("hard_knownk", "b4_val_nbmusic_dis.json")):
        if os.path.exists(R + fn):
            have[nm] = load(fn)
        else:
            print(f"(missing {fn})", file=sys.stderr)
    print("| arm | mean SI-SDR | median | strict mean | median angle | xtalk | keep |")
    print("|---|---|---|---|---|---|---|")
    for nm, rows in have.items():
        v = np.array([r["classic_cond"]["si_sdr"] for r in rows])
        st = np.array([sdr(r, True) for r in rows])
        g = np.array([r["classic_deg"] for r in rows])
        xt = [r["classic_cond"].get("xtalk", np.nan) for r in rows]
        kp = [r["classic_cond"].get("keep", np.nan) for r in rows]
        print(f"| {nm} | {v.mean():+.2f} | {np.median(v):+.2f} | "
              f"{np.nanmean(st):+.2f} | {np.median(g):.2f} | "
              f"{np.nanmedian(xt):.3f} | {np.nanmedian(kp):.1f} |")

    for nm in ("softbd", "softbd1s", "softbd2", "softbd3"):
        if nm not in have:
            continue
        rows = have[nm]
        over = [r for r in rows if r["k_use"] > r["k"]]
        gap = np.array([r["classic_cond"]["si_sdr"] - sdr(r, True) for r in over
                        if np.isfinite(sdr(r, True))])
        if len(gap):
            print(f"{nm}: the free surplus stem is worth {gap.mean():+.2f} dB "
                  f"(median {np.median(gap):+.2f}) on its {len(gap)} over-counted "
                  f"windows -- that is what the strict metric takes back")

    if "bk2_gated" in have:
        for arm in ("softbd", "softbd2"):
            if arm not in have:
                continue
            p = pair(have[arm], have["bk2_gated"])
            agree = np.array([x["k_use"] == y["k_use"] for x, y in p])
            sok = np.array([x["k_use"] == x["k"] for x, y in p])
            print(f"{arm} vs d13: agree {agree.mean():.1%}, {arm} correct {sok.mean():.1%}")
        p = pair(have["softbd"], have["bk2_gated"])
        agree = np.array([x["k_use"] == y["k_use"] for x, y in p])
        d13ok = np.array([y["k_use"] == y["k"] for x, y in p])
        sbdok = np.array([x["k_use"] == x["k"] for x, y in p])
        print(f"vs the d13 counter: agree on {agree.mean():.1%} of {len(p)} windows; "
              f"d13 correct {d13ok.mean():.1%} ({int(d13ok.sum())}/{len(p)}), "
              f"softbd correct {sbdok.mean():.1%} ({int(sbdok.sum())}/{len(p)})")

    print()
    ok = lambda r: r["k_use"] == r["k"]          # noqa: E731
    bad = lambda r: r["k_use"] != r["k"]         # noqa: E731
    for arm in ("softbd", "softbd1s", "softbd2", "softbd3"):
        if arm not in have:
            continue
        sbd = have[arm]
        print(f"=== {arm} ===")
        kt = np.array([r["k"] for r in sbd]); kh = np.array([r["k_use"] for r in sbd])
        print(f"k-hat accuracy {np.mean(kh == kt):.1%} ({int((kh == kt).sum())}/{len(kt)})"
              f", under {np.mean(kh < kt):.1%}, over {np.mean(kh > kt):.1%}")
        for t in (2, 3):
            print(f"  k={t}: " + str([int(((kt == t) & (kh == h)).sum())
                                      for h in (1, 2, 3)]))
        for nm in ("bk2_gated", "bk2_system", "bk2_soft", "soft_knownk",
                   "hard_knownk"):
            if nm not in have:
                continue
            report(arm, sbd, nm, have[nm])
            report(arm, sbd, nm, have[nm], strict=True, tag=" {STRICT}")
            report(arm, sbd, nm, have[nm], subset=ok, tag=" [counted right]")
            report(arm, sbd, nm, have[nm], subset=bad, tag=" [counted wrong]")
            print()
        print()
    two_stage(have, report, sdr)


def two_stage(have, report, sdr):
    """N1 iteration 4: softbd as a COUNTER only, shipped linkers on k-hat."""
    if "bk3_soft" not in have:
        return
    print("\n\n=== ITERATION 4: two-stage (softbd counts, shipped linker tracks) ===")
    # the count must be the SAME count val run 4 made, or the arms are not
    # comparable -- assert it window by window rather than assuming it
    if "softbd3" in have:
        p = pair(have["bk3_soft"], have["softbd3"])
        same = [x["k_use"] == y["k_use"] for x, y in p]
        print(f"k-hat identical to val run 4 on {sum(same)}/{len(p)} windows"
              f"  ({'ASSERTION HOLDS' if all(same) else 'MISMATCH'})")
        assert all(same), "the two-stage arm must reuse run 4's counter exactly"
    for nm in ("bk3_soft", "bk3_gated"):
        if nm not in have:
            continue
        rows = have[nm]
        kt = np.array([r["k"] for r in rows]); kh = np.array([r["k_use"] for r in rows])
        v = np.array([r["classic_cond"]["si_sdr"] for r in rows])
        print(f"{nm}: mean {v.mean():+.2f} median {np.median(v):+.2f}  "
              f"k-hat {np.mean(kh == kt):.1%} ({int((kh == kt).sum())}/{len(kt)}), "
              f"under {np.mean(kh < kt):.1%}, over {np.mean(kh > kt):.1%}")
    ok = lambda r: r["k_use"] == r["k"]          # noqa: E731
    bad = lambda r: r["k_use"] != r["k"]         # noqa: E731
    print()
    for base in ("bk2_gated", "bk2_system", "soft_knownk", "hard_knownk"):
        if base not in have:
            continue
        report("bk3_soft", have["bk3_soft"], base, have[base])
        report("bk3_soft", have["bk3_soft"], base, have[base], strict=True,
               tag=" {STRICT}")
        report("bk3_soft", have["bk3_soft"], base, have[base], subset=ok,
               tag=" [counted right]")
        report("bk3_soft", have["bk3_soft"], base, have[base], subset=bad,
               tag=" [counted wrong]")
        print()
    if "bk3_gated" in have:
        print("--- the paper's headline question under an honest blind k ---")
        report("bk3_soft", have["bk3_soft"], "bk3_gated", have["bk3_gated"])
        report("bk3_soft", have["bk3_soft"], "bk3_gated", have["bk3_gated"],
               strict=True, tag=" {STRICT}")
        report("bk3_soft", have["bk3_soft"], "bk3_gated", have["bk3_gated"],
               subset=ok, tag=" [counted right]")
        report("bk3_soft", have["bk3_soft"], "bk3_gated", have["bk3_gated"],
               subset=bad, tag=" [counted wrong]")
        for base in ("bk2_gated", "bk2_system"):
            if base in have:
                report("bk3_gated", have["bk3_gated"], base, have[base])


if __name__ == "__main__":
    sys.exit(main())
