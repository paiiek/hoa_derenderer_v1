#!/usr/bin/env python3
"""D leg -- array non-ideality stress test, aggregation only (val split).

Re-aggregates the `runs/b4_val_deg_<tag>_<arm>.json` pairs produced by
`scripts/d_array_stress.sh`. Nothing is re-run here.

Per condition it prints
  * the two arm means (hard20 = --classic-tracker gate, soft = soft linker),
  * `soft - hard` paired window-by-window: mean, 10^4 percentile-bootstrap CI
    (seed 0), median, sign wins, and the paired angular error,
  * `classic - head` per arm: the learned-vs-classical margin under that
    condition (head_blind is computed in every run for free),
and the clean-condition reference row from `runs/b4_val_nbmusic_dis.json` /
`runs/b4_val_soft_all.json` for comparison.

The pre-stated reading rule (see docs/40_novelty/D_array_stress.md): the
soft-vs-hard claim survives if the `soft - hard` CI lower bound is > 0 under the
combined condition.

    python3 tools/nov_degrade_report.py [--md] [tag ...]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

RUNS = "runs"
CLEAN = ("b4_val_nbmusic_dis.json", "b4_val_soft_all.json")   # hard, soft
ORDER = ["clean", "snr30", "snr20", "snr10", "mm05", "mm1", "mm2",
         "ord3", "ddrm10", "ddr0", "combined"]
LABEL = {
    "clean":    "clean (rendered field, as in the paper)",
    "snr30":    "(a) sensor noise, SNR 30 dB",
    "snr20":    "(a) sensor noise, SNR 20 dB",
    "snr10":    "(a) sensor noise, SNR 10 dB",
    "mm05":     "(b) mismatch 0.5 dB / 5 deg",
    "mm1":      "(b) mismatch 1 dB / 10 deg",
    "mm2":      "(b) mismatch 2 dB / 20 deg",
    "ord3":     "(b) order truncation to 3rd (16 ch)",
    "ddrm10":   "(c) diffuse, DDR -10 dB",
    "ddr0":     "(c) diffuse, DDR 0 dB",
    "combined": "(d) EM32-like: SNR 20, 1 dB/10 deg, order 3, DDR -10",
}


def load(path):
    with open(path) as fh:
        return json.load(fh)["rows"]


def key(r):
    return (tuple(r["ids"]), round(r["offset_s"], 6))


def pair(a, b):
    ka = {key(r): r for r in a}
    out = [(ka[key(r)], r) for r in b if key(r) in ka]
    if not out:
        raise SystemExit("no overlapping windows -- different draws?")
    return out


def boot(d, n=10000, seed=0, alpha=0.05):
    d = np.asarray(d, dtype=float)
    rs = np.random.default_rng(seed)
    s = d[rs.integers(0, len(d), (n, len(d)))].mean(1)
    return (float(d.mean()), float(np.percentile(s, 100 * alpha / 2)),
            float(np.percentile(s, 100 * (1 - alpha / 2))))


def paths(tag):
    if tag == "clean":
        return [os.path.join(RUNS, c) for c in CLEAN]
    return [os.path.join(RUNS, f"b4_val_deg_{tag}_{a}.json")
            for a in ("hard", "soft")]


def analyse(tag):
    ph, ps = paths(tag)
    if not (os.path.exists(ph) and os.path.exists(ps)):
        return None
    hard, soft = load(ph), load(ps)
    p = pair(hard, soft)
    d = np.array([s["classic_cond"]["si_sdr"] - h["classic_cond"]["si_sdr"]
                  for h, s in p])
    ang = np.array([s["classic_deg"] - h["classic_deg"] for h, s in p])
    out = {
        "tag": tag, "n": len(p),
        "hard_mean": float(np.mean([h["classic_cond"]["si_sdr"] for h, _ in p])),
        "soft_mean": float(np.mean([s["classic_cond"]["si_sdr"] for _, s in p])),
        "hard_ang": float(np.median([h["classic_deg"] for h, _ in p])),
        "soft_ang": float(np.median([s["classic_deg"] for _, s in p])),
        "d": boot(d), "d_median": float(np.median(d)),
        "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
        "ang": boot(ang),
    }
    # learned head vs classical, per arm. head_blind is computed in every run.
    for nm, rows in (("hard", hard), ("soft", soft)):
        ch = np.array([r["classic_cond"]["si_sdr"] - r["head_blind"]["si_sdr"]
                       for r in rows])
        out[f"ch_{nm}"] = boot(ch)
        out[f"head_{nm}"] = float(np.mean([r["head_blind"]["si_sdr"]
                                           for r in rows]))
    return out


def main(argv):
    md = "--md" in argv
    tags = [a for a in argv if not a.startswith("--")] or ORDER
    res = [r for r in (analyse(t) for t in tags) if r is not None]
    missing = [t for t in tags if t not in {r["tag"] for r in res}]

    if md:
        print("| condition | hard20 | soft | soft − hard [95% CI] | sign | "
              "angle Δ (deg) | classic − head (soft arm) |")
        print("|---|---|---|---|---|---|---|")
        for r in res:
            m, lo, hi = r["d"]
            am, alo, ahi = r["ang"]
            cm, clo, chi = r["ch_soft"]
            star = "**" if lo > 0 else ""
            print(f"| {LABEL.get(r['tag'], r['tag'])} | {r['hard_mean']:+.2f} | "
                  f"{r['soft_mean']:+.2f} | {star}{m:+.2f} [{lo:+.2f}, {hi:+.2f}]{star} | "
                  f"{r['wins']}/{r['losses']} | {am:+.2f} | "
                  f"{cm:+.2f} [{clo:+.2f}, {chi:+.2f}] |")
    else:
        for r in res:
            m, lo, hi = r["d"]
            am, alo, ahi = r["ang"]
            print(f"\n=== {r['tag']}  ({LABEL.get(r['tag'], '')})  n={r['n']}")
            print(f"  hard20 mean {r['hard_mean']:+6.2f}  angle med "
                  f"{r['hard_ang']:5.2f}   head {r['head_hard']:+6.2f}")
            print(f"  soft   mean {r['soft_mean']:+6.2f}  angle med "
                  f"{r['soft_ang']:5.2f}   head {r['head_soft']:+6.2f}")
            print(f"  soft - hard: {m:+.2f} [{lo:+.2f}, {hi:+.2f}] dB  "
                  f"median {r['d_median']:+.2f}  wins/losses "
                  f"{r['wins']}/{r['losses']} "
                  f"({100.0 * r['wins'] / max(r['wins'] + r['losses'], 1):.1f}%)"
                  f"  angle {am:+.2f} [{alo:+.2f}, {ahi:+.2f}] deg")
            for nm in ("hard", "soft"):
                c, l, h = r[f"ch_{nm}"]
                print(f"  classic - head ({nm} arm): {c:+.2f} [{l:+.2f}, {h:+.2f}] dB")

        comb = next((r for r in res if r["tag"] == "combined"), None)
        if comb is not None:
            lo = comb["d"][1]
            print(f"\nPRE-STATED RULE (combined condition): soft - hard CI lower "
                  f"bound {lo:+.3f} -> "
                  f"{'CLAIM SURVIVES' if lo > 0 else 'CLAIM FAILS'}")
    if missing:
        print(f"\n(not yet available: {', '.join(missing)})", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:])
