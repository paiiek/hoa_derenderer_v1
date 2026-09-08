"""P2 (repetition) and P7 (retraining against the shipped front end), judged paired.

Both questions are asked of the SAME 160 test windows the headline is quoted
from, so every comparison here is a paired one against `runs/b4_test_nbmusic`
-- the headline checkpoint read through the narrowband front end.

P2: SB0 estimated run-to-run spread from a SINGLE replicate. Seeds 1 and 2 are
    full repeats of the trained half (joint -> real fine-tune), so the spread
    becomes a distribution of three rather than a point.
P7: SB12 measured "retraining the separator on classical tracks buys +0.08 dB"
    against the BROADBAND arm. The shipped front end is the narrowband one, and
    a separator fine-tuned on tracks it will not be given at test time is a
    train/test mismatch, so the question is owed again.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

REF = "nbmusic"          # the headline read through the shipped front end
ARMS = ("classic_cond", "head_blind", "oracle_ref")


def rows(tag):
    p = f"runs/b4_test_{tag}.json"
    return json.load(open(p))["rows"] if os.path.exists(p) else None


key = lambda r: (tuple(r["ids"]), round(r["offset_s"], 3))


def boot(x, rs=0):
    r = np.random.default_rng(rs)
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return float("nan"), float("nan"), float("nan")
    m = [np.median(r.choice(x, len(x))) for _ in range(4000)]
    return np.median(x), np.percentile(m, 2.5), np.percentile(m, 97.5)


def fmt(t):
    star = "" if not np.isfinite(t[1]) else ("**" if t[1] * t[2] > 0 else "")
    return f"{star}%+.2f{star} [%+.2f,%+.2f]" % t


def paired(tag, ref, arm="classic_cond"):
    a = rows(tag)
    if a is None:
        return None
    b = {key(r): r for r in ref}
    d = [r[arm]["si_sdr"] - b[key(r)][arm]["si_sdr"] for r in a if key(r) in b]
    return (boot(d), len(d)) if d else None


def main():
    ref = rows(REF)
    if ref is None:
        print(f"기준 runs/b4_test_{REF}.json 이 없다 -- 먼저 프론트엔드 레그를 돌린다")
        return 1
    print(f"기준 = b4_test_{REF} (headline ckpt + 협대역 프론트엔드), n={len(ref)}\n")

    print("## P7 -- 협대역 트랙으로 분리기를 재학습하면 (SB12 재측정)")
    got = paired("condnb", ref)
    if got is None:
        print("  (미완: runs/b4_test_condnb.json)")
    else:
        (m, lo, hi), n = got
        print(f"  condnb - headline, classic_cond: {fmt((m, lo, hi))} dB (n={n})")
        print("  ⇒ " + ("**headline 교체 대상** -- 절대값 전부 재인용해야 한다"
                        if lo > 0 else
                        "무승부/음성 ⇒ SB12가 협대역에서도 유지, 바뀌는 것 없음"))

    print("\n## P2 -- 완전 반복 (재학습 노이즈의 분포)")
    seeds = []
    for s in (1, 2):
        got = paired(f"s{s}", ref)
        if got is None:
            print(f"  seed {s}: (미완)")
            continue
        (m, lo, hi), n = got
        seeds.append(m)
        print(f"  seed {s} - headline, classic_cond: {fmt((m, lo, hi))} dB (n={n})")
    if seeds:
        sp = max(abs(x) for x in seeds)
        print(f"  SB0(replicate 1개) = ±0.10 dB 였다. 지금 관측된 최대 편차 = {sp:.2f} dB")
        print("  ⇒ 이 레포가 인용하는 마진은 이 폭보다 커야 한다. "
              "SB1(+1.13)·SB21 절대값 이동(+1.96/+2.88)과 비교할 것.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
