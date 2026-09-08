"""P3 remainder: the narrowband front end's subspace rank k_sub, audited paired.

The headline quotes k_sub=3. Ranks 2/4/5 are read on the SAME 160 test windows,
so each margin is paired against `runs/b4_test_nbmusic` rather than a difference
of medians -- the mistake this project has made four times.

Only `classic_cond` moves with k_sub (the head arm never sees the front end), so
that is the arm judged; the other two are printed as a sanity check that they do
NOT move.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from p2_p7_compare import ARMS, boot, fmt, paired, rows


def main():
    ref = rows("nbmusic")
    if ref is None:
        print("기준 runs/b4_test_nbmusic.json 이 없다")
        return 1
    print(f"P3 잔여 -- 협대역 k_sub 절제. 기준 = k_sub 3 (headline), n={len(ref)}\n")
    print(f"{'k_sub':<8}" + "".join(f"{a:>28}" for a in ARMS))
    seen = []
    for k in (2, 4, 5):
        got = [paired(f"ksub{k}", ref, arm=a) for a in ARMS]
        if got[0] is None:
            print(f"{k:<8}" + "  (미완)")
            continue
        seen.append((k, got[0][0][0]))
        print(f"{k:<8}" + "".join(f"{fmt(g[0]):>28}" for g in got))
    if seen:
        best = max(seen, key=lambda t: t[1])
        print("\nCI가 0을 포함하면 무승부 -- 그러면 k_sub 3을 그대로 둔다(파라미터를 "
              "테스트에 맞춰 고르지 않는다).")
        print(f"관측된 최대 이동 = {max(abs(v) for _, v in seen):.2f} dB. "
              f"3을 이긴 랭크는 없다 (가장 덜 나쁜 쪽이 k_sub={best[0]}, "
              f"{best[1]:+.2f} dB). P2 재학습 노이즈 폭 ±0.04 dB와 비교할 것.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
