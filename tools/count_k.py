#!/usr/bin/env python
"""A4 -- can anything count the sources better than guessing the majority?

The current counter clusters the head's slot trajectories and lands at 58%
against a 61% majority baseline (`metrics_and_counting.md` §3), i.e. worse than
a constant. It also makes the 'classical' arm depend on the learned head. This
tries three replacements that never look at the head:

  EVIDENCE-VALLEY  count how often the steered power has a genuine dip between
                   its two strongest peaks. Two sources that share a lobe cannot
                   be counted this way -- and `order_ablation.md` says close
                   pairs always share one -- so this is expected to fail exactly
                   where k=2 and k=3 are hard to tell apart. Measuring that is
                   the point.
  EIGENGAP         largest relative gap in the spatial covariance eigenvalues,
                   over frames, thresholded. (MDL with no threshold already
                   failed: it emitted k_max everywhere.)
  SPREAD           angular spread of framewise DoA peaks: three sources cover
                   more of the sphere over time than two.

All thresholds are calibrated on the VAL seed and reported on the TEST seed,
with the majority baseline, Wilson CI and MCC -- k is binary here, so bare
accuracy is uninterpretable.

    python3 tools/count_k.py --n 96 --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.dataset import SceneDataset  # noqa: E402
from spatial.conventions import angular_error_deg  # noqa: E402
from spatial.doa import grid_642, steered_power_peaks  # noqa: E402


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcc(y, yh):
    y = np.asarray(y); yh = np.asarray(yh)
    tp = np.sum((y == 3) & (yh == 3)); tn = np.sum((y == 2) & (yh == 2))
    fp = np.sum((y == 2) & (yh == 3)); fn = np.sum((y == 3) & (yh == 2))
    den = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return float((tp * tn - fp * fn) / den) if den else 0.0


def features(mix, sr, order, dirs):
    """Head-free descriptors of one scene. Returns a dict of scalars."""
    # framewise peaks with k_max=3: the peak picker is classical, not learned
    t, az, el = steered_power_peaks(mix, sr, order, 3)
    az = np.asarray(az); el = np.asarray(el)                 # (N, K) -- frames first
    ok = np.isfinite(az).all(1)
    az, el = az[ok], el[ok]
    if az.shape[0] < 4:
        return {"spread": 0.0, "d12": 0.0, "d13": 0.0, "d23": 0.0, "eigengap": 0.0}
    # WITHIN-FRAME peak separations. The peaks are not linked across frames, so
    # "track distance" would be meaningless here; within a frame they are sorted
    # by power, which makes the pairing well defined.
    d = {}
    for a, b, name in [(0, 1, "d12"), (0, 2, "d13"), (1, 2, "d23")]:
        d[name] = float(np.median(angular_error_deg(az[:, a], el[:, a],
                                                    az[:, b], el[:, b])))
    # angular spread: mean distance of every peak from the scene's mean direction
    v = np.stack([np.cos(np.radians(el)) * np.cos(np.radians(az)),
                  np.cos(np.radians(el)) * np.sin(np.radians(az)),
                  np.sin(np.radians(el))], -1).reshape(-1, 3)
    m = v.mean(0)
    m = m / (np.linalg.norm(m) + 1e-9)
    spread = float(np.degrees(np.arccos(np.clip(v @ m, -1, 1))).mean())
    # eigengap of the broadband spatial covariance
    x = np.asarray(mix, dtype=np.float64)
    x = x - x.mean(0, keepdims=True)
    c = (x.T @ x) / len(x)
    w = np.linalg.eigvalsh(c)[::-1]
    w = w[:6] / (w[0] + 1e-20)
    gaps = w[:-1] - w[1:]
    return {"spread": spread, "eigengap": float(np.argmax(gaps) + 1),
            "d12": d["d12"], "d13": d["d13"], "d23": d["d23"]}


def collect(n, seed0, order, device, anechoic):
    cond = {"rho": (0.0,), "drr_db": (None,)} if anechoic else {}
    ds = SceneDataset(n, order=order, dur=4.0, seed0=seed0, **cond)
    rows = []
    for i in range(n):
        b = ds[i]
        mix = b["mixture"]
        mix = mix.numpy() if hasattr(mix, "numpy") else np.asarray(mix)
        if mix.shape[0] < mix.shape[1]:          # (C, T) -> (T, C)
            mix = mix.T
        f = features(mix, ds.sr, order, None)
        f["k"] = int(b["k"])
        rows.append(f)
        if (i + 1) % 16 == 0:
            print(f"  {i + 1}/{n}", flush=True)
    return rows


def sweep(rows, key, lo, hi, steps=60):
    """Best single threshold on `key` predicting k=3 when the value is above it."""
    best = (-1.0, None, None)
    for direction in (1, -1):
        for thr in np.linspace(lo, hi, steps):
            pred = [3 if direction * r[key] > direction * thr else 2 for r in rows]
            acc = float(np.mean([p == r["k"] for p, r in zip(pred, rows)]))
            if acc > best[0]:
                best = (acc, float(thr), direction)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--order", type=int, default=5)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--anechoic-only", action="store_true")
    ap.add_argument("--out", default="runs/count_k.json")
    args = ap.parse_args()

    print("collecting VAL (seed 1e7)")
    val = collect(args.n, 10 ** 7, args.order, args.device, args.anechoic_only)
    print("collecting TEST (seed 3e7)")
    test = collect(args.n, 3 * 10 ** 7, args.order, args.device, args.anechoic_only)

    ks = [r["k"] for r in test]
    maj = max(set(ks), key=ks.count)
    maj_acc = float(np.mean([k == maj for k in ks]))
    print(f"\nTEST n={len(ks)}  k=3 share {np.mean([k == 3 for k in ks]):.2f}  "
          f"majority baseline {maj_acc:.1%}")

    print("\n| estimator | val thr | TEST acc | 95% CI | MCC |")
    print("|---|---|---|---|---|")
    out = {"majority": maj_acc, "n": len(ks), "estimators": {}}
    for key, lo, hi in [("spread", 5, 90), ("d23", 5, 120),
                        ("d13", 5, 120), ("eigengap", 0.5, 5.5)]:
        vacc, thr, direction = sweep(val, key, lo, hi)
        pred = [3 if direction * r[key] > direction * thr else 2 for r in test]
        acc = float(np.mean([p == k for p, k in zip(pred, ks)]))
        lo_ci, hi_ci = wilson(int(round(acc * len(ks))), len(ks))
        m = mcc(ks, pred)
        out["estimators"][key] = {"thr": thr, "dir": direction, "val_acc": vacc,
                                  "test_acc": acc, "ci": [lo_ci, hi_ci], "mcc": m}
        flag = "" if acc > maj_acc else "  (not better than majority)"
        print(f"| {key} | {thr:.1f} (dir {direction:+d}) | **{acc:.1%}** | "
              f"[{lo_ci:.1%}, {hi_ci:.1%}] | {m:+.2f} |{flag}")

    with open(args.out, "w") as fh:
        json.dump({"summary": out, "val": val, "test": test}, fh, indent=1)
    print(f"\nwrote {args.out}")
    print("Reminder: beating the majority baseline is the bar. Bare accuracy on a "
          "binary k is uninterpretable without it.")


if __name__ == "__main__":
    sys.exit(main())
