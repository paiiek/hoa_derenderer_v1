#!/usr/bin/env python
"""B3 -- build the held-out split from what B2 actually established.

B2 killed the angle labels and vindicated the stems: `dry/<id>.wav` and
`hoa/<id>.wav` are the same content at a fixed offset. So the split is gated on
the thing we can verify per scene -- alignment and correlation between the two
halves of the pair -- and NOT on the movement CSVs.

Gate (all must hold):
  * normalised cross-correlation peak >= --min-corr AT THE SCENE'S OWN LAG
  * both files readable, 36ch/48k on the hoa side

The lag is NOT a dataset-wide constant. The first five scenes all read -10240
samples, which is exactly the trap this project keeps falling into: a small
sample read as a law. Over all 120 it clusters at -10240 / -11264 / -12288 /
-13312 -- multiples of 1024, i.e. a block-quantised processing latency that
differs per scene. So the split RECORDS each scene's lag instead of enforcing
one, and `--lag-family` only flags the odd ones out.

Scenes that fail are listed with their numbers, not silently dropped.

    python3 tools/b3_make_split.py --out data/splits/dml_pairs.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf

ROOT = os.path.expanduser("~/amb_dataset/dml_download/01.REFINED DATA")
GROUPS = {"dialogue": "DIALOGUE/PRE_PROCESSED", "expedition": "EXPEDITION/PRE-PROCESSED"}
LAG_FAMILY = (-13312, -12288, -11264, -10240)   # measured over all 120 scenes


def pair_lag(dry: np.ndarray, hoa_w: np.ndarray, sr: int, span_s: float = 30.0):
    """(lag_samples, normalised peak). Positive lag = dry leads."""
    n = int(min(len(dry), len(hoa_w), sr * span_s))
    a = dry[:n] - dry[:n].mean()
    b = hoa_w[:n] - hoa_w[:n].mean()
    if not np.any(a) or not np.any(b):
        return 0, 0.0
    A = np.fft.rfft(a, 2 * n)
    B = np.fft.rfft(b, 2 * n)
    cc = np.fft.irfft(A * np.conj(B))
    win = int(sr)                                   # +-1 s is far more than the offset
    full = np.concatenate([cc[-win:], cc[:win]])
    i = int(np.argmax(np.abs(full)))
    peak = float(full[i] / (np.linalg.norm(a) * np.linalg.norm(b)))
    return i - win, peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/splits/dml_pairs.json")
    ap.add_argument("--min-corr", type=float, default=0.9)
    ap.add_argument("--lag-tol", type=int, default=64,
                    help="tolerance around a LAG_FAMILY member before a scene is flagged")
    ap.add_argument("--span", type=float, default=30.0)
    args = ap.parse_args()

    kept, rejected = [], []
    for group, rel in GROUPS.items():
        base = os.path.join(ROOT, rel)
        ids = sorted(int(os.path.splitext(f)[0])
                     for f in os.listdir(os.path.join(base, "hoa"))
                     if f.endswith(".wav") and os.path.splitext(f)[0].isdigit())
        for sid in ids:
            dp = os.path.join(base, "dry", f"{sid}.wav")
            hp = os.path.join(base, "hoa", f"{sid}.wav")
            rec = {"group": group, "id": sid, "dry": dp, "hoa": hp}
            if not os.path.exists(dp):
                rec["reason"] = "no dry"
                rejected.append(rec)
                continue
            try:
                d, sr = sf.read(dp, always_2d=True, frames=int(48000 * args.span * 2))
                h, sr2 = sf.read(hp, always_2d=True, frames=int(48000 * args.span * 2))
                info = sf.info(hp)
            except Exception as e:
                rec["reason"] = f"unreadable: {str(e)[:80]}"
                rejected.append(rec)
                continue
            lag, peak = pair_lag(d.mean(1), h[:, 0], sr, args.span)
            rec.update({"sr": sr, "hoa_ch": info.channels, "sec": round(info.frames / sr, 3),
                        "lag": int(lag), "corr": round(peak, 4)})
            if sr != 48000 or sr2 != 48000 or info.channels != 36:
                rec["reason"] = f"format {sr}/{info.channels}"
                rejected.append(rec)
            elif not np.isfinite(peak) or abs(peak) < args.min_corr:
                # `abs(nan) < x` is False: scene 76 (dry all NaN) slipped through
                # this gate on 2026-08-?? and was a false accept (NUMBERS X42)
                rec["reason"] = f"corr {peak:.3f} < {args.min_corr}"
                rejected.append(rec)
            else:
                rec["lag_off_family"] = min(abs(lag - f) for f in LAG_FAMILY) > args.lag_tol
                kept.append(rec)
            print(f"  {group:11s} {sid:4d}  lag {lag:+7d}  corr {peak:+.3f}"
                  f"  {'OK' if 'reason' not in rec else rec['reason']}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"lag_family_samples": list(LAG_FAMILY),
                   "gate": {"min_corr": args.min_corr, "lag_tol": args.lag_tol},
                   "note": "angles are NOT part of this split -- see docs/20_data/B2_CAPTURE_CHECK.md",
                   "kept": kept, "rejected": rejected}, fh, indent=1)

    odd = [r for r in kept if r.get("lag_off_family")]
    if odd:
        print(f"\nkept but lag outside the family (use with care): "
              f"{[(r['group'], r['id'], r['lag']) for r in odd]}")
    hrs = sum(r["sec"] for r in kept) / 3600
    print(f"\nkept {len(kept)}  rejected {len(rejected)}  ({hrs:.2f} h of paired audio)")
    for r in rejected:
        print(f"  REJECT {r['group']}/{r['id']}: {r['reason']}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
