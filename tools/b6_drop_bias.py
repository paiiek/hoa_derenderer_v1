#!/usr/bin/env python
"""Is the 14% of windows the gates throw away a random 14%?

`real_data_eval.md` §6 said the drop "is assumed to be independent of direction,
not verified". Assumptions in a limitations list are where results go to hide, so
this measures it. The gates are local alignment (cross-correlation peak < 0.3)
and activity (silent dry or silent W); none of them mentions direction, but the
question is whether they CORRELATE with one, which is a different question and
an empirical one.

For each candidate window the direction is readable from the HOA whether or not
the window survives -- the gates operate on the dry/W levels, not on the
direction -- so the kept and dropped populations can be compared directly.

    python3 tools/b6_drop_bias.py --per-scene 6
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from b4_calibrate_hoa import frame_directions  # noqa: E402
from b4_real_eval import calib_rows, CALIB, CTRL_FPS, DUR, SPLIT, load_scene  # noqa: E402


def raw_window_stats(rec, offset_s, dur):
    """Direction and level of a window, read WITHOUT any of the gates."""
    info = sf.info(rec["hoa"])
    start = int(offset_s * info.samplerate)
    n = int(dur * info.samplerate)
    if info.frames < start + n:
        return None
    h, sr = sf.read(rec["hoa"], start=start, frames=n, always_2d=True)
    if h.shape[1] != 36:
        return None
    az, el, amp = frame_directions(h, sr, int(sr / CTRL_FPS))
    ok = np.isfinite(az)
    if ok.sum() < 5:
        return None
    return {"az": float(np.degrees(np.nanmedian(az[ok]))),
            "el": float(np.degrees(np.nanmedian(el[ok]))),
            "w_rms_db": float(20 * np.log10(np.sqrt(np.mean(h[:, 0] ** 2)) + 1e-20)),
            "motion": float(np.degrees(np.nanmax(az[ok]) - np.nanmin(az[ok])))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-scene", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/b6_drop_bias.json")
    args = ap.parse_args()

    kept = {r["id"]: r for r in json.load(open(SPLIT))["kept"] if r["group"] == "dialogue"}
    calib = {r["id"]: r for r in calib_rows()
             if float(np.nanmedian(r["r2"])) >= 0.95}
    usable = sorted(set(kept) & set(calib))
    rng = np.random.default_rng(args.seed)

    rows = []
    for sid in usable:
        for off in rng.uniform(5.0, 25.0, size=args.per_scene):
            raw = raw_window_stats(kept[sid], float(off), DUR)
            if raw is None:
                continue                      # not a gate: the file is too short
            got = load_scene(kept[sid], calib[sid]["g"], DUR, float(off))
            raw.update({"id": int(sid), "offset_s": float(off),
                        "kept": got is not None})
            rows.append(raw)

    k = np.array([r["kept"] for r in rows])
    print(f"{len(rows)} windows, kept {k.mean():.1%}")

    def cmp(field, circular=False):
        a = np.array([r[field] for r in rows])
        if circular:
            # azimuth: compare the resultant-vector length, not the mean
            def R(x):
                v = np.exp(1j * np.radians(x))
                return float(np.abs(v.mean()))
            print(f"  {field:9s} kept R={R(a[k]):.3f}  dropped R={R(a[~k]):.3f} "
                  f"(1 = all one direction, 0 = uniform)")
            return
        from scipy.stats import mannwhitneyu
        u, p = mannwhitneyu(a[k], a[~k]) if (~k).sum() and k.sum() else (np.nan, np.nan)
        print(f"  {field:9s} kept median {np.median(a[k]):+8.2f}  "
              f"dropped {np.median(a[~k]):+8.2f}   Mann-Whitney p={p:.4f}"
              f"{'   <-- BIASED' if p < 0.01 else ''}")

    print("kept vs dropped windows:")
    cmp("az", circular=True)
    cmp("el")
    cmp("w_rms_db")
    cmp("motion")

    # elevation is the axis the corpus is already short of, so give it its own read
    el = np.array([r["el"] for r in rows])
    horiz = np.abs(el) < 1.0
    if horiz.any() and (~horiz).any():
        print(f"  horizontal windows kept {k[horiz].mean():.1%} vs "
              f"elevated kept {k[~horiz].mean():.1%}")

    with open(args.out, "w") as fh:
        json.dump({"n": len(rows), "kept_frac": float(k.mean()), "rows": rows}, fh)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
