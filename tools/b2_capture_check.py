#!/usr/bin/env python
"""B2 -- does the captured trajectory actually describe the recorded HOA?

Everything downstream (the held-out split, the real-data claim) rests on one
unverified assumption: that `movements/<id>.csv` is the direction of
`hoa/<id>.wav`. Nothing has ever checked it against the real recordings, and
`OSC_TO_ENGINE` in spatial/trajectory.py is explicitly labelled an assumption.

This reads the direction straight out of their HOA (FOA intensity, which is
invariant to the N3D/SN3D scale because it divides by the same factor on both
axes) and compares it to the CSV, per frame, on active frames only.

It also scores every axis permutation x sign combination of the CSV's xyz. If
the assumed mapping is right it must win; if another one wins by a wide margin,
the assumption is wrong and every real-data number would inherit the error.

    python3 tools/b2_capture_check.py --group dialogue --n 12
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spatial.conventions import angular_error_deg  # noqa: E402
from spatial.trajectory import load_osc_csv, resample  # noqa: E402

ROOT = os.path.expanduser("~/amb_dataset/dml_download/01.REFINED DATA")
GROUPS = {"dialogue": "DIALOGUE/PRE_PROCESSED", "expedition": "EXPEDITION/PRE-PROCESSED"}

FPS = 25.0                      # analysis rate; the captures are ~10 fps median


def control_instrument():
    """Prove the reader before believing any negative it produces.

    Failure mode 4 of this project is 'concluding a negative without a control'.
    So: encode a known direction with the authority module and read it back.
    (`encode` takes RADIANS -- passing degrees makes it read back 51 degrees
    wrong and looks exactly like a real disagreement. That cost an hour once.)
    """
    from spatial.conventions import encode  # local: keeps the import surface small
    sr = 48000
    mono = np.random.default_rng(0).standard_normal(sr * 2)
    worst = 0.0
    for az, el in [(30, 0), (-120, 20), (0, -45), (150, -10)]:
        x = np.asarray(encode(mono, np.radians(az), np.radians(el), 5))
        a, e, _ = foa_doa_framewise(x, sr, FPS)
        worst = max(worst, abs(float(np.median(a)) - az), abs(float(np.median(e)) - el))
    if worst > 1e-6:
        raise SystemExit(f"instrument control FAILED: {worst:.3f} deg off a known direction")
    return worst


def foa_doa_framewise(x: np.ndarray, sr: int, fps: float):
    """Active-intensity DoA per frame from the first four ACN channels.

    Returns (az_deg, el_deg, energy) each of length n_frames. Direction only --
    magnitude is left alone because the degree-1 normalisation of this dataset
    is not established (see DML_RECEIVED.md).
    """
    w, y, z, xx = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
    hop = int(round(sr / fps))
    n = len(w) // hop
    az = np.empty(n); el = np.empty(n); en = np.empty(n)
    for i in range(n):
        s = slice(i * hop, (i + 1) * hop)
        ix, iy, iz = float(np.mean(w[s] * xx[s])), float(np.mean(w[s] * y[s])), float(np.mean(w[s] * z[s]))
        en[i] = float(np.mean(w[s] ** 2))
        r = np.hypot(np.hypot(ix, iy), iz)
        if r < 1e-20:
            az[i] = el[i] = np.nan
            continue
        az[i] = np.degrees(np.arctan2(iy, ix))
        el[i] = np.degrees(np.arcsin(np.clip(iz / r, -1, 1)))
    return az, el, en


def csv_angles(path: str, n_frames: int, perm=(0, 1, 2), sign=(1, 1, 1)):
    """CSV direction resampled onto the analysis grid, under one axis mapping."""
    t = load_osc_csv(path)
    _, xyz = resample(t, fps=FPS)
    v = xyz[:, list(perm)] * np.asarray(sign, float)
    r = np.linalg.norm(v, axis=1)
    az = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    el = np.degrees(np.arcsin(np.clip(np.divide(v[:, 2], np.where(r > 0, r, 1)), -1, 1)))
    az[r <= 1e-9] = np.nan
    el[r <= 1e-9] = np.nan
    m = min(len(az), n_frames)
    return az[:m], el[:m], m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="dialogue", choices=list(GROUPS))
    ap.add_argument("--n", type=int, default=12, help="scenes to check")
    ap.add_argument("--ids", type=int, nargs="*", default=None)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    print(f"instrument control: {control_instrument():.2e} deg off a known direction (pass)")
    base = os.path.join(ROOT, GROUPS[args.group])
    ids = args.ids or sorted(
        int(os.path.splitext(f)[0]) for f in os.listdir(os.path.join(base, "hoa"))
        if f.endswith(".wav") and os.path.splitext(f)[0].isdigit())[: args.n]

    combos = [(p, s) for p in itertools.permutations((0, 1, 2))
              for s in itertools.product((1, -1), repeat=3)]
    scores = {f"{p}{s}": [] for p, s in combos}
    per_scene = []

    for sid in ids:
        h, sr = sf.read(os.path.join(base, "hoa", f"{sid}.wav"), always_2d=True)
        az_m, el_m, en = foa_doa_framewise(h, sr, FPS)
        # active frames only: the silent ones have no direction to agree with,
        # and charging them is the scoring artifact this project already hit once.
        thr = np.nanmax(en) * 1e-3
        act = en > thr
        row = {"id": sid, "frames": int(len(en)), "active": int(act.sum())}
        for p, s in combos:
            az_c, el_c, m = csv_angles(os.path.join(base, "movements", f"{sid}.csv"),
                                       len(en), p, s)
            a = act[:m]
            e = angular_error_deg(az_m[:m][a], el_m[:m][a], az_c[a], el_c[a])
            e = e[np.isfinite(e)]
            v = float(np.median(e)) if e.size else float("nan")
            scores[f"{p}{s}"].append(v)
            if (p, s) == ((1, 0, 2), (1, -1, 1)):        # OSC_TO_ENGINE, the assumption
                row["assumed_deg"] = v
                row["overlap_frames"] = int(a.sum())
        per_scene.append(row)
        print(f"  id {sid:4d}  frames {row['frames']:5d}  active {row['active']:5d}  "
              f"assumed mapping median {row.get('assumed_deg', float('nan')):.1f} deg")

    rank = sorted(((float(np.nanmedian(v)), k) for k, v in scores.items()))
    print("\n| rank | perm/sign | median over scenes (deg) |")
    print("|---|---|---|")
    for i, (v, k) in enumerate(rank[:6], 1):
        tag = "  <-- OSC_TO_ENGINE" if k == "(1, 0, 2)(1, -1, 1)" else ""
        print(f"| {i} | `{k}`{tag} | {v:.1f} |")
    assumed = float(np.nanmedian(scores["(1, 0, 2)(1, -1, 1)"]))
    print(f"\nassumed mapping: {assumed:.1f} deg median; best: {rank[0][0]:.1f} deg "
          f"({rank[0][1]})")
    print("chance level for a random direction pair is ~90 deg.")

    if args.out:
        with open(args.out, "w") as fh:
            json.dump({"group": args.group, "ids": ids, "per_scene": per_scene,
                       "ranking": [{"mapping": k, "median_deg": v} for v, k in rank]},
                      fh, indent=1)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
