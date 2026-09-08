#!/usr/bin/env python3
"""Dump TRAIN-split windows as (MUSIC peaks + reference trajectory) pairs.

The association scorer (N3) is trained on trajectories, not on separated audio,
so it needs none of the expensive half of `tools/b4_real_eval.py`: no separator,
no SI-SDR, no head. What it needs is exactly what the classical arm sees before
the linker runs -- the per-frame narrowband-MUSIC peaks with their
pseudo-spectrum heights -- plus the reference direction of each source, read
from its isolated render the same way the evaluation reads it.

The draw is a copy of `b4_real_eval.main`'s: same `draw_session` on the session
index, same `load_scene`, same authored levels, same k in {2,3}. Only the SIDE
differs -- this is the only script in the project that reads `--side train`
scenes for FITTING anything, and it never touches val or test.

    python3 tools/dump_assoc_train.py --n 400 --out runs/assoc_train_dump.npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spatial.doa_scored import narrowband_music_peaks_scored_n3  # noqa: E402
from b4_real_eval import (calib_rows, CALIB, CTRL_FPS, DUR, SPLIT, SR,  # noqa: E402
                          draw_session, load_scene, to_ctrl)

ORDER = 5           # the corpus order; matches ck["sep_args"]["order"] in b4


def ref_at(az_ctrl, el_ctrl, t_frames):
    """Reference direction on the frame grid, interpolated on the sphere.

    Interpolating azimuth degrees directly would manufacture a 360-degree sweep
    across the +-180 wrap; the unit vector cannot.
    """
    n = az_ctrl.shape[-1]
    tc = np.linspace(0.0, DUR, n)
    a, e = np.radians(az_ctrl), np.radians(el_ctrl)
    v = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)
    out = np.stack([np.stack([np.interp(t_frames, tc, v[s, :, d])
                              for d in range(3)], -1)
                    for s in range(v.shape[0])], 0)          # (k, n_fr, 3)
    out = out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-12)
    return np.transpose(out, (1, 0, 2))                      # (n_fr, k, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--k", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--seed", type=int, default=1234,
                    help="NOT the evaluation seed 0: the train draw must not be "
                         "confusable with any reported val/test run")
    ap.add_argument("--cone", type=float, default=30.0)
    ap.add_argument("--ksub", type=int, default=3)
    ap.add_argument("--out", default="runs/assoc_train_dump.npz")
    args = ap.parse_args()

    kept = {r["id"]: r for r in json.load(open(SPLIT))["kept"] if r["group"] == "dialogue"}
    calib = {r["id"]: r for r in calib_rows()
             if float(np.nanmedian(r["r2"])) >= 0.95}
    usable = sorted(set(kept) & set(calib))
    side = set(json.load(open("data/splits/dml_scene_split.json"))["train"])
    usable = [i for i in usable if i in side]
    print(f"{len(usable)} TRAIN scenes usable", flush=True)
    session = json.load(open("data/splits/dml_session_index.json"))

    rng = np.random.default_rng(args.seed)
    az_l, el_l, sc_l, ref_l, k_l, t_l = [], [], [], [], [], []
    tries = 0
    while len(k_l) < args.n and tries < args.n * 12:
        tries += 1
        k = int(rng.choice(args.k))
        got = draw_session(session, usable, k, DUR, rng)
        if got is None:
            continue
        ids, offs_list, _t = got
        parts = [load_scene(kept[int(i)], calib[int(i)]["g"], DUR, float(o))
                 for i, o in zip(ids, offs_list)]
        if any(p is None for p in parts):
            continue
        rms = [float(np.sqrt(np.mean(p["hoa"][:, 0] ** 2))) for p in parts]
        if min(rms) < 1e-6:
            continue
        mix = sum(p["hoa"] for p in parts)              # authored levels
        if not np.isfinite(mix).all():
            continue
        n_ctrl = int(DUR * CTRL_FPS) + 1
        az_ref = np.stack([to_ctrl(p["az"], n_ctrl) for p in parts])
        el_ref = np.stack([to_ctrl(p["el"], n_ctrl) for p in parts])

        t, az, el, sc = narrowband_music_peaks_scored_n3(
            mix, SR, ORDER, k, cone_deg=args.cone, k_sub=args.ksub)
        if len(t) == 0 or not np.isfinite(az).any():
            continue
        az_l.append(az.astype(np.float32))
        el_l.append(el.astype(np.float32))
        sc_l.append(sc.astype(np.float32))
        ref_l.append(ref_at(az_ref, el_ref, t).astype(np.float32))
        t_l.append(t.astype(np.float32))
        k_l.append(k)
        if len(k_l) % 25 == 0:
            print(f"  {len(k_l)}/{args.n} windows", flush=True)

    np.savez_compressed(
        args.out,
        n=len(k_l), k=np.array(k_l, np.int32),
        **{f"az{i}": a for i, a in enumerate(az_l)},
        **{f"el{i}": a for i, a in enumerate(el_l)},
        **{f"sc{i}": a for i, a in enumerate(sc_l)},
        **{f"ref{i}": a for i, a in enumerate(ref_l)},
        **{f"t{i}": a for i, a in enumerate(t_l)},
    )
    print(f"wrote {args.out}: {len(k_l)} windows (tries {tries})")


if __name__ == "__main__":
    main()
