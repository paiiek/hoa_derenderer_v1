#!/usr/bin/env python3
"""M1: choose the RTS/CV smoother's noise ratio OFFLINE, by angular error.

Replays the same val windows as `runs/b4_val_soft_all.json` (same split, same
seed, same draw loop as `tools/burstiness.py`, so the rows pair by
(ids, offset)), runs the narrowband-MUSIC front end ONCE per window, and links
it with the causal soft linker.  The RTS smoother is then applied to that ONE
set of tracks at every q/r on the grid, and each is scored by the Hungarian
angular error against the reference trajectories.

No separator and no head run here, so the whole grid costs one front-end pass:
this is what lets the paper report a single full val separator run at the
chosen ratio instead of one run per grid point.  The objective is ANGULAR
error, never SI-SDR, so nothing here selects a knob by the metric the arm is
later judged on.  `softfb` and the offline global fit at lam=16 are scored on
the same tracks for context.

    python3 tools/nov_rts_tune.py --out runs/nov_rts_tune.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import b4_real_eval as B                                       # noqa: E402
from burstiness import error_series                            # noqa: E402
from spatial.doa import narrowband_music_peaks                 # noqa: E402
from spatial.tracking import (_link_soft, link_frames_soft_fb,  # noqa: E402
                              link_frames_soft_global, smooth_tracks_rts)

QR_GRID = [1e4, 1e3, 1e2, 30.0, 10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01,
           3e-3, 1e-3, 1e-4]


def to_ctrl(az, el, t, n_ctrl, k):
    """The frame grid -> the control grid, exactly as `classic_tracks` does."""
    good = np.isfinite(az).all(axis=1)
    if good.sum() == 0:
        return None
    idx = np.where(good)[0]
    near = idx[np.argmin(np.abs(np.arange(len(t))[:, None] - idx[None, :]), axis=1)]
    a, e = az[near], el[near]
    tc = np.linspace(0.0, B.DUR, n_ctrl)
    return (np.stack([np.interp(tc, t, a[:, j]) for j in range(k)]),
            np.stack([np.interp(tc, t, e[:, j]) for j in range(k)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--k", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--side", default="val")
    ap.add_argument("--order", type=int, default=5)
    ap.add_argument("--gate", type=float, default=20.0)
    ap.add_argument("--out", default="runs/nov_rts_tune.json")
    args = ap.parse_args()
    assert args.side != "test", "test is closed"

    kept = {r["id"]: r for r in json.load(open(B.SPLIT))["kept"]
            if r["group"] == "dialogue"}
    calib = {r["id"]: r for r in B.calib_rows()
             if float(np.nanmedian(r["r2"])) >= 0.95}
    usable = sorted(set(kept) & set(calib))
    side = set(json.load(open("data/splits/dml_scene_split.json"))[args.side])
    usable = [i for i in usable if i in side]
    session = json.load(open("data/splits/dml_session_index.json"))
    rng = np.random.default_rng(args.seed)
    n_ctrl = int(B.DUR * B.CTRL_FPS) + 1
    rows, tries = [], 0
    while len(rows) < args.n and tries < args.n * 12:
        tries += 1
        k = int(rng.choice(args.k))
        got = B.draw_session(session, usable, k, B.DUR, rng)
        if got is None:
            continue
        ids, offs_list, t_session = got
        parts = [B.load_scene(kept[int(i)], calib[int(i)]["g"], B.DUR, float(o))
                 for i, o in zip(ids, offs_list)]
        if any(p is None for p in parts):
            continue
        rms = [float(np.sqrt(np.mean(p["hoa"][:, 0] ** 2))) for p in parts]
        if min(rms) < 1e-6:
            continue
        mix = sum(p["hoa"] for p in parts)
        dry = np.stack([p["dry"][: len(mix)] for p in parts])
        if not np.isfinite(dry).all() or not np.isfinite(mix).all():
            continue
        Gr = dry @ dry.T
        if not np.isfinite(Gr).all() or np.linalg.cond(Gr) > 1e8:
            continue
        az_ref = np.stack([B.to_ctrl(p["az"], n_ctrl) for p in parts])
        el_ref = np.stack([B.to_ctrl(p["el"], n_ctrl) for p in parts])
        t, az, el = narrowband_music_peaks(mix, B.SR, args.order, k,
                                           k_sub=3, cone_deg=30.0)
        if len(t) == 0:
            continue
        sa, se = _link_soft(az.copy(), el.copy(), args.gate, "cauchy")
        arms = {"soft": (sa, se)}
        fa, fe = link_frames_soft_fb(az.copy(), el.copy(), gate_deg=args.gate)
        arms["softfb"] = (fa, fe)
        ga, ge = link_frames_soft_global(az.copy(), el.copy(),
                                         gate_deg=args.gate, lam=16.0)
        arms["softglobal16"] = (ga, ge)
        for qr in QR_GRID:
            arms[f"rts{qr:g}"] = smooth_tracks_rts(sa, se, qr=qr)
        row = {"ids": [int(i) for i in ids], "k": k, "offset_s": float(t_session)}
        ok = True
        for nm, (a, e) in arms.items():
            cc = to_ctrl(a, e, t, n_ctrl, k)
            if cc is None:
                ok = False
                break
            er = error_series(az_ref, el_ref, cc[0], cc[1])
            row[nm] = {"median": float(np.nanmedian(er)),
                       "mean": float(np.nanmean(er))}
        if not ok:
            continue
        rows.append(row)
        print(f"[{len(rows):3d}/{args.n}] k={k} soft {row['soft']['median']:5.2f} "
              f"rts1 {row['rts1']['median']:5.2f} "
              f"rts0.01 {row['rts0.01']['median']:5.2f}", flush=True)

    names = ["soft", "softfb", "softglobal16"] + [f"rts{q:g}" for q in QR_GRID]
    summ = {}
    base = np.array([r["soft"]["median"] for r in rows])
    print(f"\nn={len(rows)}  objective = per-window MEDIAN angular error (deg)")
    for nm in names:
        v = np.array([r[nm]["median"] for r in rows])
        d = v - base
        summ[nm] = {"median_of_medians": float(np.median(v)),
                    "mean_of_medians": float(v.mean()),
                    "delta_vs_soft_mean": float(d.mean()),
                    "wins_vs_soft": int((d < 0).sum())}
        print(f"  {nm:14s} mean {v.mean():6.3f}  median {np.median(v):6.3f}  "
              f"delta vs soft {d.mean():+6.3f}  wins {int((d < 0).sum()):3d}/{len(rows)}")
    best = min([f"rts{q:g}" for q in QR_GRID],
               key=lambda n: summ[n]["mean_of_medians"])
    print(f"\nbest RTS ratio on angle: {best} "
          f"(q/r = {best[3:]}), mean {summ[best]['mean_of_medians']:.3f} deg")
    json.dump({"n": len(rows), "grid": QR_GRID, "summary": summ,
               "best": best, "rows": rows}, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
