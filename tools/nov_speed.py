#!/usr/bin/env python3
"""Per-window mean angular SPEED of the reference trajectory (val), for the N5 split.

The reviewer objection to a heavy smoothness prior is that it exploits sources
that barely move. That is a question about the DATA, so it is answered without
re-running any arm: this replays the same draw loop as `tools/burstiness.py`
(same seed, same n, so rows pair by (ids, offset_s) with every b4 run) and
records only the reference trajectory's speed. No front end, no separator, no
head, no GPU, no test split.

Speed per source = mean over frames of the great-circle angle between
consecutive control-grid directions, times CTRL_FPS -> deg/s. The window's
speed is the mean over its sources.

    python3 tools/nov_speed.py --out runs/val_refspeed.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import b4_real_eval as B                                   # noqa: E402
from spatial.conventions import unit_vector                # noqa: E402


def speed_deg_s(az, el, fps):
    u = np.stack([unit_vector(a, e) for a, e in zip(az, el)])
    d = np.degrees(np.arccos(np.clip((u[1:] * u[:-1]).sum(-1), -1.0, 1.0)))
    return float(np.nanmean(d) * fps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--k", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--side", default="val")
    ap.add_argument("--out", default="runs/val_refspeed.json")
    args = ap.parse_args()
    assert args.side != "test", "test is closed"

    kept = {r["id"]: r for r in json.load(open(B.SPLIT))["kept"] if r["group"] == "dialogue"}
    calib = {r["id"]: r for r in B.calib_rows()
             if float(np.nanmedian(r["r2"])) >= 0.95}
    usable = sorted(set(kept) & set(calib))
    side = set(json.load(open("data/splits/dml_scene_split.json"))[args.side])
    usable = [i for i in usable if i in side]
    session = json.load(open("data/splits/dml_session_index.json"))
    rng = np.random.default_rng(args.seed)
    rows, tries = [], 0
    n_ctrl = int(B.DUR * B.CTRL_FPS) + 1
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
        sp = [speed_deg_s(az_ref[i], el_ref[i], B.CTRL_FPS) for i in range(k)]
        rows.append({"ids": [int(i) for i in ids], "k": k,
                     "offset_s": float(t_session),
                     "speed_deg_s": float(np.mean(sp)),
                     "speed_max_deg_s": float(np.max(sp)),
                     "speed_per_source": [float(s) for s in sp]})
        print(f"[{len(rows):3d}] k={k} speed {rows[-1]['speed_deg_s']:7.2f} deg/s",
              flush=True)
    json.dump({"n": len(rows), "fps": B.CTRL_FPS, "rows": rows}, open(args.out, "w"))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
