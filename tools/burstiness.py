#!/usr/bin/env python3
"""Why does the soft linker win in dB when its median angle barely moves?

Table 2 says hard-180 and soft differ by 0.13 degrees of median error yet by
0.56 dB of SI-SDR. A median hides the SHAPE of the error over time: a hard gate
that rejects a fast peak holds the track still, so its error grows in a BURST
(a long run of bad frames) that a separator conditioned frame-by-frame pays
for in full, while a continuous weight spreads the same angular budget thinly.

This replays the val windows of `b4_val_soft_all.json` (same seed, same draw
loop, so the rows pair by (ids, offset)), runs the narrowband MUSIC front end
ONCE and links it twice -- hard 20 deg and soft -- and keeps the per-frame
Hungarian error SERIES instead of its median. No separator, no head, no test.

    python3 tools/burstiness.py --out runs/val_burstiness.json
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import b4_real_eval as B                                   # noqa: E402
from spatial.conventions import angular_error_deg          # noqa: E402

BAD_DEG = 20.0                                             # the gate's own scale


def error_series(az_ref, el_ref, az, el):
    k, n = az_ref.shape
    out = np.empty(n)
    for f in range(n):
        cost = np.array([[angular_error_deg(az_ref[i, f], el_ref[i, f], az[j, f], el[j, f])
                          for j in range(k)] for i in range(k)])
        r, c = linear_sum_assignment(np.nan_to_num(cost, nan=180.0))
        out[f] = float(cost[r, c].mean())
    return out


def longest_run(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def stats(e):
    bad = e > BAD_DEG
    return {"median": float(np.nanmedian(e)), "mean": float(np.nanmean(e)),
            "p90": float(np.nanpercentile(e, 90)), "std": float(np.nanstd(e)),
            "frac_bad": float(bad.mean()), "longest_bad_run": int(longest_run(bad)),
            "jitter": float(np.nanmean(np.abs(np.diff(e))))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--k", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--side", default="val")
    ap.add_argument("--order", type=int, default=5)
    ap.add_argument("--extra-gates", type=float, nargs="*", default=[180.0],
                    help="extra hard gates to profile; 180 = no rejection, the row "
                         "whose median angle is 0.13 deg from soft's")
    ap.add_argument("--out", default="runs/val_burstiness.json")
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
        row = {"ids": [int(i) for i in ids], "k": k, "offset_s": float(t_session)}
        arms = [("hard", "gate", 20.0), ("soft", "soft", 20.0)] + \
               [(f"hard{int(g)}", "gate", float(g)) for g in args.extra_gates]
        for arm, tracker, g in arms:
            cl = B.classic_tracks(mix, k, args.order, n_ctrl, tracker=tracker, spec="nbmusic",
                                  hard_gate_deg=g)
            if cl is None:
                row = None
                break
            az_c, el_c, _ = cl
            e = error_series(az_ref, el_ref, az_c, el_c)
            row[arm] = stats(e)
            row[arm]["series"] = [round(float(v), 2) for v in e]
        if row is None:
            continue
        rows.append(row)
        print(f"[{len(rows):3d}] k={k} hard med {row['hard']['median']:5.1f} run {row['hard']['longest_bad_run']:3d} | "
              f"soft med {row['soft']['median']:5.1f} run {row['soft']['longest_bad_run']:3d}", flush=True)
    json.dump({"n": len(rows), "bad_deg": BAD_DEG, "fps": B.CTRL_FPS, "rows": rows},
              open(args.out, "w"))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
