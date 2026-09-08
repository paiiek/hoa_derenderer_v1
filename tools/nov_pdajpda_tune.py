#!/usr/bin/env python3
"""H: choose the textbook PDA/JPDA parameters OFFLINE, by angular error.

Same recipe as `tools/nov_rts_tune.py`, for the same reason: replay the 160
tuning-split windows of `runs/b4_val_soft_all.json` (same split, same seed, same
draw loop as `tools/burstiness.py`, so rows pair by (ids, offset)), run the
narrowband-MUSIC front end ONCE per window, and then run every grid point of the
PDA and JPDA filters on that one set of peaks. Each grid point is scored by the
per-window MEDIAN Hungarian angular error against the reference trajectories --
a tracking objective, never SI-SDR, so nothing here selects a knob by the metric
the arm is later judged on. The shipped soft linker and the hard 20 degree gate
are scored on the same peaks for context.

No separator and no head run, so the whole grid costs one front-end pass; that
is what lets a single full val separator run per arm follow at the chosen
setting instead of one run per grid point.

    python3 tools/nov_pdajpda_tune.py --out runs/pda_jpda_tune/tune.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import b4_real_eval as B                                       # noqa: E402
from burstiness import error_series                            # noqa: E402
from nov_rts_tune import to_ctrl                               # noqa: E402
from spatial.doa import narrowband_music_peaks                 # noqa: E402
from spatial.tracking import (_link_soft, link_frames_gated,   # noqa: E402
                              link_frames_pda)

Q_GRID = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]   # deg^2/frame^3
R_GRID = [2.0, 5.0, 10.0, 20.0]               # deg
GATE_GRID = [0.99, 0.999]                     # P_G
LAM_GRID = [1e-4, 1e-3, 1e-2]                 # clutter per deg^2
PD_GRID = [0.9, 0.95, 0.99]


# The grid is STAGED, not factorial, because scoring one arm costs a Hungarian
# pass per control frame: the 1008 factorial points cost about 6 h of replay,
# the two stages together about 25 min. Stage A sweeps the two dynamics
# parameters (q, r) at the centre of the three association parameters; stage B
# sweeps the three association parameters (P_G, lambda, p_D) at stage A's
# winner, passed in with --fix-q / --fix-r. Both stages are reported in full.
CENTRE = {"p_gate": 0.99, "clutter": 1e-3, "p_D": 0.95}


def grid(stage, fix_q=None, fix_r=None):
    if stage == "A":
        for q, r in itertools.product(Q_GRID, R_GRID):
            yield {"q": q, "r_deg": r, **CENTRE}
    else:
        for g, lam, pd in itertools.product(GATE_GRID, LAM_GRID, PD_GRID):
            yield {"q": fix_q, "r_deg": fix_r, "p_gate": g,
                   "clutter": lam, "p_D": pd}


def name(mode, p):
    return (f"{mode}_q{p['q']:g}_r{p['r_deg']:g}_g{p['p_gate']:g}"
            f"_l{p['clutter']:g}_pd{p['p_D']:g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--k", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--side", default="val")
    ap.add_argument("--order", type=int, default=5)
    ap.add_argument("--gate", type=float, default=20.0)
    ap.add_argument("--stage", default="A", choices=["A", "B"])
    ap.add_argument("--modes", nargs="+", default=["pda", "jpda"],
                    help="stage B fixes a DIFFERENT (q, r) per mode, so it is "
                         "run once per mode")
    ap.add_argument("--lam-grid", type=float, nargs="+", default=None,
                    help="override LAM_GRID (used to check that the selected "
                         "clutter density is not on the grid edge)")
    ap.add_argument("--q-grid", type=float, nargs="+", default=None,
                    help="override Q_GRID (used for the low-q extension that "
                         "keeps the PDA optimum off the grid edge)")
    ap.add_argument("--fix-q", type=float, default=None)
    ap.add_argument("--fix-r", type=float, default=None)
    ap.add_argument("--out", default="runs/pda_jpda_tune/tuneA.json")
    args = ap.parse_args()
    if args.stage == "B" and (args.fix_q is None or args.fix_r is None):
        raise SystemExit("stage B needs --fix-q and --fix-r from stage A")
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
    global Q_GRID, LAM_GRID
    if args.q_grid:
        Q_GRID = list(args.q_grid)
    if args.lam_grid:
        LAM_GRID = list(args.lam_grid)
    points = list(grid(args.stage, args.fix_q, args.fix_r))
    modes = tuple(args.modes)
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
        arms = {"soft": _link_soft(az.copy(), el.copy(), args.gate, "cauchy"),
                "hard20": link_frames_gated(az.copy(), el.copy(),
                                            gate_deg=args.gate)}
        for mode in modes:
            for p in points:
                arms[name(mode, p)] = link_frames_pda(az.copy(), el.copy(),
                                                      mode=mode, **p)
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
              f"hard20 {row['hard20']['median']:5.2f}", flush=True)

    names = ["soft", "hard20"] + [name(m, p) for m in modes for p in points]
    base = np.array([r["soft"]["median"] for r in rows])
    summ = {}
    for nm in names:
        v = np.array([r[nm]["median"] for r in rows])
        d = v - base
        summ[nm] = {"mean_of_medians": float(v.mean()),
                    "median_of_medians": float(np.median(v)),
                    "delta_vs_soft_mean": float(d.mean()),
                    "wins_vs_soft": int((d < 0).sum())}
    print(f"\nn={len(rows)}  objective = per-window MEDIAN angular error (deg)")
    best = {}
    for mode in modes:
        cand = [name(mode, p) for p in points]
        b = min(cand, key=lambda n: summ[n]["mean_of_medians"])
        best[mode] = b
        order = sorted(cand, key=lambda n: summ[n]["mean_of_medians"])
        print(f"\n-- {mode}: best {b} mean {summ[b]['mean_of_medians']:.3f} deg")
        for nm in order:
            print(f"   {nm:46s} mean {summ[nm]['mean_of_medians']:6.3f} "
                  f"median {summ[nm]['median_of_medians']:6.3f} "
                  f"delta vs soft {summ[nm]['delta_vs_soft_mean']:+6.3f} "
                  f"wins {summ[nm]['wins_vs_soft']:3d}/{len(rows)}")
        print(f"   {'worst on grid: ' + order[-1]:46s} "
              f"mean {summ[order[-1]]['mean_of_medians']:6.3f}")
    for nm in ("soft", "hard20"):
        print(f"   {nm:46s} mean {summ[nm]['mean_of_medians']:6.3f} "
              f"median {summ[nm]['median_of_medians']:6.3f}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({"n": len(rows), "stage": args.stage,
               "fix": {"q": args.fix_q, "r_deg": args.fix_r},
               "grid": {"q": Q_GRID, "r": R_GRID,
                                        "p_gate": GATE_GRID, "clutter": LAM_GRID,
                                        "p_D": PD_GRID},
               "summary": summ, "best": best, "rows": rows},
              open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
