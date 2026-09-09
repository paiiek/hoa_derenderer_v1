#!/usr/bin/env python3
"""X49: parameter sensitivity of true PDA/JPDA against the soft weight's scale c.

The cold review of 2026-09-07 said the paper's "cost, not accuracy" framing
(one scale c against JPDA's five parameters q, r, P_G, lambda, p_D) is only a
claim until someone measures how much each arm's gain over the hard gate MOVES
when its knobs move. This tool measures that, on the TUNING split only.

Two metrics, because only one of them is affordable over a whole grid:

* ANGLE (per-window median Hungarian angular error, deg) -- the objective the
  PDA/JPDA parameters were actually selected on. Every grid point of
  `runs/pda_jpda_tune/tune*.json` already carries it per window, so the full
  grid is pure re-aggregation. The soft arm's c sweep is scored on the same 160
  windows by the same replay (`--sweep-soft`, one front-end pass, no separator).
* SI-SDR (dB) -- one full separator run per point, so it exists only for the
  five soft c runs of X26 and for the stage-B association sub-grid of true JPDA
  run for this row (`runs/sens/run_jpda_grid.sh`, 18 points, complete over
  (P_G, lambda, p_D) at the frozen (q, r)). The (q, r) axes are reported in
  angle only, and that limit is stated in the output.

Everything is paired window-by-window against the hard 20 deg gate by
(ids, offset), with the repo's 10^4 percentile bootstrap at seed 0.
Re-aggregation plus, optionally, the soft replay. NEVER --side test.

    python3 tools/sens_pda_vs_soft.py --sweep-soft   # replay, writes tune_soft_c.json
    python3 tools/sens_pda_vs_soft.py               # aggregate, writes runs/sens_pda_vs_soft.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from assoc_jpda_report import boot, load, pair                 # noqa: E402

TUNE = "runs/pda_jpda_tune/"
SOFT_C = TUNE + "tune_soft_c.json"
# X26's five soft runs: c = 20 is the shipped setting (b4_val_soft_all.json).
SOFT_SISDR = {10: "b4_val_softg10.json", 20: "b4_val_soft_all.json",
              40: "b4_val_softg40.json", 80: "b4_val_softg80.json",
              160: "b4_val_softg160.json"}
HARD_SISDR = "b4_val_nbmusic_dis.json"
C_GRID = [5.0, 10.0, 20.0, 40.0, 80.0, 160.0]
FROZEN = {"jpda": "jpda_q1_r10_g0.999_l0.0001_pd0.9",
          "pda": "pda_q0.03_r5_g0.99_l0.001_pd0.99"}


# ---------------------------------------------------------------- soft replay
def sweep_soft(n, seed, order, out):
    """Score the soft linker at every c on the same 160 tuning windows.

    Byte-for-byte the replay loop of tools/nov_pdajpda_tune.py (same split,
    same seed, same draw loop, one narrowband-MUSIC pass per window), with the
    PDA/JPDA grid replaced by a sweep of the Cauchy scale c. Angular error
    only; no separator and no head are run.
    """
    import b4_real_eval as B
    from burstiness import error_series
    from nov_rts_tune import to_ctrl
    from spatial.doa import narrowband_music_peaks
    from spatial.tracking import _link_soft, link_frames_gated

    kept = {r["id"]: r for r in json.load(open(B.SPLIT))["kept"]
            if r["group"] == "dialogue"}
    calib = {r["id"]: r for r in B.calib_rows()
             if float(np.nanmedian(r["r2"])) >= 0.95}
    usable = sorted(set(kept) & set(calib))
    side = set(json.load(open("data/splits/dml_scene_split.json"))["val"])
    usable = [i for i in usable if i in side]
    session = json.load(open("data/splits/dml_session_index.json"))
    rng = np.random.default_rng(seed)
    n_ctrl = int(B.DUR * B.CTRL_FPS) + 1
    rows, tries = [], 0
    while len(rows) < n and tries < n * 12:
        tries += 1
        k = int(rng.choice([2, 3]))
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
        t, az, el = narrowband_music_peaks(mix, B.SR, order, k,
                                           k_sub=3, cone_deg=30.0)
        if len(t) == 0:
            continue
        arms = {"hard20": link_frames_gated(az.copy(), el.copy(), gate_deg=20.0)}
        for c in C_GRID:
            arms[f"soft_c{c:g}"] = _link_soft(az.copy(), el.copy(), c, "cauchy")
        row = {"ids": [int(i) for i in ids], "k": k,
               "offset_s": float(t_session)}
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
        print(f"[{len(rows):3d}/{n}] k={k} hard20 {row['hard20']['median']:5.2f} "
              f"c20 {row['soft_c20']['median']:5.2f}", flush=True)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump({"n": len(rows), "c_grid": C_GRID, "seed": seed, "side": "val",
               "rows": rows}, open(out, "w"), indent=1)
    print("wrote", out)


# ------------------------------------------------------------------ aggregate
def paired_angle(rows, arm, base="hard20"):
    """Paired (arm - hard20) median angular error, deg. Negative = arm better."""
    d = np.array([r[arm]["median"] - r[base]["median"] for r in rows])
    mu, lo, hi = boot(d)
    return {"n": len(d), "mean": mu, "lo": lo, "hi": hi,
            "median": float(np.median(d)),
            "wins": int((d < 0).sum())}


def paired_sisdr(a_rows, b_rows):
    """Paired (a - b) SI-SDR of the classical arm, dB, and its angle."""
    p = pair(b_rows, a_rows)          # pair() asserts equal length both ways
    d = np.array([x["classic_cond"]["si_sdr"] - y["classic_cond"]["si_sdr"]
                  for y, x in p])
    ang = np.array([x["classic_deg"] - y["classic_deg"] for y, x in p])
    mu, lo, hi = boot(d)
    amu, alo, ahi = boot(ang)
    return {"n": len(d), "mean": mu, "lo": lo, "hi": hi,
            "median": float(np.median(d)), "wins": int((d > 0).sum()),
            "angle_mean": amu, "angle_lo": alo, "angle_hi": ahi}


def spread(points, tol, better="max"):
    """min/max/range over a dict {name: gain} and how many are within tol of best.

    `better="max"` for SI-SDR gain (more dB is better), `"min"` for a paired
    angular difference (more negative is better).
    """
    v = {k: float(x) for k, x in points.items()}
    best = max(v.values()) if better == "max" else min(v.values())
    near = [k for k, x in v.items()
            if (best - x if better == "max" else x - best) <= tol]
    lo_k = min(v, key=v.get)
    hi_k = max(v, key=v.get)
    return {"n_points": len(v), "min": v[lo_k], "min_at": lo_k,
            "max": v[hi_k], "max_at": hi_k, "range": v[hi_k] - v[lo_k],
            "best": best, "tol": tol, "n_within_tol": len(near),
            "frac_within_tol": len(near) / len(v)}


def grid_angle(mode):
    """Paired angular gain over hard20 at every grid point of `mode`."""
    out = {}
    for f in sorted(glob.glob(TUNE + "tune*.json")):
        if os.path.basename(f) == os.path.basename(SOFT_C):
            continue
        d = json.load(open(f))
        arms = [k for k in d["rows"][0] if k.startswith(mode + "_")]
        for a in arms:
            out.setdefault(a, paired_angle(d["rows"], a))
    return out


def jpda_sisdr_grid(hard):
    out = {}
    for f in sorted(glob.glob("runs/sens/val_jpda_*.json")):
        tag = os.path.basename(f)[len("val_jpda_"):-len(".json")]
        try:
            out[tag] = paired_sisdr(json.load(open(f))["rows"], hard)
        except (AssertionError, KeyError) as e:      # run still in flight
            print(f"  skip {tag}: {e}")
    return out


def fmt(g, unit):
    return (f"{g['mean']:+.2f} [{g['lo']:+.2f}, {g['hi']:+.2f}] {unit}"
            f"  median {g['median']:+.2f}  wins {g['wins']}/{g['n']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-soft", action="store_true")
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--order", type=int, default=5)
    ap.add_argument("--out", default="runs/sens_pda_vs_soft.json")
    args = ap.parse_args()
    if args.sweep_soft:
        return sweep_soft(args.n, args.seed, args.order, SOFT_C)

    res = {"side": "val", "note": "tuning split only; re-aggregation "
           "(+ the soft c replay). Paired vs the hard 20 deg gate."}

    # -- angle, full grid ----------------------------------------------------
    print("== paired angular gain over hard20 (deg, negative = better)\n")
    res["angle"] = {}
    for mode in ("jpda", "pda"):
        g = grid_angle(mode)
        res["angle"][mode] = {"points": g,
                              "frozen": FROZEN[mode],
                              "frozen_gain": g[FROZEN[mode]],
                              "spread": spread({k: v["mean"] for k, v in g.items()},
                                               0.25, "min")}
        s = res["angle"][mode]["spread"]
        print(f"{mode}: frozen {FROZEN[mode]}\n   {fmt(g[FROZEN[mode]], 'deg')}")
        print(f"   grid n={s['n_points']}  span {s['min']:+.2f} .. {s['max']:+.2f} "
              f"(range {s['range']:.2f} deg)  best {s['best']:+.2f} at {s['min_at']}"
              f"  within 0.25 deg of best: {s['n_within_tol']}/{s['n_points']}")
        print(f"   worst point {s['max_at']}\n")
    if os.path.exists(SOFT_C):
        d = json.load(open(SOFT_C))
        g = {f"c{c:g}": paired_angle(d["rows"], f"soft_c{c:g}") for c in d["c_grid"]}
        res["angle"]["soft"] = {"points": g, "frozen": "c20",
                                "frozen_gain": g["c20"],
                                "spread": spread({k: v["mean"] for k, v in g.items()},
                                                 0.25, "min")}
        s = res["angle"]["soft"]["spread"]
        print(f"soft: frozen c=20\n   {fmt(g['c20'], 'deg')}")
        print(f"   c grid n={s['n_points']}  span {s['min']:+.2f} .. {s['max']:+.2f} "
              f"(range {s['range']:.2f} deg)  within 0.25 deg of best: "
              f"{s['n_within_tol']}/{s['n_points']}\n")
    else:
        print(f"soft: {SOFT_C} missing -- run --sweep-soft first\n")

    # -- SI-SDR, where it exists --------------------------------------------
    print("== paired SI-SDR gain over hard20 (dB)\n")
    hard = load(HARD_SISDR)
    res["si_sdr"] = {}
    g = {f"c{c:g}": paired_sisdr(load(f), hard) for c, f in SOFT_SISDR.items()}
    res["si_sdr"]["soft"] = {"points": g, "frozen": "c20",
                             "frozen_gain": g["c20"],
                             "spread": spread({k: v["mean"] for k, v in g.items()},
                                              0.25, "max")}
    s = res["si_sdr"]["soft"]["spread"]
    print(f"soft: frozen c=20  {fmt(g['c20'], 'dB')}")
    print(f"   c grid n={s['n_points']}  span {s['min']:+.2f} .. {s['max']:+.2f} "
          f"(range {s['range']:.2f} dB)  within 0.25 dB of best: "
          f"{s['n_within_tol']}/{s['n_points']}\n")
    gj = jpda_sisdr_grid(hard)
    if gj:
        fz = "g0.999_l1e-4_pd0.9"
        res["si_sdr"]["jpda"] = {"points": gj, "frozen": fz,
                                 "frozen_gain": gj.get(fz),
                                 "spread": spread({k: v["mean"] for k, v in gj.items()},
                                                  0.25, "max"),
                                 "axes": "P_G x lambda x p_D at the frozen "
                                         "(q=1, r=10); q and r are angle-only"}
        s = res["si_sdr"]["jpda"]["spread"]
        if fz in gj:
            print(f"jpda: frozen {fz}  {fmt(gj[fz], 'dB')}")
        print(f"   stage-B grid n={s['n_points']}  span {s['min']:+.2f} .. "
              f"{s['max']:+.2f} (range {s['range']:.2f} dB)  within 0.25 dB of "
              f"best: {s['n_within_tol']}/{s['n_points']}")
        print(f"   worst {s['min_at']}  best {s['max_at']}\n")
    else:
        print("jpda SI-SDR grid not present (runs/sens/val_jpda_*.json)\n")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
