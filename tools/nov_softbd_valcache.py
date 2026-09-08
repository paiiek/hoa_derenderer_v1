#!/usr/bin/env python3
"""N1 iteration 3: cache the val front end ONCE so the counter can be swept offline.

Replays the same val windows as `runs/b4_val_nov_softbd.json` -- same split, same
seed, same draw loop as `tools/burstiness.py`, so rows pair by (ids, offset) --
and stores, per window: the scored narrowband-MUSIC peaks at k_max = 3 (with the
across-band coherence), the true k, and the d13 feature the C4 counter reads.

Nothing here runs the separator or the head, so a threshold sweep over the
counter costs seconds instead of a val run. The tuning split is the right place
to calibrate a threshold (paper protocol 2); the objective swept here is
**k-hat accuracy**, a counting objective, never SI-SDR.

    python3 tools/nov_softbd_valcache.py --out runs/nov_softbd_valcache.npz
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
from count_k import features                                   # noqa: E402
from spatial.doa import narrowband_music_peaks_scored          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--k", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--side", default="val")
    ap.add_argument("--order", type=int, default=5)
    ap.add_argument("--out", default="runs/nov_softbd_valcache.npz")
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
    store, meta, tries = {}, [], 0
    while len(meta) < args.n and tries < args.n * 12:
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
        i = len(meta)
        t, az, el, sc, co = narrowband_music_peaks_scored(
            mix, B.SR, args.order, 3, return_coh=True)
        f13 = features(mix, B.SR, args.order, None)
        store[f"az{i}"], store[f"el{i}"] = az, el
        store[f"sc{i}"], store[f"co{i}"] = sc, co
        meta.append({"ids": [int(x) for x in ids], "k": k,
                     "offset_s": float(t_session),
                     "d13": float(f13["d13"]), "d12": float(f13["d12"]),
                     "d23": float(f13["d23"]), "spread": float(f13["spread"])})
        print(f"[{i + 1:3d}/{args.n}] k={k} d13={f13['d13']:.1f}", flush=True)
    store["k"] = np.array([m["k"] for m in meta])
    np.savez(args.out, **store)
    json.dump({"n": len(meta), "rows": meta},
              open(args.out.replace(".npz", ".json"), "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
