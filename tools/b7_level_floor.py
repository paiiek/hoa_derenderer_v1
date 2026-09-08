#!/usr/bin/env python
"""Is the level problem a robustness failure, or the metric tracking the input?

Every level number so far is an output SI-SDR. But a source sitting 19 dB below
its neighbour STARTS 19 dB down: the unprocessed mixture, scored as an estimate
of that source, already reads about -19 dB. If the system improves it by the same
amount it improves an equal-level source, the absolute output is lower and
nothing is broken -- the metric is reporting the input, not a weakness.

So this measures the INPUT SI-SDR of every mixture the evaluation built, and
turns the reported numbers into SI-SDRi. If SI-SDRi is flat across the spread
range, "level robustness" was a metric artefact and the fix is to report
improvement. If SI-SDRi still falls, the failure is real and the four training
attempts were aimed at a real target.

    python3 tools/b7_level_floor.py --eval runs/b4_test_ft_session.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from b4_real_eval import (calib_rows,   # noqa: E402
    CALIB, CTRL_FPS, DUR, SPLIT, draw_session, load_scene,
)


def si_sdr(est, ref, eps=1e-9):
    est = est - est.mean()
    ref = ref - ref.mean()
    a = float(np.dot(est, ref) / (np.dot(ref, ref) + eps))
    proj = a * ref
    noise = est - proj
    return float(10 * np.log10((np.dot(proj, proj) + eps) / (np.dot(noise, noise) + eps)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="runs/b4_test_ft_session.json",
                    help="an evaluation dump; its rows carry ids/offsets so the same "
                         "mixtures are rebuilt exactly")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ev = json.load(open(args.eval))
    rows = ev["rows"]
    kept = {r["id"]: r for r in json.load(open(SPLIT))["kept"] if r["group"] == "dialogue"}
    calib = {r["id"]: r for r in calib_rows()}
    session = json.load(open("data/splits/dml_session_index.json")) \
        if rows[0].get("mixing") == "session" else None

    out = []
    for r in rows:
        ids = r["ids"]
        if r.get("mixing") == "session":
            # rebuild this exact instant: the row stores the session time
            offs = []
            t = r["offset_s"]
            ok = True
            for sid in ids:
                segs = session["tracks"][str(sid)]["segs"]
                hit = next(((s, e, o) for s, e, o in segs if s <= t and t + DUR <= e), None)
                if hit is None:
                    ok = False
                    break
                offs.append(hit[2] + (t - hit[0]))
            if not ok:
                continue
        else:
            offs = [r["offset_s"]] * len(ids)
        parts = [load_scene(kept[int(i)], calib[int(i)]["g"], DUR, float(o))
                 for i, o in zip(ids, offs)]
        if any(p is None for p in parts):
            continue
        rms = [float(np.sqrt(np.mean(p["hoa"][:, 0] ** 2))) for p in parts]
        scale = [1.0] * len(ids) if r.get("levels") == "authored" \
            else [rms[0] / x for x in rms]
        mix_w = sum(p["hoa"][:, 0] * s for p, s in zip(parts, scale))
        dry = [p["dry"][:len(mix_w)] * s for p, s in zip(parts, scale)]
        # the unprocessed mixture, scored as an estimate of each source
        vals = [si_sdr(mix_w, d) for d in dry]
        out.append({"ids": ids, "sir_db": r.get("sir_db", 0.0),
                    "in_si_sdr_mean": float(np.mean(vals)),
                    "in_si_sdr_min": float(np.min(vals)),
                    "out_oracle": r["oracle_ref"]["si_sdr"],
                    "out_head": r["head_blind"]["si_sdr"]})

    a = np.array([x["in_si_sdr_mean"] for x in out])
    sp = np.array([x["sir_db"] for x in out])
    print(f"{len(out)} mixtures rebuilt from {args.eval}")
    print(f"input SI-SDR (unprocessed mixture): median {np.median(a):+.2f} dB")
    from scipy.stats import spearmanr
    for name in ("oracle", "head"):
        o = np.array([x[f"out_{name}"] for x in out])
        imp = o - a
        r1, p1 = spearmanr(sp, o) if sp.std() else (np.nan, np.nan)
        r2, p2 = spearmanr(sp, imp) if sp.std() else (np.nan, np.nan)
        print(f"  {name:6s}: out {np.median(o):+6.2f}  in {np.median(a):+6.2f}  "
              f"SI-SDRi {np.median(imp):+6.2f} dB")
        print(f"          spearman(spread, out) = {r1:+.3f} p={p1:.4f}   "
              f"spearman(spread, SI-SDRi) = {r2:+.3f} p={p2:.4f}")
        if sp.std():
            lo, hi = sp < np.median(sp), sp >= np.median(sp)
            print(f"          low-spread SI-SDRi {np.median(imp[lo]):+.2f}  "
                  f"high-spread SI-SDRi {np.median(imp[hi]):+.2f}")
    if args.out:
        json.dump(out, open(args.out, "w"), indent=1)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
