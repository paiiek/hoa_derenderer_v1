#!/usr/bin/env python
"""Is the angular ground truth trustworthy where we blame the head?

The diagnosis says the head loses quiet sources (46 deg median below -25 dB).
But `az_ref` is not a label: it is `frame_directions` -- an ungated FOA intensity
vector -- run on the ISOLATED render, 20 ms per frame. In a frame where that
source is not producing sound, the intensity vector is decided by room noise, so
the reference points somewhere arbitrary, and the head is scored against it.

Quiet-in-the-mixture and silent-at-this-instant are the same frames in dialogue.
So the level trend could be a property of the yardstick rather than the model.

This measures, per source, with the SAME draws the evaluation uses:

  * activity from the DRY stem (which owes nothing to the room): a frame is
    active if its dry RMS is within `--active-db` of that source's own 90th
    percentile frame.
  * reference jitter -- median frame-to-frame movement of az_ref/el_ref -- split
    by active/inactive. A trustworthy reference is smooth on a real trajectory;
    noise-driven frames jump.
  * what fraction of frames a quiet source is even active for.

No model is loaded. This asks only whether the target is real.

    python3 tools/b8_ref_integrity.py --n 60 --side test
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from b4_real_eval import (calib_rows,   # noqa: E402
    CALIB, CTRL_FPS, DUR, SPLIT, draw_session, load_scene, to_ctrl,
)
from model.separator import ci_sdr_loss, si_metrics  # noqa: E402
from spatial.conventions import angular_error_deg  # noqa: E402


def frame_rms(x, n_ctrl):
    """Dry stem RMS on the control-rate grid."""
    hop = max(1, len(x) // n_ctrl)
    v = np.array([np.sqrt(np.mean(x[i * hop:(i + 1) * hop] ** 2) + 1e-30)
                  for i in range(n_ctrl)])
    return v


def jitter(az, el):
    """Median frame-to-frame angular movement, degrees."""
    d = angular_error_deg(az[:-1], el[:-1], az[1:], el[1:])
    d = d[np.isfinite(d)]
    return float(np.median(d)) if len(d) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--k", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--side", default="test")
    ap.add_argument("--mixing", default="session")
    ap.add_argument("--levels", default="authored")
    ap.add_argument("--active-db", type=float, default=25.0,
                    help="a frame is active if dry RMS is within this many dB of "
                         "that source's own 90th-percentile frame")
    ap.add_argument("--out", default="runs/b8_ref_integrity.json")
    args = ap.parse_args()

    kept = {r["id"]: r for r in json.load(open(SPLIT))["kept"] if r["group"] == "dialogue"}
    calib = {r["id"]: r for r in calib_rows()
             if float(np.nanmedian(r["r2"])) >= 0.95}
    usable = sorted(set(kept) & set(calib))
    if args.side != "all":
        side = set(json.load(open("data/splits/dml_scene_split.json"))[args.side])
        usable = [i for i in usable if i in side]
    session = json.load(open("data/splits/dml_session_index.json")) \
        if args.mixing == "session" else None
    print(f"{len(usable)} scenes usable, side={args.side}")

    rng = np.random.default_rng(args.seed)
    n_ctrl = int(DUR * CTRL_FPS) + 1
    src, tries = [], 0
    while len({tuple(s['mix']) for s in src}) < args.n and tries < args.n * 12:
        tries += 1
        k = int(rng.choice(args.k))
        if session is not None:
            got = draw_session(session, usable, k, DUR, rng)
            if got is None:
                continue
            ids, offs_list = got[0], got[1]
        else:
            ids = [int(i) for i in rng.choice(usable, size=k, replace=False)]
            offs_list = [float(rng.uniform(5.0, 25.0))] * k
        parts = [load_scene(kept[int(i)], calib[int(i)]["g"], DUR, float(o))
                 for i, o in zip(ids, offs_list)]
        if any(p is None for p in parts):
            continue
        rms = [float(np.sqrt(np.mean(p["hoa"][:, 0] ** 2))) for p in parts]
        if min(rms) < 1e-6:
            continue
        scale = [1.0] * k if args.levels == "authored" else [rms[0] / r for r in rms]
        lev = 20 * np.log10(np.array(rms) * np.array(scale) + 1e-20)
        lev = lev - lev.max()
        mixkey = [int(i) for i in ids]
        for i, p in enumerate(parts):
            az = to_ctrl(p["az"], n_ctrl)
            el = to_ctrl(p["el"], n_ctrl)
            dr = frame_rms(p["dry"] * scale[i], n_ctrl)
            # The metric's CEILING on this data. The estimate a perfect
            # de-renderer would produce for this source is its own isolated W
            # channel -- no other source in it at all -- and it is still scored
            # against the DRY stem, which owes nothing to the room. Whatever
            # this loses is lost to reverberation and to the dry-HOA alignment,
            # not to separation. si_sdr because that is the reported metric;
            # ci_sdr for how much of the loss is a filter the metric refuses to
            # forgive.
            n_t = min(len(p["hoa"]), len(p["dry"]))
            w_iso = torch.from_numpy((p["hoa"][:n_t, 0] * scale[i]).copy()).float()
            d_ref = torch.from_numpy((p["dry"][:n_t] * scale[i]).copy()).float()
            ceil_si = float(si_metrics(w_iso, d_ref[None])[0].item())
            ceil_ci = float(ci_sdr_loss(w_iso[None, None], d_ref[None, None],
                                        torch.ones(1, 1))[1].item())
            ref_db = 20 * np.log10(np.percentile(dr, 90) + 1e-30)
            act = 20 * np.log10(dr + 1e-30) > ref_db - args.active_db
            src.append({
                "mix": mixkey, "id": int(p["id"]), "rel_db": float(lev[i]),
                "active_frac": float(act.mean()),
                "jit_all": jitter(az, el),
                "jit_act": jitter(az[act], el[act]) if act.sum() > 2 else float("nan"),
                "jit_ina": jitter(az[~act], el[~act]) if (~act).sum() > 2 else float("nan"),
                "align": float(p["align"]),
                "ceil_si": ceil_si, "ceil_ci": ceil_ci,
                "span_deg": float(np.nanmax(angular_error_deg(
                    az[0] * np.ones_like(az), el[0] * np.ones_like(el), az, el))),
            })

    json.dump({"args": vars(args), "sources": src}, open(args.out, "w"))
    rel = np.array([s["rel_db"] for s in src])
    print(f"\n{len(src)} sources from {len({tuple(s['mix']) for s in src})} mixtures\n")
    print("  rel_db band      n   active%   jitter all/act/inact   CEILING si/ci dB   span deg")
    for lo, hi in [(-3, 1), (-12, -3), (-25, -12), (-999, -25)]:
        m = (rel > lo) & (rel <= hi)
        if not m.sum():
            continue
        g = [s for s, t in zip(src, m) if t]
        f = lambda key: np.nanmedian([s[key] for s in g])  # noqa: E731
        print(f"  {lo:5.0f}..{hi:4.0f}  {m.sum():5d}    {100 * f('active_frac'):5.1f}"
              f"    {f('jit_all'):4.1f}/{f('jit_act'):4.1f}/{f('jit_ina'):4.1f}"
              f"      {f('ceil_si'):+6.2f} / {f('ceil_ci'):+6.2f}     {f('span_deg'):5.1f}")
    print(f"\n  dry-HOA alignment peak: median {np.median([s['align'] for s in src]):.3f}, "
          f"min {min(s['align'] for s in src):.3f}")
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
