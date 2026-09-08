#!/usr/bin/env python
"""B4'-control -- does the head find the direction of ONE real source?

The mixture result (`docs/30_results/real_data_eval.md`) is only interpretable
next to this. If the SN3D restoration or the resample path were wrong, the beams
would point somewhere else and the head would fail HERE too. It does not -- but
the first pass had n=4, which is too small to carry the sentence. This scales it
by sweeping windows, not scenes: the same alignment/activity gates as the
evaluation, applied to many offsets per scene.

    python3 tools/b4_single_control.py --per-scene 4 --out runs/b4_single_control.json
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
from spatial.conventions import angular_error_deg  # noqa: E402
from analyse_joint_traj import boot, load_head  # noqa: E402
from b4_real_eval import (calib_rows,   # noqa: E402
    CTRL_FPS, DUR, SPLIT, CALIB, load_scene, select_slots, to_ctrl,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint", default="runs/joint_both/last.pt")
    ap.add_argument("--per-scene", type=int, default=4, help="windows tried per scene")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="runs/b4_single_control.json")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    head = load_head(args.joint, device)

    kept = {r["id"]: r for r in json.load(open(SPLIT))["kept"] if r["group"] == "dialogue"}
    calib = {r["id"]: r for r in calib_rows()
             if float(np.nanmedian(r["r2"])) >= 0.95}
    usable = sorted(set(kept) & set(calib))
    print(f"{len(usable)} scenes usable; up to {args.per_scene} windows each")

    rng = np.random.default_rng(args.seed)
    n_ctrl = int(DUR * CTRL_FPS) + 1
    rows, dropped = [], 0
    for sid in usable:
        for off in rng.uniform(5.0, 25.0, size=args.per_scene):
            p = load_scene(kept[sid], calib[sid]["g"], DUR, float(off))
            if p is None:
                dropped += 1
                continue
            az_ref = to_ctrl(p["az"], n_ctrl)[None, :]
            el_ref = to_ctrl(p["el"], n_ctrl)[None, :]
            m = torch.from_numpy(p["hoa"].T).float().unsqueeze(0).to(device)
            with torch.no_grad():
                az_hf, el_hf, _ = head(m)
                idx = torch.linspace(0, az_hf.shape[-1] - 1, n_ctrl,
                                     device=device).round().long()
                # slot 0 is not "the" slot in a PIT-trained head; take the
                # representative its own clustering picks (blind, as in the eval)
                sel = select_slots(az_hf[0].cpu().numpy(), el_hf[0].cpu().numpy(), 1)
                az_h = az_hf[..., idx][:, sel]
                el_h = el_hf[..., idx][:, sel]
            err = angular_error_deg(az_h[0].cpu().numpy(), el_h[0].cpu().numpy(),
                                    az_ref, el_ref)
            rows.append({"id": int(sid), "offset_s": float(off),
                         "align": p["align"], "deg": float(np.nanmedian(err))})
            print(f"  scene {sid:3d} @{off:5.1f}s  align {p['align']:.3f}  "
                  f"{rows[-1]['deg']:6.1f} deg")

    if not rows:
        raise SystemExit("no usable single-source windows")
    d = boot([r["deg"] for r in rows])
    per_scene = {}
    for r in rows:
        per_scene.setdefault(r["id"], []).append(r["deg"])
    sc = boot([float(np.median(v)) for v in per_scene.values()])
    print(f"\nn={len(rows)} windows over {len(per_scene)} scenes "
          f"({dropped} windows dropped by the alignment/activity gates)")
    print(f"head angular error, per window : {d[0]:.1f} deg [{d[1]:.1f}, {d[2]:.1f}]")
    print(f"head angular error, per scene  : {sc[0]:.1f} deg [{sc[1]:.1f}, {sc[2]:.1f}]")
    with open(args.out, "w") as fh:
        json.dump({"n": len(rows), "dropped": dropped,
                   "median_window_deg": d, "median_scene_deg": sc, "rows": rows}, fh, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
