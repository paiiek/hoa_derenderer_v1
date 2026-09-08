#!/usr/bin/env python
"""Can a SUBSPACE spectrum resolve what the beamformer cannot?

This is the first step of the method leg, and it is built to be REFUTED cheaply.

The established fact: two sources inside one SH main lobe merge into a single
lobe at every order 1/2/3/5 (98-99% of close frames), so the Bartlett steered
power the head reads simply does not contain the distinction. Three training-side
levers were tried against that wall and all three bought 0 dB
(`self_consistency.md`, `condition_match_and_angle.md`).

So the question here is about the EVIDENCE, not the estimator:

    on the SAME frames, does a MUSIC pseudo-spectrum built from the SAME
    per-band covariance put a DIP between the two true directions where the
    Bartlett spectrum has none?

The test is `probe_contraction.resolvable` unchanged -- read the power at each
true direction and at their midpoint; no dip = one lobe = no estimator reading
this evidence can separate them. Reusing it verbatim is the point: the two
spectra are judged by the identical criterion on the identical frames.

If MUSIC merges just as often, the lever is dead for the cost of one probe and
the method leg has to look elsewhere (and this file records that honestly).

    python3 tools/probe_subspace.py --n 96 --allcond
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.dataset import SceneDataset                                  # noqa: E402
from model.traj_head import (SpatialSpectrum, SubspaceSpectrum,          # noqa: E402
                             grid_unit_vectors)
from model.train_traj import frame_activity, resample_ref               # noqa: E402
from model.train_traj import angular_error                              # noqa: E402
from probe_contraction import read_evidence, resolvable                 # noqa: E402
from analyse_joint_traj import boot                                     # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", type=int, default=5)
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--seed0", type=int, default=3 * 10 ** 7)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--allcond", action="store_true")
    ap.add_argument("--ksub", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--excl", type=float, default=5.0)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dirs = torch.from_numpy(grid_unit_vectors()).float().to(device)

    specs = {"BARTLETT": SpatialSpectrum(args.order).to(device)}
    for k in args.ksub:
        specs[f"MUSIC k={k}"] = SubspaceSpectrum(args.order, k_sub=k).to(device)

    kw = {} if args.allcond else dict(rho=(0.0,), drr_db=(None,))
    ds = SceneDataset(args.n, order=args.order, dur=4.0, seed0=args.seed0, **kw)

    merged = {nm: {"close": [], "far": []} for nm in specs}
    vac = {"close": [], "far": []}
    ev_err = {nm: {"close": [], "far": []} for nm in specs}
    n_used = 0

    for i in range(args.n):
        b = ds[i]
        if int(b["k"]) < 2:
            continue
        n_used += 1
        mix = b["mixture"].unsqueeze(0).to(device)
        dry = b["dry"].unsqueeze(0).to(device)
        valid = b["valid"].unsqueeze(0).to(device)
        az_o, el_o = b["az"].unsqueeze(0).to(device), b["el"].unsqueeze(0).to(device)

        with torch.no_grad():
            sp0 = specs["BARTLETT"](mix)
        n_fr = sp0.shape[-1]
        az_r, el_r = resample_ref(az_o, el_o, n_fr)
        act = frame_activity(dry, valid, n_fr) & torch.isfinite(az_r) & torch.isfinite(el_r)
        az_r, el_r = torch.nan_to_num(az_r), torch.nan_to_num(el_r)
        st = angular_error(az_r[:, 0], el_r[:, 0], az_r[:, 1], el_r[:, 1])[0]
        live = act[0, 0] & act[0, 1]
        sel = {"close": live & (st < 30.0), "far": live & (st >= 30.0)}

        for nm, mod in specs.items():
            with torch.no_grad():
                sp = sp0 if nm == "BARTLETT" else mod(mix)
                mg, dist = resolvable(sp, dirs, az_r, el_r)
                ea, ee = read_evidence(sp, dirs, args.excl)
            mg, dist = mg[0], dist[0]
            for key, s in sel.items():
                s_ = s & dist
                if s_.any():
                    merged[nm][key] += mg[s_].float().cpu().tolist()
                if nm == "BARTLETT" and s.any():
                    vac[key] += (s & ~dist).float()[s].cpu().tolist()
                # how far off the two picked peaks are, best of the two labellings
                if s.any():
                    e_a = 0.5 * (angular_error(ea[0, 0], ee[0, 0], az_r[0, 0], el_r[0, 0])
                                 + angular_error(ea[0, 1], ee[0, 1], az_r[0, 1], el_r[0, 1]))
                    e_b = 0.5 * (angular_error(ea[0, 0], ee[0, 0], az_r[0, 1], el_r[0, 1])
                                 + angular_error(ea[0, 1], ee[0, 1], az_r[0, 0], el_r[0, 0]))
                    ev_err[nm][key] += torch.minimum(e_a, e_b)[s].cpu().tolist()

    cond = "full rho/DRR sweep" if args.allcond else "anechoic, uncorrelated"
    print("# Is the close-source wall in the evidence, or only in the beamformer?\n")
    print(f"order {args.order}, n={n_used} scenes with k>=2, seed0={args.seed0}, {cond}.\n")
    print("## Merged into one lobe (no dip between the two true directions)\n")
    print("Lower is better. This is the wall: at 98-99% no estimator can separate them.\n")
    print("| spectrum | close (<30 deg) | far (>=30 deg) |")
    print("|---|---|---|")
    for nm in specs:
        row = []
        for key in ("close", "far"):
            v = np.asarray(merged[nm][key], float)
            row.append(f"{100 * v.mean():.0f}% of {len(v)}" if len(v) else "n/a")
        print(f"| {nm} | {row[0]} | {row[1]} |")
    for key in ("close", "far"):
        v = np.asarray(vac[key], float)
        if len(v):
            print(f"\n({key}: {100 * v.mean():.0f}% of frames vacuous -- midpoint "
                  f"quantises onto a source cell; excluded above)")

    print("\n## Two-peak readout error off the raw spectrum (deg, median [95% CI])\n")
    print("The wall's practical consequence: picking two peaks off a merged lobe.\n")
    print("| spectrum | close | far |")
    print("|---|---|---|")
    for nm in specs:
        cells = []
        for key in ("close", "far"):
            v = ev_err[nm][key]
            m, lo, hi = boot(v)[:3]
            cells.append(f"{m:.1f} [{lo:.1f}, {hi:.1f}] (n={len(v)})")
        print(f"| {nm} | {cells[0]} | {cells[1]} |")
    print("\nGO if MUSIC's close-pair merge rate drops well below Bartlett's AND the")
    print("far column does not get worse. NO-GO if it merges just as often --")
    print("then the wall is the array, not the beamformer, and the method leg moves on.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
