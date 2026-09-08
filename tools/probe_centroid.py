#!/usr/bin/env python
"""Does the head's error come from soft-argmax pulling toward the CENTROID?

The literature's stock diagnosis for a PIT-trained slot head is the "block
permutation problem": nothing forces slot k to be the same source across time.
That one does not apply to us as written -- `pit_direction_loss` resolves ONE
permutation per scene, so a mid-scene swap is already charged for the half of the
scene it gets wrong. Before adopting a fix for a defect we may not have, measure
the defect we plausibly do have.

Soft-argmax reads a direction as the expectation of unit vectors under a softmax
over the grid. If slot k's heatmap keeps any mass on ANOTHER source's peak, the
expectation lands between the two. The prediction is sharp and falsifiable:

    error should rise as the sources get CLOSER together, and the readout should
    land BETWEEN them -- i.e. biased toward the other source, not scattered.

The bias test is what separates this from "close sources are simply harder",
which would raise the error without pointing it anywhere in particular.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.dataset import SceneDataset  # noqa: E402
from model.traj_head import TrajectoryHead, unit_from_angles  # noqa: E402
from model.train_traj import (  # noqa: E402
    angular_error, best_permutation, frame_activity, resample_ref,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default="runs/traj_head_v2_big/last.pt")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed0", type=int, default=4 * 10 ** 7)
    ap.add_argument("--anechoic-only", action="store_true", default=True)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.head, map_location=device, weights_only=False)
    head = TrajectoryHead(order=5, hidden=ck["args"]["hidden"]).to(device)
    head.load_state_dict(ck["model"]); head.eval()

    ds = SceneDataset(args.n, order=5, dur=4.0, seed0=args.seed0,
                      rho=(0.0,), drr_db=(None,))
    sep_deg, err_deg, bias = [], [], []

    for i in range(args.n):
        b = ds[i]
        k = int(b["k"])
        if k < 2:
            continue
        mix = b["mixture"].unsqueeze(0).to(device)
        dry = b["dry"].unsqueeze(0).to(device)
        valid = b["valid"].unsqueeze(0).to(device)
        az_o = b["az"].unsqueeze(0).to(device)
        el_o = b["el"].unsqueeze(0).to(device)
        with torch.no_grad():
            az_h, el_h, _ = head(mix)
        n_fr = az_h.shape[-1]
        az_r, el_r = resample_ref(az_o, el_o, n_fr)
        act = frame_activity(dry, valid, n_fr) & torch.isfinite(az_r) & torch.isfinite(el_r)
        if not act.any():
            continue
        az_r, el_r = torch.nan_to_num(az_r), torch.nan_to_num(el_r)
        perm = best_permutation(az_h, el_h, az_r, el_r, act)
        az_h, el_h = az_h[:, perm], el_h[:, perm]

        for j in range(k):
            others = [m for m in range(k) if m != j]
            live = act[0, j]
            if not live.any():
                continue
            # angular separation to the NEAREST other source, per frame
            sep = torch.stack([angular_error(az_r[:, j], el_r[:, j],
                                             az_r[:, m], el_r[:, m])[0]
                               for m in others], 0).min(0).values
            e = angular_error(az_h[:, j], el_h[:, j], az_r[:, j], el_r[:, j])[0]

            # does the estimate sit BETWEEN the two sources? Project the error
            # onto the direction of the nearest other source: positive means the
            # readout moved toward it, which is what a centroid pull looks like.
            near = torch.stack([angular_error(az_r[:, j], el_r[:, j],
                                              az_r[:, m], el_r[:, m])[0]
                                for m in others], 0).argmin(0)
            m_idx = torch.tensor(others, device=device)[near]
            v_t = unit_from_angles(az_r[:, j], el_r[:, j])[0]
            v_h = unit_from_angles(az_h[:, j], el_h[:, j])[0]
            v_o = torch.stack([unit_from_angles(az_r[:, m], el_r[:, m])[0][f]
                               for f, m in enumerate(m_idx)], 0)
            d = v_h - v_t
            towards = torch.nn.functional.normalize(v_o - v_t, dim=-1)
            proj = (d * towards).sum(-1)

            sep_deg.append(sep[live].cpu().numpy())
            err_deg.append(e[live].cpu().numpy())
            bias.append(proj[live].cpu().numpy())

    sep = np.concatenate(sep_deg); err = np.concatenate(err_deg)
    bia = np.concatenate(bias)
    print(f"# Centroid-pull probe: {os.path.basename(os.path.dirname(args.head))}\n")
    print(f"{len(sep)} active frames from {args.n} scenes, seed0={args.seed0} "
          f"(disjoint from train/val/test).\n")
    print("| separation to nearest other source | median error | median bias toward it |")
    print("|---|---|---|")
    edges = [0, 15, 30, 45, 60, 90, 180]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (sep >= lo) & (sep < hi)
        if m.sum() < 20:
            continue
        print(f"| {lo}-{hi} deg (n={int(m.sum())}) | {np.median(err[m]):.1f} deg "
              f"| {np.median(bia[m]):+.3f} |")
    print("\nBias is the error projected onto the unit-sphere direction of the "
          "nearest other source: **positive means the readout moved toward it**, "
          "which is the centroid-pull signature. Error rising with no positive "
          "bias would mean close sources are merely harder.")


if __name__ == "__main__":
    raise SystemExit(main())
