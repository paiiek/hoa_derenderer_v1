#!/usr/bin/env python
"""A5 -- re-spatialisation: the contribution that has never been shown.

Contribution 3 of the paper is 'the dry stem comes back, so the scene can be
re-rendered and edited'. Every number so far scores the stems in isolation; a
re-render has never been produced, let alone measured.

This takes a test scene, estimates stems + trajectories with a joint checkpoint,
and then RE-ENCODES them -- once as they were, and once with an edit applied.
The edit is scored the honest way: against the same edit applied to the TRUE
stems. That is what the user would have got with a perfect de-renderer, so the
gap is exactly what our errors cost the product.

Three edits:
  identity  same trajectories        -> self-consistency, upper bound of the rest
  swap      sources trade paths      -> stresses cross-source leakage: leaked
                                        energy lands in the wrong place and the
                                        metric sees it, unlike SI-SDR on stems
  orbit     source 0 circles the head-> stresses moving-source encoding

Outputs 36-channel wavs (and their W channel as a listenable mono) plus a table.

    python3 tools/demo_respat.py --joint runs/joint_both/last.pt --n 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.dataset import SceneDataset  # noqa: E402
from model.separator import TrajectorySeparator, si_metrics  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from spatial.render import render_moving  # noqa: E402
from analyse_joint_traj import load_head  # noqa: E402


def stem_si_sdr(est, ref, eps=1e-8):
    est = np.asarray(est, float); ref = np.asarray(ref, float)
    n = min(len(est), len(ref))
    est, ref = est[:n], ref[:n]
    a = float(est @ ref) / (float(ref @ ref) + eps)
    t = a * ref
    e = est - t
    return 10.0 * np.log10((float(t @ t) + eps) / (float(e @ e) + eps))


def edit_traj(az, el, kind, t_ctrl):
    """az, el: (K, C) in degrees. Returns the edited copy."""
    az, el = np.array(az, float), np.array(el, float)
    if kind == "identity":
        return az, el
    if kind == "swap":
        if len(az) < 2:
            return az, el
        az[[0, 1]] = az[[1, 0]]
        el[[0, 1]] = el[[1, 0]]
        return az, el
    if kind == "orbit":
        turns = 1.0
        az[0] = (np.linspace(0, 360 * turns, az.shape[1]) + 180) % 360 - 180
        el[0] = 0.0
        return az, el
    raise ValueError(kind)


def encode_scene(stems, az, el, t_ctrl, sr, order):
    """Sum of each stem encoded along its own path. (T, n_ch)."""
    out = None
    for i in range(len(stems)):
        y = render_moving(stems[i], az[i], el[i], t_ctrl, sr, order)
        out = y if out is None else out + y
    return out


def snr_db(ref, est):
    """Plain SNR between two renders, per channel then energy-weighted."""
    ref = np.asarray(ref, float); est = np.asarray(est, float)
    n = min(len(ref), len(est))
    ref, est = ref[:n], est[:n]
    num = float((ref ** 2).sum())
    den = float(((ref - est) ** 2).sum())
    return 10.0 * np.log10(num / den) if den > 0 else float("inf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint", default="runs/joint_both/last.pt")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=3 * 10 ** 7)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--outdir", default="runs/demo_respat")
    ap.add_argument("--write-scenes", type=int, default=2, help="how many scenes to write as wav")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.joint, map_location=device, weights_only=False)
    order = ck["sep_args"]["order"]
    sep = TrajectorySeparator(order=order, hidden=ck["sep_args"]["hidden"]).to(device)
    sep.load_state_dict(ck["sep"])
    sep.eval()
    head = load_head(args.joint, device)

    ds = SceneDataset(args.n, order=order, dur=4.0, seed0=args.seed0,
                      rho=(0.0,), drr_db=(None,))
    os.makedirs(args.outdir, exist_ok=True)
    rows = []

    for i in range(args.n):
        b = ds[i]
        mix = b["mixture"].to(device).unsqueeze(0)                # (1, C, T)
        dry = b["dry"].numpy()                                    # (K, T)
        k = int(b["k"])
        length = mix.shape[-1]
        with torch.no_grad():
            az_h, el_h, _ = head(mix)                             # (1, K, N) at frame rate
            est = sep.separate(mix, az_h, el_h, length)           # (1, K, T)
        est = est[0].cpu().numpy()
        az_h = az_h[0].cpu().numpy()
        el_h = el_h[0].cpu().numpy()

        # slot -> source assignment, ONCE per scene (slots carry identity across
        # time, so a per-frame re-assignment would score a tracker that does not
        # track). Hungarian on stem SI-SDR, which is what a re-render needs --
        # the head-side permutation helper answers a different question.
        cost = np.zeros((k, k))
        for a in range(k):
            for c in range(k):
                cost[a, c] = -stem_si_sdr(est[a], dry[c])
        rr, cc = linear_sum_assignment(cost)
        order_idx = np.zeros(k, dtype=int)
        order_idx[cc] = rr                       # est[order_idx[j]] pairs with dry[j]
        est = est[order_idx]
        az_h, el_h = az_h[order_idx], el_h[order_idx]

        # true trajectories on the control grid the renderer wants
        az_t = b["az"].numpy()[:k]
        el_t = b["el"].numpy()[:k]
        t_ctrl = np.linspace(0, length / ds.sr, az_t.shape[1])
        # the head runs at its own frame rate; nearest-resample onto the control
        # grid, the same way eval_joint.py does it
        n_fr = az_h.shape[-1]
        idx = np.round(np.linspace(0, n_fr - 1, az_t.shape[1])).astype(int)
        az_e, el_e = az_h[:k][:, idx], el_h[:k][:, idx]

        row = {"scene": i, "k": k}
        for kind in ("identity", "swap", "orbit"):
            a_t, e_t = edit_traj(az_t, el_t, kind, t_ctrl)
            a_e, e_e = edit_traj(az_e, el_e, kind, t_ctrl)
            ref = encode_scene(dry[:k], a_t, e_t, t_ctrl, ds.sr, order)   # what it should be
            ours = encode_scene(est[:k], a_e, e_e, t_ctrl, ds.sr, order)  # what we deliver
            # control: true stems on OUR trajectories -- isolates trajectory error
            traj_only = encode_scene(dry[:k], a_e, e_e, t_ctrl, ds.sr, order)
            # control: our stems on TRUE trajectories -- isolates stem error
            stem_only = encode_scene(est[:k], a_t, e_t, t_ctrl, ds.sr, order)
            row[kind] = {"ours": snr_db(ref, ours),
                         "traj_error_only": snr_db(ref, traj_only),
                         "stem_error_only": snr_db(ref, stem_only)}
            if i < args.write_scenes:
                for tag, sig in (("ref", ref), ("ours", ours)):
                    p = os.path.join(args.outdir, f"scene{i}_{kind}_{tag}")
                    sf.write(p + "_hoa.wav", sig, ds.sr)
                    sf.write(p + "_W.wav", sig[:, 0], ds.sr)   # listenable mono
        rows.append(row)
        print(f"  scene {i} (k={k}): " + "  ".join(
            f"{kd} {row[kd]['ours']:+.1f} dB" for kd in ("identity", "swap", "orbit")))

    print("\n| edit | ours vs true-stem render | traj error only | stem error only |")
    print("|---|---|---|---|")
    for kind in ("identity", "swap", "orbit"):
        med = lambda key: float(np.median([r[kind][key] for r in rows]))  # noqa: E731
        print(f"| {kind} | **{med('ours'):+.2f} dB** | {med('traj_error_only'):+.2f} | "
              f"{med('stem_error_only'):+.2f} |")

    with open(os.path.join(args.outdir, "respat.json"), "w") as fh:
        json.dump({"n": args.n, "joint": args.joint, "rows": rows}, fh, indent=1)
    print(f"\nwrote {args.outdir}/  (n={args.n}; medians above, per-scene in respat.json)")
    print("Read as SNR of the re-rendered scene against the same edit on true stems. "
          "The two control columns say which half of the system costs what.")


if __name__ == "__main__":
    sys.exit(main())
