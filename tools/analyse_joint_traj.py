#!/usr/bin/env python
"""What did joint training teach the head to point at?

Joint training bought 3.08 dB of stem quality without improving angular error
(`docs/30_results/joint_training.md`). "It learned to point somewhere useful" is
a restatement, not an explanation, and the paper needs the explanation. So this
compares the joint head's trajectory against the baseline head's and against the
truth, on the same scenes, and tests three falsifiable accounts:

  SEPARATION  it pushes the sources' conditioning directions APART, so the two
              beams overlap less. Prediction: inter-track angular distance grows
              relative to the true inter-source distance, and grows MOST where the
              sources are closest.

  SMOOTHING   it steadies the trajectory, so the beam stops jittering frame to
              frame. Prediction: frame-to-frame angular step shrinks, without the
              track drifting away from the source.

  SILENCE     it does something different where a source is inactive -- the frames
              where a direction is undefined and the baseline head has nothing to
              go on. Prediction: the change concentrates in inactive frames.

They are not exclusive, and the point is to find which ones carry the effect
rather than to crown one.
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
from model.traj_head import TrajectoryHead  # noqa: E402
from model.train_traj import (  # noqa: E402
    angular_error, best_permutation, frame_activity, resample_ref,
)


def load_head(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    if "head" in ck:                                   # a joint checkpoint
        h = TrajectoryHead(order=ck["sep_args"]["order"],
                           hidden=ck["head_args"]["hidden"],
                           spec_kind=ck["head_args"].get("spec_kind", "bartlett"),
                           k_sub=ck["head_args"].get("k_sub", 3)).to(device)
        h.load_state_dict(ck["head"])
    else:
        # order comes from the checkpoint, not a constant: the order ablation
        # trains heads at 1/2/3 and a hardcoded 5 fails on spec.Y's shape.
        h = TrajectoryHead(order=ck["args"].get("order", 5),
                           hidden=ck["args"]["hidden"],
                           spec_kind=ck["args"].get("spec_kind", "bartlett"),
                           k_sub=ck["args"].get("k_sub", 3)).to(device)
        h.load_state_dict(ck["model"])
    h.eval()
    return h


def boot(d, n_boot=4000, seed=0):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if not d.size:
        return (np.nan,) * 3
    rng = np.random.default_rng(seed)
    b = np.array([np.median(rng.choice(d, size=len(d), replace=True))
                  for _ in range(n_boot)])
    return float(np.median(d)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint", default="runs/joint_both/last.pt")
    ap.add_argument("--baseline", default="runs/traj_head_v2_big/last.pt")
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--seed0", type=int, default=3 * 10 ** 7)
    ap.add_argument("--device", default="cuda:0")
    # The anechoic default is what the first pass measured. The reverberant joint
    # run was trained on the full condition sweep, so its decomposition has to be
    # read on the same sweep it was trained on, not on the easy corner of it.
    ap.add_argument("--allcond", action="store_true",
                    help="use the full rho/DRR sweep instead of anechoic-uncorrelated")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    hj, hb = load_head(args.joint, device), load_head(args.baseline, device)
    # The scene has to be rendered at the order the heads read. They must agree,
    # or the comparison is between two different worlds.
    order = hj.spec.order
    if hb.spec.order != order:
        raise SystemExit(f"order mismatch: joint {order} vs baseline {hb.spec.order}")
    if args.allcond:
        ds = SceneDataset(args.n, order=order, dur=4.0, seed0=args.seed0)
    else:
        ds = SceneDataset(args.n, order=order, dur=4.0, seed0=args.seed0,
                          rho=(0.0,), drr_db=(None,))

    acc = {k: [] for k in ("sep_true", "sep_j", "sep_b", "step_j", "step_b",
                           "err_j_act", "err_b_act", "err_j_sil", "err_b_sil",
                           "close_gain_j", "close_gain_b", "close_sep_true")}

    for i in range(args.n):
        b = ds[i]
        k = int(b["k"])
        if k < 2:
            continue
        mix = b["mixture"].unsqueeze(0).to(device)
        dry = b["dry"].unsqueeze(0).to(device)
        valid = b["valid"].unsqueeze(0).to(device)
        az_o, el_o = b["az"].unsqueeze(0).to(device), b["el"].unsqueeze(0).to(device)
        with torch.no_grad():
            aj, ej, _ = hj(mix)
            ab, eb, _ = hb(mix)
        n_fr = aj.shape[-1]
        az_r, el_r = resample_ref(az_o, el_o, n_fr)
        act = frame_activity(dry, valid, n_fr) & torch.isfinite(az_r) & torch.isfinite(el_r)
        az_r, el_r = torch.nan_to_num(az_r), torch.nan_to_num(el_r)
        pj = best_permutation(aj, ej, az_r, el_r, act)
        pb = best_permutation(ab, eb, az_r, el_r, act)
        aj, ej = aj[:, pj], ej[:, pj]
        ab, eb = ab[:, pb], eb[:, pb]

        # SEPARATION: distance between the two tracks, estimated vs true
        st = angular_error(az_r[:, 0], el_r[:, 0], az_r[:, 1], el_r[:, 1])[0]
        sj = angular_error(aj[:, 0], ej[:, 0], aj[:, 1], ej[:, 1])[0]
        sb = angular_error(ab[:, 0], eb[:, 0], ab[:, 1], eb[:, 1])[0]
        live = (act[0, 0] & act[0, 1])
        if live.any():
            acc["sep_true"] += st[live].cpu().tolist()
            acc["sep_j"] += sj[live].cpu().tolist()
            acc["sep_b"] += sb[live].cpu().tolist()
            # and specifically where the sources are close
            near = live & (st < 30.0)
            if near.any():
                acc["close_sep_true"] += st[near].cpu().tolist()
                acc["close_gain_j"] += (sj - st)[near].cpu().tolist()
                acc["close_gain_b"] += (sb - st)[near].cpu().tolist()

        for j in range(k):
            # SMOOTHING: frame-to-frame angular step of each track
            sj_step = angular_error(aj[0, j, 1:], ej[0, j, 1:],
                                    aj[0, j, :-1], ej[0, j, :-1])
            sb_step = angular_error(ab[0, j, 1:], eb[0, j, 1:],
                                    ab[0, j, :-1], eb[0, j, :-1])
            acc["step_j"] += sj_step.cpu().tolist()
            acc["step_b"] += sb_step.cpu().tolist()

            # SILENCE: error split by whether the source is sounding
            ej_ = angular_error(aj[:, j], ej[:, j], az_r[:, j], el_r[:, j])[0]
            eb_ = angular_error(ab[:, j], eb[:, j], az_r[:, j], el_r[:, j])[0]
            a_ = act[0, j]
            if a_.any():
                acc["err_j_act"] += ej_[a_].cpu().tolist()
                acc["err_b_act"] += eb_[a_].cpu().tolist()
            if (~a_).any():
                acc["err_j_sil"] += ej_[~a_].cpu().tolist()
                acc["err_b_sil"] += eb_[~a_].cpu().tolist()

    def line(label, j, b, unit="deg"):
        mj, lj, hj_ = boot(j)
        mb, lb, hb_ = boot(b)
        d, dl, dh = boot(np.asarray(j) - np.asarray(b)) if len(j) == len(b) else (np.nan,) * 3
        star = "**" if (np.isfinite(dl) and np.isfinite(dh) and dl * dh > 0) else ""
        print(f"| {label} | {mb:.2f} | {mj:.2f} | {star}{d:+.2f}{star} [{dl:+.2f}, {dh:+.2f}] |")

    print(f"# What joint training changed in the trajectory\n")
    cond = "full rho/DRR sweep" if args.allcond else "anechoic, uncorrelated"
    print(f"n={args.n} scenes, seed0={args.seed0}, {cond}. Baseline head "
          f"`{os.path.basename(os.path.dirname(args.baseline))}` vs joint "
          f"`{os.path.basename(os.path.dirname(args.joint))}`.\n")
    print("| quantity | baseline | joint | paired delta |")
    print("|---|---|---|---|")
    line("SEPARATION: inter-track distance minus true (deg)",
         list(np.asarray(acc["sep_j"]) - np.asarray(acc["sep_true"])),
         list(np.asarray(acc["sep_b"]) - np.asarray(acc["sep_true"])))
    line("  ... where true separation < 30 deg", acc["close_gain_j"], acc["close_gain_b"])
    line("SMOOTHING: frame-to-frame step (deg)", acc["step_j"], acc["step_b"])
    line("SILENCE: error in INACTIVE frames (deg)", acc["err_j_sil"], acc["err_b_sil"])
    line("  ... error in ACTIVE frames (deg)", acc["err_j_act"], acc["err_b_act"])
    # The obvious referee move: the gain hides in the frames our own activity gate
    # drops, so pool them back in and see whether a repaired yardstick sees it.
    line("REPAIRED YARDSTICK: error over ALL frames (deg)",
         acc["err_j_act"] + acc["err_j_sil"], acc["err_b_act"] + acc["err_b_sil"])
    # ... and the same thing under the MEAN, which the silent-frame tail dominates.
    # Everything else in this project is a median; a referee proposing a repaired
    # yardstick would most likely write a mean, so it has to be reported too.
    def mean_line(label, j, b):
        j, b = np.asarray(j, float), np.asarray(b, float)
        d = j - b
        rng = np.random.default_rng(0)
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        star = "**" if lo * hi > 0 else ""
        print(f"| {label} | {b.mean():.2f} | {j.mean():.2f} | "
              f"{star}{d.mean():+.2f}{star} [{lo:+.2f}, {hi:+.2f}] |")

    mean_line("  … same, MEAN not median (deg)",
              acc["err_j_act"] + acc["err_j_sil"], acc["err_b_act"] + acc["err_b_sil"])
    mean_line("  … MEAN over ACTIVE frames only (deg)", acc["err_j_act"], acc["err_b_act"])
    n_act, n_sil = len(acc["err_j_act"]), len(acc["err_j_sil"])
    print(f"\nFrames: active {n_act}, inactive {n_sil} "
          f"({100 * n_sil / max(n_act + n_sil, 1):.0f}% of all).")
    print("\nDelta is joint minus baseline, paired per frame. Bold = CI excludes zero.")
    print(f"\nTrue inter-source distance, median {np.median(acc['sep_true']):.1f} deg; "
          f"close pairs (<30 deg) are {100 * len(acc['close_gain_j']) / max(len(acc['sep_j']), 1):.0f}% "
          f"of active frame-pairs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
