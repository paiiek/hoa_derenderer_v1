#!/usr/bin/env python
"""Is the close-source collapse in the READOUT or in the HEATMAP?

`joint_training.md` §3b measured that the baseline head pulls two tracks 8.29 deg
toward each other when the sources are within 30 deg, and that joint training
straightens it. Two explanations were killed there (soft-argmax centre pull --
refuted by a temperature sweep that made the collapse WORSE; slot duplication --
refuted, the two slots' argmaxes coincide in 14% of close frames either way).
The surviving candidate was CONTRACTION BIAS: the readout is a mass-weighted mean
of unit vectors over the WHOLE grid, so tail mass anywhere drags the direction,
and when two sources are close their tails overlap and drag both toward a shared
centroid.

That hypothesis is about the readout, not the weights, so it can be tested on the
trained checkpoints without retraining -- by reading the SAME logits three ways:

  GLOBAL  softmax over the full grid, mass-weighted mean.  What the model does.
  LOCAL   the same, but with the mass restricted to a geodesic window around the
          heatmap's own peak.  Removes far-tail leverage; keeps sub-grid
          interpolation, so it is not noisier than GLOBAL in any obvious way.
  ARGMAX  the peak itself.  No contraction at all, quantisation-limited.

CONTRACTION predicts the collapse is a property of GLOBAL only: it should shrink
substantially under LOCAL and ARGMAX. If the collapse survives all three readouts,
it is in the heatmap the network produced, and the readout is exonerated.

The sharpest form of the same test needs no reference at all: the change in
inter-track separation from LOCAL to GLOBAL, as a function of how far apart the
sources truly are. Contraction predicts that quantity is strongly negative for
close pairs and ~0 for far pairs. A flat curve refutes it.

The temperature sweep is not a substitute for this: raising sharpness removes
tail mass AND concentrates on a possibly-wrong peak, and §3b explicitly recorded
that it never decomposed those two. Windowing removes the tail while leaving the
peak's neighbourhood intact, which is what separates them.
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
from model.train_traj import (  # noqa: E402
    angular_error, best_permutation, frame_activity, resample_ref,
)
from model.traj_head import angles_from_unit, unit_from_angles  # noqa: E402

from analyse_joint_traj import boot, load_head  # noqa: E402


def read_global(logits, dirs):
    w = torch.softmax(logits, dim=-1)
    v = torch.einsum("bknd,dc->bknc", w, dirs)
    return angles_from_unit(v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8))


def read_argmax(logits, dirs):
    return angles_from_unit(dirs[logits.argmax(dim=-1)])


def read_local(logits, dirs, win_deg):
    """Soft expectation with the mass restricted to `win_deg` around the peak."""
    peak = dirs[logits.argmax(dim=-1)]                       # (B, K, N, 3)
    cos = torch.einsum("bknc,dc->bknd", peak, dirs)
    keep = cos >= np.cos(np.radians(win_deg))
    w = torch.softmax(logits.masked_fill(~keep, -float("inf")), dim=-1)
    v = torch.einsum("bknd,dc->bknc", w, dirs)
    return angles_from_unit(v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8))


def read_evidence(spec, dirs, excl_deg=5.0):
    """Two peaks picked off the RAW steered power, before the network sees it.

    If the collapse is already here it is inherited from the beamformer's main
    lobe -- two sources inside one lobe are one peak, and picking two peaks off a
    merged lobe necessarily reads them closer together than they are. That would
    make the collapse a property of the evidence at this SH order, not something
    the head learned and not something a different readout or loss can undo.
    """
    p = spec.sum(dim=1).flatten(1, 2)                        # (B, D, N) band-summed
    p = p.permute(0, 2, 1)                                   # (B, N, D)
    i1 = p.argmax(dim=-1)                                    # (B, N)
    d1 = dirs[i1]                                            # (B, N, 3)
    cos = torch.einsum("bnc,dc->bnd", d1, dirs)
    i2 = p.masked_fill(cos >= np.cos(np.radians(excl_deg)), -float("inf")).argmax(dim=-1)
    v = torch.stack([d1, dirs[i2]], dim=1)                   # (B, 2, N, 3)
    return angles_from_unit(v)


def resolvable(spec, dirs, az_r, el_r, band=None):
    """Does the raw steered power still have a DIP between the two true sources?

    The two-peak EVIDENCE row cannot answer this: with a one-cell exclusion both
    of its peaks land on the louder source, so it measures peak-picking failure
    rather than lobe width. The Rayleigh-style question is local and needs no
    picking -- read the power at each true direction and at the midpoint between
    them. If the midpoint is not lower than both, the two sources sit inside one
    lobe and NO estimator reading this evidence can separate them.

    Returns a bool per (B, N): True = merged into a single lobe.
    """
    p = spec.flatten(2, 3).permute(0, 1, 3, 2)                # (B, nb, N, D)
    p = p.sum(dim=1) if band is None else p[:, band]          # (B, N, D)
    v1 = unit_from_angles(az_r[:, 0], el_r[:, 0])             # (B, N, 3)
    v2 = unit_from_angles(az_r[:, 1], el_r[:, 1])
    vm = v1 + v2
    vm = vm / vm.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    out, idxs = [], []
    for v in (v1, v2, vm):
        idx = torch.einsum("bnc,dc->bnd", v, dirs).argmax(dim=-1)   # nearest grid point
        idxs.append(idx)
        out.append(torch.gather(p, 2, idx.unsqueeze(-1)).squeeze(-1))
    p1, p2, pm = out
    # If the midpoint quantises onto one of the source cells the test is vacuous
    # (pm IS p1), so those frames are reported separately rather than counted as
    # merged. `distinct` marks the frames where the question is well posed.
    i1, i2, im = idxs
    distinct = (im != i1) & (im != i2) & (i1 != i2)
    return pm >= torch.minimum(p1, p2), distinct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/traj_head_v2_big/last.pt",
                    help="the head whose collapse is being explained")
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--seed0", type=int, default=3 * 10 ** 7)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--allcond", action="store_true")
    ap.add_argument("--excl", type=float, default=5.0,
                    help="exclusion radius for the second EVIDENCE peak (one grid cell)")
    ap.add_argument("--wins", default="10,20,40",
                    help="geodesic window radii in degrees for the LOCAL readout")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    h = load_head(args.ckpt, device)
    # Render the scene at the head's own order. Hardcoding 5 here silently
    # measured the wrong world as soon as the order ablation existed.
    order = h.spec.order
    dirs = h.dirs
    wins = [float(x) for x in args.wins.split(",")]
    names = ["GLOBAL"] + [f"LOCAL {w:g}deg" for w in wins] + ["ARGMAX", "EVIDENCE"]

    if args.allcond:
        ds = SceneDataset(args.n, order=order, dur=4.0, seed0=args.seed0)
    else:
        ds = SceneDataset(args.n, order=order, dur=4.0, seed0=args.seed0,
                          rho=(0.0,), drr_db=(None,))

    # per readout: close-source collapse, far-pair bias, active error
    acc = {nm: {"close": [], "far": [], "act": []} for nm in names}
    # the reference-free form: sep(GLOBAL) - sep(LOCAL) binned by true separation
    drift = {"close": [], "far": []}
    merged = {"close": [], "far": [], "close_vac": [], "far_vac": []}
    per_band = {i: [] for i in range(4)}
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
            az_g, el_g, logits = h(mix)
        n_fr = az_g.shape[-1]
        az_r, el_r = resample_ref(az_o, el_o, n_fr)
        act = frame_activity(dry, valid, n_fr) & torch.isfinite(az_r) & torch.isfinite(el_r)
        az_r, el_r = torch.nan_to_num(az_r), torch.nan_to_num(el_r)

        # (B, K, N, D) -- the permutation is chosen ONCE, on the readout the model
        # actually uses, so every readout is scored under the same slot->source
        # assignment and a readout cannot win by relabelling.
        p = best_permutation(az_g, el_g, az_r, el_r, act)
        lg = logits[:, p]
        act = act
        st = angular_error(az_r[:, 0], el_r[:, 0], az_r[:, 1], el_r[:, 1])[0]
        live = act[0, 0] & act[0, 1]
        near, far = live & (st < 30.0), live & (st >= 30.0)

        with torch.no_grad():
            ev_a, ev_e = read_evidence(h.spec(mix), dirs, args.excl)
        # the evidence peaks are not the head's slots, so they get their own
        # assignment to the truth -- otherwise this row would be scored under a
        # labelling chosen for a different estimator.
        pe = best_permutation(ev_a, ev_e, az_r[:, :2], el_r[:, :2], act[:, :2])
        ev_a, ev_e = ev_a[:, pe], ev_e[:, pe]

        reads = ([read_global(lg, dirs)]
                 + [read_local(lg, dirs, w) for w in wins]
                 + [read_argmax(lg, dirs), (ev_a, ev_e)])
        sep_by_name = {}
        for nm, (a, e) in zip(names, reads):
            s = angular_error(a[0, 0], e[0, 0], a[0, 1], e[0, 1])
            sep_by_name[nm] = s
            if near.any():
                acc[nm]["close"] += (s - st)[near].cpu().tolist()
            if far.any():
                acc[nm]["far"] += (s - st)[far].cpu().tolist()
            for j in range(min(int(b["k"]), a.shape[1])):   # EVIDENCE has 2 peaks only
                a_ = act[0, j]
                if a_.any():
                    err = angular_error(a[0, j], e[0, j], az_r[:, j][0], el_r[:, j][0])
                    acc[nm]["act"] += err[a_].cpu().tolist()

        with torch.no_grad():
            mg, dist = resolvable(h.spec(mix), dirs, az_r, el_r)
        mg, dist = mg[0], dist[0]
        for key, sel in (("close", near), ("far", far)):
            s_ = sel & dist
            if s_.any():
                merged[key] += mg[s_].float().cpu().tolist()
            merged[key + "_vac"] += (sel & ~dist).float()[sel].cpu().tolist()

        with torch.no_grad():
            sp = h.spec(mix)
        for bi in range(4):
            mb, db = resolvable(sp, dirs, az_r, el_r, band=bi)
            s_ = near & db[0]
            if s_.any():
                per_band[bi] += mb[0][s_].float().cpu().tolist()

        ref = sep_by_name[f"LOCAL {wins[0]:g}deg"]
        d = sep_by_name["GLOBAL"] - ref
        if near.any():
            drift["close"] += d[near].cpu().tolist()
        if far.any():
            drift["far"] += d[far].cpu().tolist()

    cond = "full rho/DRR sweep" if args.allcond else "anechoic, uncorrelated"
    print("# Contraction bias: is the close-source collapse in the readout?\n")
    print(f"head `{os.path.basename(os.path.dirname(args.ckpt))}`, n={n_used} scenes "
          f"with k>=2, seed0={args.seed0}, {cond}.\n")
    print("Same logits, same slot assignment, three readouts. Collapse is the")
    print("inter-track separation minus the true separation: negative = the tracks")
    print("are pulled together.\n")
    print("| readout | collapse, true sep < 30 deg | bias, true sep >= 30 deg | active-frame error |")
    print("|---|---|---|---|")
    for nm in names:
        c = boot(acc[nm]["close"])
        f = boot(acc[nm]["far"])
        a = boot(acc[nm]["act"])
        print(f"| {nm} | {c[0]:+.2f} [{c[1]:+.2f}, {c[2]:+.2f}] "
              f"| {f[0]:+.2f} [{f[1]:+.2f}, {f[2]:+.2f}] "
              f"| {a[0]:.2f} [{a[1]:.2f}, {a[2]:.2f}] |")

    print(f"\n## Reference-free form: sep(GLOBAL) - sep(LOCAL {wins[0]:g}deg)\n")
    print("How much the far tail moves the tracks together, without using the truth")
    print("for anything but the binning.\n")
    print("| true separation | drift (deg) |")
    print("|---|---|")
    for k, lab in (("close", "< 30 deg"), ("far", ">= 30 deg")):
        m, lo, hi = boot(drift[k])
        print(f"| {lab} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    print("\n## Is the evidence even resolvable?\n")
    print("Fraction of live frames where the raw steered power has NO dip between")
    print("the two true directions -- one lobe, not two.\n")
    print("| true separation | merged into one lobe | frames where the test is vacuous |")
    print("|---|---|---|")
    for k, lab in (("close", "< 30 deg"), ("far", ">= 30 deg")):
        v = np.asarray(merged[k], float)
        vac = np.asarray(merged[k + "_vac"], float)
        print(f"| {lab} | {100 * v.mean():.0f}% of {len(v)} frames "
              f"| {100 * vac.mean():.0f}% (midpoint quantises onto a source cell) |")
    print("\nPer band (the head sees the four bands separately). SH matched-filter")
    print("beamwidth is set by the ORDER, not by frequency -- Y carries no frequency")
    print("index -- so no band should resolve better, and this checks that.\n")
    print("| band | merged, true sep < 30 deg |")
    print("|---|---|")
    for bi in range(4):
        v = np.asarray(per_band[bi], float)
        print(f"| {bi} | {100 * v.mean():.0f}% |")
    print("\nCONTRACTION predicts: collapse much smaller under LOCAL/ARGMAX, and the")
    print("drift strongly negative for close pairs and ~0 for far pairs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
