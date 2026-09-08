#!/usr/bin/env python3
"""Train the N3 association scorer on TRAIN-split windows, trajectory-supervised.

There is no separator in this loop and no teacher alpha. The linker is unrolled
through the whole window with the learned step size (`model.assoc_scorer.
unroll_soft_learned`), the resulting tracks are matched to the reference
trajectories with one Hungarian assignment per window (scoring is
permutation-invariant, so the labelling the linker happens to choose must not be
charged), and the loss is the mean angular error of the matched tracks in
degrees. That is the quantity the shipped soft linker was designed to reduce, so
the learned arm and the hand-written one are optimising the same thing and the
comparison is not rigged by the objective.

Gradients reach the parameters only through alpha. The Hungarian assignment is
computed on detached positions and is not differentiated -- association identity
stays a hard, classical decision; only the CONFIDENCE in it is learned.

Model selection is on a held-out slice of the TRAIN windows. val is never read
here, by this script or by anything it calls.

    python3 tools/dump_assoc_train.py --n 400
    python3 tools/train_assoc_scorer.py --dump runs/assoc_train_dump.npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.assoc_scorer import AssocScorer, unroll_soft_learned  # noqa: E402


def load_dump(path):
    d = np.load(path)
    n = int(d["n"])
    return [{"az": d[f"az{i}"].astype(np.float64),
             "el": d[f"el{i}"].astype(np.float64),
             "sc": d[f"sc{i}"].astype(np.float64),
             "ref": d[f"ref{i}"].astype(np.float64),
             "k": int(d["k"][i])} for i in range(n)]


def window_loss(w, model, gate_deg, prior_w=0.0):
    """Mean matched angular error (deg) of the unrolled tracks for one window."""
    pos, valid, (a_l, a_c) = unroll_soft_learned(
        w["az"], w["el"], w["sc"], model, gate_deg=gate_deg)
    if pos is None or not valid.any():
        return None
    ref = torch.as_tensor(w["ref"], dtype=pos.dtype)             # (n_fr,k,3)
    vt = torch.as_tensor(valid)
    p, r = pos[vt], ref[vt]                                      # (m,k,3)
    k = p.shape[1]
    # (k_track, k_ref) angular error, degrees
    cos = torch.einsum("mid,mjd->mij", p, r).clamp(-1 + 1e-7, 1 - 1e-7)
    ang = torch.rad2deg(torch.arccos(cos))                       # (m,k,k)
    with torch.no_grad():
        cm = np.nan_to_num(ang.mean(0).detach().cpu().numpy(), nan=180.0)
    ri, ci = linear_sum_assignment(cm)
    sel = ang[:, ri, ci]                                         # (m, k)
    good = torch.isfinite(sel)
    if not bool(good.any()):
        return None
    loss = sel[good].mean()
    if prior_w > 0.0 and a_l is not None:
        loss = loss + prior_w * ((a_l - a_c) ** 2).mean()
    return loss


@torch.no_grad()
def evaluate(ws, model, gate_deg):
    vals = []
    for w in ws:
        v = window_loss(w, model, gate_deg)
        if v is not None:
            vals.append(float(v))
    return float(np.mean(vals)) if vals else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="runs/assoc_train_dump.npz")
    ap.add_argument("--gate", type=float, default=20.0,
                    help="the scale c of the Cauchy prior the scorer is a "
                         "residual on. The shipped 20 deg; NOT retuned here.")
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--out-scale", type=float, default=2.0)
    ap.add_argument("--drop-feats", type=int, nargs="*", default=[],
                    help="feature indices the scorer may NOT see (the mechanism "
                         "ablation): 4 = the contention feature d_other, 2 3 = "
                         "the two MUSIC peak-score features. Feature 1 is the "
                         "Cauchy base and cannot be dropped.")
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16, help="windows per step")
    ap.add_argument("--prior-w", type=float, default=0.0,
                    help="weight of a squared pull of alpha toward alpha_cauchy")
    ap.add_argument("--holdout", type=float, default=0.15)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0,
                    help="model init and batch order. NOT the held-out split: "
                         "the seed-robustness runs must be scored on the same "
                         "60 windows, or a seed difference and a split "
                         "difference would be confounded.")
    ap.add_argument("--split-seed", type=int, default=0,
                    help="which windows are held out. Held at 0 across seeds.")
    ap.add_argument("--out", default="runs/assoc_scorer")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    ws = load_dump(args.dump)
    idx = np.random.default_rng(args.split_seed).permutation(len(ws))
    rng = np.random.default_rng(args.seed)
    n_ho = max(1, int(round(args.holdout * len(ws))))
    ho = [ws[i] for i in idx[:n_ho]]
    tr = [ws[i] for i in idx[n_ho:]]
    print(f"{len(tr)} train / {len(ho)} held-out windows", flush=True)

    model = AssocScorer(hidden=args.hidden, out_scale=args.out_scale,
                        drop=tuple(args.drop_feats)).double()
    if args.drop_feats:
        print(f"ABLATION: features {args.drop_feats} zeroed", flush=True)
    print(f"scorer parameters: {model.n_params()}", flush=True)

    # the zero-residual model IS the shipped Cauchy linker, so this is the
    # baseline the learned arm has to beat on held-out TRAIN windows
    base_ho = evaluate(ho, model, args.gate)
    base_tr = evaluate(tr, model, args.gate)
    print(f"cauchy baseline: train {base_tr:.3f} deg  heldout {base_ho:.3f} deg",
          flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best, best_state, bad, hist = base_ho, {k: v.clone() for k, v in model.state_dict().items()}, 0, []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        order = rng.permutation(len(tr))
        run, nb = [], 0
        opt.zero_grad()
        acc = None
        for c, i in enumerate(order):
            l = window_loss(tr[i], model, args.gate, prior_w=args.prior_w)
            if l is None:
                continue
            acc = l if acc is None else acc + l
            nb += 1
            run.append(float(l.detach()))
            if nb >= args.batch or c == len(order) - 1:
                (acc / nb).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                opt.zero_grad()
                acc, nb = None, 0
        v = evaluate(ho, model, args.gate)
        hist.append({"epoch": ep, "train": float(np.mean(run)), "heldout": v})
        flag = ""
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
            flag = " *"
        else:
            bad += 1
        print(f"epoch {ep:3d}  train {np.mean(run):7.3f}  heldout {v:7.3f}"
              f"  ({time.time() - t0:.0f}s){flag}", flush=True)
        if bad >= args.patience:
            print(f"early stop after {bad} epochs without improvement")
            break

    os.makedirs(args.out, exist_ok=True)
    model.load_state_dict(best_state)
    torch.save({"state": best_state, "hidden": args.hidden,
                "out_scale": args.out_scale, "gate": args.gate,
                "drop": tuple(args.drop_feats),
                "n_params": model.n_params(), "args": vars(args),
                "cauchy_heldout": base_ho, "best_heldout": best,
                "history": hist}, os.path.join(args.out, "last.pt"))
    json.dump({"cauchy_train": base_tr, "cauchy_heldout": base_ho,
               "best_heldout": best, "history": hist,
               "n_params": model.n_params()},
              open(os.path.join(args.out, "train_log.json"), "w"), indent=1)
    print(f"best heldout {best:.3f} deg vs cauchy {base_ho:.3f} deg "
          f"-> {args.out}/last.pt")


if __name__ == "__main__":
    main()
