#!/usr/bin/env python
"""Train the trajectory head, and judge it against the classical peak-picker.

The gate, fixed before running:

  * the head must beat `tools/baseline_sweep.py: estimate_beamform` -- the same
    grid, the same evidence, no memory across frames -- in median angular error
    on the same scenes. If it cannot, there is nothing to joint-estimate with
    and the system stays oracle-conditioned.
  * angular error is reported, but it is NOT the number that decides the paper.
    `harmonic_floor.md` §3 and `model_gate.md` §1 together say a few degrees can
    hide 7 dB of stem. The decision is `tools/eval_joint.py`, which feeds these
    trajectories to the separator and measures SI-SDR.

Both arms are measured on the same scenes in the same eval, as in `train.py`,
so a drift in the data moves both.

Silent frames are excluded from the loss and from the metric. That is not a
convenience: `harmonic_floor.md` §0 measured what including them does.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.dataset import SceneDataset  # noqa: E402
from model.separator import HOP, N_FFT  # noqa: E402
from model.traj_head import (  # noqa: E402
    TrajectoryHead, angles_from_unit, heatmap_loss, permutations_for,
    pit_direction_loss, unit_from_angles,
)

SR = 16000


def frame_activity(dry, valid, n_frames, floor_db=20.0):
    """(B, K, T) dry stems -> (B, K, N) bool: is this source sounding here?

    Same rule as `tools/adversarial_sweep.py: score_active` -- 20 dB below the
    source's own 90th percentile -- so the head is trained on exactly the frames
    the floor is scored on.
    """
    b, k, t = dry.shape
    x = dry.reshape(b * k, 1, t)
    e = torch.nn.functional.avg_pool1d(x ** 2, kernel_size=N_FFT, stride=HOP,
                                       padding=N_FFT // 2, count_include_pad=True)
    rms = e.clamp_min(0).sqrt().reshape(b, k, -1)
    if rms.shape[-1] < n_frames:
        rms = torch.nn.functional.pad(rms, (0, n_frames - rms.shape[-1]))
    rms = rms[..., :n_frames]
    thr = torch.quantile(rms, 0.9, dim=-1, keepdim=True) * 10 ** (-floor_db / 20)
    return (rms >= thr.clamp_min(1e-12)) & (valid[..., None] > 0)


def resample_ref(az, el, n_frames):
    """Control-rate reference -> frame rate, nearest neighbour (see resample_traj)."""
    idx = torch.linspace(0, az.shape[-1] - 1, n_frames, device=az.device).round().long()
    return az[..., idx], el[..., idx]


def angular_error(az_a, el_a, az_b, el_b):
    """Great-circle angle in degrees between two direction fields."""
    va, vb = unit_from_angles(az_a, el_a), unit_from_angles(az_b, el_b)
    cos = (va * vb).sum(-1).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(cos))


def classical_peaks(spec_module, mixture, k, dirs_az, dirs_el):
    """Per-frame grid argmax, k peaks, no memory -- the classical competitor.

    Deliberately the same grid and the same steered power the head sees, so the
    comparison isolates what the head does with the evidence.
    """
    with torch.no_grad():
        P = spec_module(mixture).sum(1)            # (B, El, Az, N)
    b, ne, na, n = P.shape
    flat = P.permute(0, 3, 1, 2).reshape(b, n, ne * na)
    idx = flat.topk(k, dim=-1).indices             # (B, N, k)
    az = dirs_az[idx].permute(0, 2, 1)
    el = dirs_el[idx].permute(0, 2, 1)
    return az, el


def best_permutation(az_hat, el_hat, az_ref, el_ref, active):
    """Slot -> source assignment minimising mean active-frame angular error.

    One assignment for the whole scene, not per frame: the slots are supposed to
    carry identity across time, so letting them re-assign frame by frame would
    score a tracker that does not track.
    """
    import itertools
    k = az_hat.shape[1]
    best = None
    for perm in itertools.permutations(range(k)):
        idx = torch.tensor(perm, device=az_hat.device)
        err = angular_error(az_hat[:, idx], el_hat[:, idx], az_ref, el_ref)
        tot = torch.where(active, err, torch.zeros_like(err)).sum() / active.sum().clamp_min(1)
        if best is None or tot < best[0]:
            best = (tot, err, idx)
    return best[2]


def match_error(az_hat, el_hat, az_ref, el_ref, active):
    """Best-permutation median angular error over active frames, in degrees."""
    idx = best_permutation(az_hat, el_hat, az_ref, el_ref, active)
    err = angular_error(az_hat[:, idx], el_hat[:, idx], az_ref, el_ref)[active]
    return float(err.median()) if err.numel() else float("nan")


def evaluate(head, loader, device, max_batches=None):
    head.eval()
    head_errs, cls_errs = [], []
    A, E = head.dirs.new_zeros(1), None
    from model.traj_head import grid_directions
    ga, ge = grid_directions()
    ga = torch.from_numpy(ga.ravel()).float().to(device)
    ge = torch.from_numpy(ge.ravel()).float().to(device)
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if max_batches and bi >= max_batches:
                break
            mix = batch["mixture"].to(device)
            az_h, el_h, _ = head(mix)
            n = az_h.shape[-1]
            az_r, el_r = resample_ref(batch["az"].to(device), batch["el"].to(device), n)
            act = frame_activity(batch["dry"].to(device), batch["valid"].to(device), n)
            act = act & torch.isfinite(az_r) & torch.isfinite(el_r)
            az_r = torch.nan_to_num(az_r, nan=0.0)
            el_r = torch.nan_to_num(el_r, nan=0.0)
            if not act.any():
                continue
            head_errs.append(match_error(az_h, el_h, az_r, el_r, act))
            az_c, el_c = classical_peaks(head.spec, mix, az_h.shape[1], ga, ge)
            cls_errs.append(match_error(az_c, el_c, az_r, el_r, act))
    head.train()
    return {"head_deg": float(np.nanmedian(head_errs)),
            "classical_deg": float(np.nanmedian(cls_errs)),
            "n": len(head_errs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--order", type=int, default=5)
    ap.add_argument("--dur", type=float, default=4.0)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=8)
    ap.add_argument("--out", default="runs/traj_head")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--hm-weight", type=float, default=0.05,
                    help="weight on the heatmap cross-entropy; see heatmap_loss. "
                         "The cosine term stays the primary loss because the soft "
                         "readout beat the argmax readout by 15 deg in the probe.")
    ap.add_argument("--anechoic-only", action="store_true")
    ap.add_argument("--spec-kind", default="bartlett",
                    choices=["bartlett", "subspace", "both"],
                    help="which spatial evidence the head reads. Bartlett is "
                         "beamwidth-limited and merges close pairs 99% of the "
                         "time; the subspace map does not (subspace_evidence.md).")
    ap.add_argument("--k-sub", type=int, default=3,
                    help="assumed signal-subspace rank for --spec-kind subspace/both")
    ap.add_argument("--k", type=int, nargs="+", default=None,
                    help="source counts to draw from; default is the dataset's own "
                         "(2, 3). `--k 3` isolates whether mixing counts is what "
                         "costs the head its directions at k=3 "
                         "(joint_estimation.md 3).")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cond = dict(rho=(0.0,), drr_db=(None,)) if args.anechoic_only else {}
    if args.k:
        cond["k"] = tuple(args.k)
    train = SceneDataset(args.steps * args.batch, order=args.order, dur=args.dur,
                         seed0=0, **cond)
    val = SceneDataset(64, order=args.order, dur=args.dur, seed0=10 ** 7, **cond)
    tl = DataLoader(train, batch_size=args.batch, num_workers=args.workers)
    vl = DataLoader(val, batch_size=args.batch, num_workers=2)

    head = TrajectoryHead(order=args.order, hidden=args.hidden,
                          spec_kind=args.spec_kind, k_sub=args.k_sub).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    t0 = time.time()

    for step, batch in enumerate(tl, 1):
        mix = batch["mixture"].to(device)
        az_h, el_h, lg = head(mix)
        n = az_h.shape[-1]
        az_r, el_r = resample_ref(batch["az"].to(device), batch["el"].to(device), n)
        act = frame_activity(batch["dry"].to(device), batch["valid"].to(device), n)
        act = act & torch.isfinite(az_r) & torch.isfinite(el_r)
        if not act.any():
            continue
        az_rz, el_rz = torch.nan_to_num(az_r), torch.nan_to_num(el_r)
        cos_loss, which = pit_direction_loss(az_h, el_h, az_rz, el_rz, act.float())
        hm = heatmap_loss(lg, head.dirs, az_rz, el_rz, act.float(),
                          permutations_for(which, az_h.shape[1]))
        loss = cos_loss + args.hm_weight * hm
        opt.zero_grad()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
        opt.step()

        if step % 25 == 0:
            rec = {"step": step, "loss": float(loss), "cos": float(cos_loss),
                   "hm": float(hm), "gnorm": float(gn),
                   "sec": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(rec, flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            m = evaluate(head, vl, device, args.eval_batches)
            m.update(step=step, kind="val")
            log.write(json.dumps(m) + "\n"); log.flush()
            print(m, flush=True)
            torch.save({"model": head.state_dict(), "step": step,
                        "args": vars(args)}, os.path.join(args.out, "last.pt"))
        if step >= args.steps:
            break


if __name__ == "__main__":
    raise SystemExit(main())
