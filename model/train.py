#!/usr/bin/env python
"""Train the trajectory-conditioned separator, and judge it against the floor.

The gate this run exists to answer was fixed before any training happened (see
`docs/30_results/separation_floor.md` and PLAN S3):

  * the model, conditioned on the ORACLE trajectory, must clearly beat the
    classical steered readout -- which is the same network with a unit mask, so
    the comparison is of one quantity, not two -- and move toward the oracle-mask
    bracket. Then trajectory-conditioned separation is the right architecture and
    joint estimation is worth building.
  * if it cannot beat the unit mask, the premise is wrong and the project turns,
    with six weeks left rather than one.

Every eval therefore reports BOTH arms on the same scenes:

    unit    -- mask disabled: the classical floor, recomputed every time
    model   -- the learned mask

and the number that matters is the difference. Reporting the model alone would
hide a drift in the data or the readout; this way a suspicious improvement shows
up as the floor moving too.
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
from model.separator import (  # noqa: E402
    TrajectorySeparator, ci_sdr_loss, si_sdr_loss,
)


def evaluate(model, loader, device, max_batches=None):
    """Median SI-SDR of the model and of the unit-mask floor, on the same scenes."""
    model.eval()
    out = {"model": [], "unit": [], "by_k": {}}
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if max_batches and bi >= max_batches:
                break
            mix = batch["mixture"].to(device)
            dry = batch["dry"].to(device)
            az, el = batch["az"].to(device), batch["el"].to(device)
            valid = batch["valid"].to(device)
            for tag, use_mask in (("model", True), ("unit", False)):
                y = model.separate(mix, az, el, length=mix.shape[-1], mask=use_mask)
                _, per = si_sdr_loss(y, dry, valid)
                v = per[valid > 0].detach().cpu().numpy()
                out[tag].extend(v.tolist())
                if tag == "model":
                    for k in batch["k"].tolist():
                        out["by_k"].setdefault(int(k), [])
            # per-k bookkeeping needs the same masking of padded slots
            for i, k in enumerate(batch["k"].tolist()):
                y = model.separate(mix[i:i + 1], az[i:i + 1], el[i:i + 1],
                                   length=mix.shape[-1], mask=True)
                _, per = si_sdr_loss(y, dry[i:i + 1], valid[i:i + 1])
                out["by_k"].setdefault(int(k), []).extend(
                    per[valid[i:i + 1] > 0].detach().cpu().numpy().tolist())
    model.train()
    med = {t: float(np.nanmedian(out[t])) if out[t] else float("nan")
           for t in ("model", "unit")}
    med["by_k"] = {k: float(np.nanmedian(v)) for k, v in sorted(out["by_k"].items())
                   if v}
    med["n"] = len(out["model"])
    return med


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--order", type=int, default=5)
    ap.add_argument("--dur", type=float, default=4.0)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=8)
    ap.add_argument("--out", default="runs/oracle_traj")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--loss", default="si", choices=("si", "ci"),
                    help="'ci' allows a short FIR between estimate and reference "
                         "before scoring. The beam output IS a filtered stem, so "
                         "SI-SDR spends capacity flattening a transfer function "
                         "the task does not care about (arXiv:2011.15003).")
    ap.add_argument("--ci-taps", type=int, default=512)
    ap.add_argument("--ar", action="store_true",
                    help="feed the previous frame's enhanced magnitude back in. "
                         "Helps most where guidance is worst, which is where an "
                         "ESTIMATED trajectory lives (arXiv:2607.04471).")
    ap.add_argument("--film", action="store_true",
                    help="inject the frame's direction into the mask net via FiLM")
    ap.add_argument("--traj", default="oracle", choices=("oracle", "gate"),
                    help="what trajectory the separator is conditioned on. "
                         "'oracle' was the original gate; 'gate' trains on the "
                         "estimator's own tracks, removing the train/test "
                         "mismatch this model was shipped with -- it had never "
                         "seen a track that jitters or holds still in silence.")
    ap.add_argument("--anechoic-only", action="store_true",
                    help="rho=0, no reverb: the exact condition the floor's "
                         "headline numbers were measured in")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    cond = dict(rho=(0.0,), drr_db=(None,)) if args.anechoic_only else {}
    cond["traj"] = args.traj
    train_ds = SceneDataset(10 ** 6, order=args.order, dur=args.dur, seed0=0, **cond)
    val_ds = SceneDataset(64, order=args.order, dur=args.dur, seed0=10 ** 7, **cond)
    train_ld = DataLoader(train_ds, batch_size=args.batch, num_workers=args.workers,
                          drop_last=True, persistent_workers=args.workers > 0)
    val_ld = DataLoader(val_ds, batch_size=args.batch, num_workers=2)

    model = TrajectorySeparator(order=args.order, hidden=args.hidden,
                                film=args.film, ar=args.ar).to(device)
    # the eval always reports SI-SDR so runs stay comparable across losses; only
    # the TRAINING objective changes
    def train_loss(y, dry, valid):
        if args.loss == "ci":
            return ci_sdr_loss(y, dry, valid, taps=args.ci_taps)
        return si_sdr_loss(y, dry, valid)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    log_path = os.path.join(args.out, "log.jsonl")
    log = open(log_path, "a")
    print(f"params {n_par/1e6:.2f}M  device {device}  out {args.out}", flush=True)

    step, t0 = 0, time.time()
    for batch in train_ld:
        if step >= args.steps:
            break
        mix = batch["mixture"].to(device, non_blocking=True)
        dry = batch["dry"].to(device, non_blocking=True)
        az, el = batch["az"].to(device), batch["el"].to(device)
        valid = batch["valid"].to(device)

        y = model.separate(mix, az, el, length=mix.shape[-1], mask=True)
        loss, per = train_loss(y, dry, valid)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        step += 1

        if step % 25 == 0:
            rec = {"step": step, "loss": float(loss), "gnorm": float(gnorm),
                   # named for the loss actually in use: with --loss ci this is
                   # CI-SDR, and a field called "sisdr" holding CI-SDR is exactly
                   # the kind of mislabel that gets two runs compared as if they
                   # measured the same thing
                   f"train_{args.loss}sdr": float(per[valid > 0].median()),
                   "sec": round(time.time() - t0, 1)}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate(model, val_ld, device, max_batches=args.eval_batches)
            ev.update(step=step, kind="val", gain=ev["model"] - ev["unit"])
            print(json.dumps(ev), flush=True)
            log.write(json.dumps(ev) + "\n")
            log.flush()
            torch.save({"model": model.state_dict(), "step": step, "args": vars(args)},
                       os.path.join(args.out, "last.pt"))

    log.close()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
