#!/usr/bin/env python
"""Train the trajectory head and the separator together, on the stem loss.

This is the one literature recommendation whose MECHANISM we have measured in our
own system. The others failed because the thing that produced their published
gain is absent here -- CI-SDR repairs a filtering penalty worth 0.41 dB to us, AR
feedback repairs guidance that goes stale over 60 s where ours is refreshed every
frame, FiLM supplies a direction that an order-5 steering vector already carries
(`docs/30_results/loss_and_conditioning.md`). What joint training targets is the
gap between conditioning on the true trajectory and conditioning on an estimated
one, and that gap is 8 dB of SI-SDR and 13 dB of SA-SDR in our measurements. The
mechanism is present.

The published result is also specifically that joint training rescues a WEAK
tracker: 0.39 -> 1.97 dB for a particle filter, 5.21 -> 4.56/3.44 for a deep one
(arXiv:2505.14517 Table 1). Our head is not weak in isolation -- it ties a good
classical tracker -- so the honest prediction is a smaller gain than theirs, and
possibly none. Written down before running.

Two things this needs that did not exist:

  * a gradient path from the stems back to the direction. `model/beam.py`
    detached to scipy; `steering_torch` replaces it (tests/test_beam.py).
  * permutation-invariant scoring over SLOTS, because the head's slot order is
    arbitrary and the separator inherits it. Resolving the permutation with the
    truth would be an oracle; PIT over the outputs is not, it only removes a
    label ambiguity.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.dataset import SceneDataset  # noqa: E402
from model.separator import TrajectorySeparator, si_sdr_loss  # noqa: E402
from model.traj_head import TrajectoryHead  # noqa: E402


def pit_si_sdr(y, dry, valid):
    """Best-permutation SI-SDR over slots, chosen PER ITEM. Returns (loss, values).

    One permutation per scene -- not per frame, because slots are supposed to
    carry identity across time, and NOT per batch, because each scene has its own
    correct assignment. Sharing one permutation across a batch of four scored
    three of them against the wrong stems and put the pipeline 21 dB below where
    the same checkpoints measure at batch size one. That was found by evaluating
    at step 0 rather than by reading the code.
    """
    b, k_out, _ = y.shape
    k_ref = dry.shape[1]
    perms = list(itertools.permutations(range(k_out), k_ref))
    cand = []
    for perm in perms:
        idx = torch.tensor(perm, device=y.device)
        _, per = si_sdr_loss(y[:, idx], dry, valid)            # (B, K_ref)
        cand.append(per)
    stack = torch.stack(cand, 0)                               # (P, B, K)
    score = (stack * valid.unsqueeze(0)).sum(-1) / valid.sum(-1).clamp_min(1)
    pick = score.argmax(0)                                     # (B,)
    per = stack[pick, torch.arange(b, device=y.device)]        # (B, K)
    w = valid / valid.sum().clamp(min=1.0)
    return -(per * w).sum(), per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default="runs/traj_head_v2_big/last.pt")
    ap.add_argument("--sep", default="runs/oracle_traj_anechoic/last.pt")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4,
                    help="lower than either pretraining run: both towers start "
                         "converged and this is a fine-tune, not a restart")
    ap.add_argument("--freeze-sep", action="store_true",
                    help="train only the head. Isolates whether the gain, if any, "
                         "comes from the head learning to serve the separator or "
                         "from the separator adapting to the head.")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=8)
    ap.add_argument("--out", default="runs/joint")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--anechoic-only", action="store_true")
    ap.add_argument("--seed", type=int, default=0,
                    help="torch/numpy seed AND the scene-stream offset. P2: the "
                         "leg trained one run per arm, so the run-to-run spread "
                         "was estimated from a single replicate (SB0).")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    cks = torch.load(args.sep, map_location=device, weights_only=False)
    sa = cks["args"]
    sep = TrajectorySeparator(order=sa["order"], hidden=sa["hidden"],
                              film=sa.get("film", False),
                              ar=sa.get("ar", False)).to(device)
    sep.load_state_dict(cks["model"])

    ckh = torch.load(args.head, map_location=device, weights_only=False)
    head = TrajectoryHead(order=sa["order"], hidden=ckh["args"]["hidden"],
                          spec_kind=ckh["args"].get("spec_kind", "bartlett"),
                          k_sub=ckh["args"].get("k_sub", 3)).to(device)
    head.load_state_dict(ckh["model"])

    cond = dict(rho=(0.0,), drr_db=(None,)) if args.anechoic_only else {}
    # the scene stream moves with the seed too: a replicate that reuses the same
    # scenes only resamples the init, which understates the run-to-run spread.
    train = SceneDataset(10 ** 6, order=sa["order"], dur=sa["dur"],
                         seed0=args.seed * 10 ** 6, **cond)
    val = SceneDataset(64, order=sa["order"], dur=sa["dur"], seed0=10 ** 7, **cond)
    tl = DataLoader(train, batch_size=args.batch, num_workers=args.workers,
                    drop_last=True, persistent_workers=args.workers > 0)
    vl = DataLoader(val, batch_size=args.batch, num_workers=2)

    params = list(head.parameters())
    if not args.freeze_sep:
        params += list(sep.parameters())
    else:
        for p in sep.parameters():
            p.requires_grad_(False)
    opt = torch.optim.Adam(params, lr=args.lr)

    def run(batch, train_mode):
        mix = batch["mixture"].to(device)
        dry = batch["dry"].to(device)
        valid = batch["valid"].to(device)
        n_ctrl = batch["az"].shape[-1]
        az_f, el_f, _ = head(mix)
        idx = torch.linspace(0, az_f.shape[-1] - 1, n_ctrl,
                             device=device).round().long()
        y = sep.separate(mix, az_f[..., idx], el_f[..., idx],
                         length=mix.shape[-1], mask=True)
        return pit_si_sdr(y, dry, valid)

    def evaluate():
        head.eval(); sep.eval()
        joint, oracle = [], []
        with torch.no_grad():
            for bi, batch in enumerate(vl):
                if bi >= args.eval_batches:
                    break
                valid = batch["valid"].to(device)
                _, per = run(batch, False)
                joint += per[valid > 0].cpu().tolist()
                # the same separator on the TRUE trajectory, same scenes: the
                # ceiling this is trying to close on
                y = sep.separate(batch["mixture"].to(device), batch["az"].to(device),
                                 batch["el"].to(device),
                                 length=batch["mixture"].shape[-1], mask=True)
                _, per2 = si_sdr_loss(y, batch["dry"].to(device), valid)
                oracle += per2[valid > 0].cpu().tolist()
        head.train(); sep.train()
        return (float(np.nanmedian(joint)), float(np.nanmedian(oracle)),
                len(joint))

    log = open(os.path.join(args.out, "log.jsonl"), "a")
    print(f"joint: head {args.head} + sep {args.sep} "
          f"({'head only' if args.freeze_sep else 'both'})", flush=True)

    # step 0 is not decoration: both towers start converged, so if the first
    # evaluation after training is worse than this one, the joint objective is
    # destroying something rather than failing to improve it
    j0, o0, n0 = evaluate()
    rec = {"step": 0, "kind": "val", "joint": j0, "oracle_traj": o0,
           "gap": j0 - o0, "n": n0}
    log.write(json.dumps(rec) + "\n"); log.flush()
    print(rec, flush=True)

    step, t0 = 0, time.time()
    for batch in tl:
        if step >= args.steps:
            break
        loss, per = run(batch, True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        step += 1

        if step % 25 == 0:
            rec = {"step": step, "loss": float(loss), "gnorm": float(gn),
                   "sec": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(rec, flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            j, o, n = evaluate()
            rec = {"step": step, "kind": "val", "joint": j, "oracle_traj": o,
                   "gap": j - o, "n": n}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(rec, flush=True)
            torch.save({"head": head.state_dict(), "sep": sep.state_dict(),
                        "step": step, "args": vars(args), "sep_args": sa,
                        "head_args": ckh["args"]},
                       os.path.join(args.out, "last.pt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
