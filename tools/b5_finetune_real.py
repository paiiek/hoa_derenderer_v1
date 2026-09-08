#!/usr/bin/env python
"""Fine-tune the joint model on REAL mixtures (train-side scenes only).

The one gap `real_data_eval.md` §4 still admits: the reverberant checkpoint was
trained on synthetic RIRs, so its win on real recordings says a synthetic room is
a useful stand-in, not that the model has ever heard a real one. This closes it.

Objective is unchanged -- PIT stem loss, no direction labels, which is what makes
it runnable on data that has no angular ground truth (B2).

Three things are deliberate:

  * scenes come only from the train side of `dml_scene_split.json`; every number
    that gets reported is measured on the test side.
  * validation is on VAL-side real mixtures -- a third slice carved out of the
    train side, because early stopping is model selection and selecting on the
    test side leaks it. It is run at step 0 first. Both
    towers start converged, so a step-0 number that already beats later ones is
    the answer "fine-tuning destroys something", and that is a result too.
  * `--freeze-sep` isolates which tower the gain (if any) lives in, the same
    control `train_joint.py` carries.

    python3 tools/b5_finetune_real.py --init runs/joint_allcond2/last.pt \
        --steps 600 --out runs/joint_real_ft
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.real_dataset import RealMixtureDataset  # noqa: E402
from model.separator import (  # noqa: E402
    TrajectorySeparator, self_consistency_loss, si_sdr_loss,
)
from model.traj_head import TrajectoryHead, pit_direction_loss  # noqa: E402
from model.train_joint import pit_si_sdr  # noqa: E402
from model.train_traj import frame_activity, resample_ref  # noqa: E402
import itertools  # noqa: E402
from b4_real_eval import classic_tracks  # noqa: E402


class ClassicCondDataset(torch.utils.data.Dataset):
    """Wrap a real-mixture dataset and attach classical MUSIC tracks per item.

    Why this exists. Giving the classical arm the same subspace evidence the head
    got made it BEAT the head on every real condition, in dB and in degrees
    (`SUBSPACE_LEG_STATUS.md` P0/3), and the diagnosis says why: handed a MUSIC
    spectrum the head returns worse directions than reading the peaks off it, and
    worse under a global permutation than per frame, so it is not a tracking bug.
    The learned part therefore stops being the front end.

    The tracks are computed HERE, in the dataset, so the dataloader workers pay
    for the per-frame eigendecomposition in parallel instead of the training step
    paying for it serially.

    The separator was previously fine-tuned on HEAD trajectories and then measured
    while conditioned on classical ones -- a train/test mismatch that the +2.5 dB
    was scored despite. This removes the mismatch.
    """

    def __init__(self, base, order, n_ctrl, spec="music", k_sub=3, tracker="gate"):
        self.base, self.order, self.n_ctrl = base, order, n_ctrl
        self.spec, self.k_sub, self.tracker = spec, k_sub, tracker

    def __len__(self):
        return len(self.base)

    def __getattr__(self, name):
        # the training loop reads `.ids` and friends off the dataset; this is a
        # wrapper, not a replacement, so anything it does not define comes through
        return getattr(self.__dict__["base"], name)

    def __getitem__(self, i):
        b = self.base[i]
        mix = b["mixture"].numpy().T                      # (C,T) -> (T,C)
        k = int(b["k"])
        cl = classic_tracks(mix, k, self.order, self.n_ctrl,
                            tracker=self.tracker, spec=self.spec, k_sub=self.k_sub)
        k_max = b["az"].shape[0]
        az = np.full((k_max, self.n_ctrl), np.nan, dtype=np.float32)
        el = np.full((k_max, self.n_ctrl), np.nan, dtype=np.float32)
        if cl is not None:
            a, e, _ = cl
            az[:k], el[:k] = a[:k], e[:k]
        # a silent or degenerate mixture leaves NaN, and the separator cannot be
        # conditioned on NaN -- the same repair the evaluation makes
        b["cond_az"] = torch.from_numpy(np.nan_to_num(az))
        b["cond_el"] = torch.from_numpy(np.nan_to_num(el))
        return b


def si_sdr_tau(est, ref, valid, tau_db, eps=1e-8):
    """SI-SDR with a floor on how good a source can be asked to get.

    Training on the corpus's real level spread FAILED (-3.87 dB level
    augmentation, -1.34 distribution matching, both on the very condition they
    targeted). The mechanism this tests: with a 19-24 dB spread the plain PIT
    SI-SDR is dominated by the quietest source, whose error term is enormous and
    nearly irreducible, so the gradient is spent on the source that cannot be
    recovered instead of the ones that can.

    Thresholded SI-SDR adds tau to the error floor:

        -10 log10( ||e||^2 / ||s||^2 + 10^(-tau/10) )

    which saturates at tau dB. A source already past tau stops pulling.
    """
    est = est - est.mean(-1, keepdim=True)
    ref = ref - ref.mean(-1, keepdim=True)
    dot = (est * ref).sum(-1, keepdim=True)
    energy = (ref * ref).sum(-1, keepdim=True) + eps
    proj = dot / energy * ref
    noise = est - proj
    rel = (noise.pow(2).sum(-1) + eps) / (proj.pow(2).sum(-1) + eps)
    sisdr = -10 * torch.log10(rel + 10 ** (-tau_db / 10))
    w = valid / valid.sum().clamp(min=1.0)
    return -(sisdr * w).sum(), sisdr


def pit_si_sdr_tau(y, dry, valid, tau_db):
    """`train_joint.pit_si_sdr` with the thresholded loss inside."""
    b, k_out, _ = y.shape
    k_ref = dry.shape[1]
    cand = []
    for perm in itertools.permutations(range(k_out), k_ref):
        idx = torch.tensor(perm, device=y.device)
        _, per = si_sdr_tau(y[:, idx], dry, valid, tau_db)
        cand.append(per)
    stack = torch.stack(cand, 0)
    score = (stack * valid.unsqueeze(0)).sum(-1) / valid.sum(-1).clamp_min(1)
    pick = score.argmax(0)
    per = stack[pick, torch.arange(b, device=y.device)]
    w = valid / valid.sum().clamp(min=1.0)
    return -(per * w).sum(), per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="runs/joint_allcond2/last.pt",
                    help="joint checkpoint to start from (head + sep in one file)")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5,
                    help="a fine-tune on 47 scenes; the joint runs used 1e-5 too")
    ap.add_argument("--freeze-sep", action="store_true")
    ap.add_argument("--freeze-head", action="store_true")
    ap.add_argument("--cond", default="head", choices=["head", "music"],
                    help="what the separator is conditioned on. 'music' uses the "
                         "classical subspace tracks, which beat the head on every "
                         "real condition once given the same evidence; the head "
                         "then has nothing to contribute here and is frozen.")
    ap.add_argument("--cond-spec", default="music", choices=["music", "nbmusic"],
                    help="which spectrum the classical conditioning tracks are "
                         "read from under --cond music. SB12 measured the "
                         "retrain against the broadband arm; the front end the "
                         "leg settled on is the narrowband one (SB17), so the "
                         "retrain owes the same re-measurement.")
    ap.add_argument("--classic-ksub", type=int, default=3,
                    help="signal-subspace rank for --cond music")
    ap.add_argument("--seed", type=int, default=0,
                    help="torch/numpy seed for this training run. P2: the leg "
                         "reported one run per arm, so the spread across runs "
                         "was an estimate from a single replicate (SB0).")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-items", type=int, default=48)
    ap.add_argument("--mixing", default="offset", choices=["offset", "session"])
    ap.add_argument("--levels", default="equal",
                    choices=["equal", "authored", "random"],
                    help="training-side level policy. The evaluation measured a 19 dB "
                         "median level spread in real instants and a -5.25 dB head "
                         "penalty for it; 'random' is the augmentation aimed at that, "
                         "'authored'+session is distribution matching instead.")
    ap.add_argument("--level-range-db", type=float, default=24.0)
    ap.add_argument("--tau-db", type=float, default=None,
                    help="threshold the SI-SDR at this many dB during training, so a "
                         "hopeless quiet source stops dominating the gradient. None "
                         "= the plain loss every earlier run used.")
    ap.add_argument("--sc-weight", type=float, default=0.0,
                    help="weight on the differentiable re-encoder self-consistency "
                         "term ||re-encode(s_hat, tau_hat) - mix||. It is the only "
                         "term that constrains stems and directions jointly without "
                         "a label; the stem loss divides direction out. 0 = every "
                         "run before 2026-08-17.")
    ap.add_argument("--ang-weight", type=float, default=0.0,
                    help="DIRECT direction supervision on real data. The premise "
                         "that this fine-tune had none (B2) does not survive "
                         "`b8_ref_integrity.py`: the per-frame direction read off "
                         "each ISOLATED render -- before any mixing -- is smooth "
                         "(0.2 deg frame-to-frame, quiet sources included) and is "
                         "already trusted enough to be the oracle arm's "
                         "conditioning, which reaches +6.9 dB where the head "
                         "reaches -1.9. It is a DSP estimate, not a label, so the "
                         "ANGLE metric becomes partly self-referential when this "
                         "is on and the dB metric (dry stems) does not. Report dB.")
    ap.add_argument("--val-mixing", default="session",
                    help="validation is run on the HARD condition by default -- "
                         "selecting on the easy one would pick a model that is good "
                         "at the problem we are not trying to solve")
    ap.add_argument("--val-levels", default="authored")
    ap.add_argument("--out", default="runs/joint_real_ft")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.init, map_location=device, weights_only=False)
    order = ck["sep_args"]["order"]
    if args.cond == "music":
        # nothing back-propagates into the head when it does not supply the
        # conditioning, so freezing it is a statement of that, not a knob
        args.freeze_head = True
    sep = TrajectorySeparator(order=order, hidden=ck["sep_args"]["hidden"]).to(device)
    sep.load_state_dict(ck["sep"])
    head = TrajectoryHead(order=order, hidden=ck["head_args"]["hidden"],
                          spec_kind=ck["head_args"].get("spec_kind", "bartlett"),
                          k_sub=ck["head_args"].get("k_sub", 3)).to(device)
    head.load_state_dict(ck["head"])

    train = RealMixtureDataset(10 ** 5, side="train", dur=ck["sep_args"]["dur"], seed0=0,
                               mixing=args.mixing, levels=args.levels,
                               level_range_db=args.level_range_db)
    # side="val", NOT "test": early stopping is model selection, and selecting on
    # the test side leaks it into every number reported from it.
    val = RealMixtureDataset(args.eval_items, side="val",
                             dur=ck["sep_args"]["dur"], seed0=10 ** 6,
                             mixing=args.val_mixing, levels=args.val_levels)
    if args.cond == "music":
        n_ctrl_ds = train[0]["az"].shape[-1]
        train = ClassicCondDataset(train, order, n_ctrl_ds, spec=args.cond_spec,
                                   k_sub=args.classic_ksub)
        val = ClassicCondDataset(val, order, n_ctrl_ds, spec=args.cond_spec,
                                 k_sub=args.classic_ksub)
    tl = DataLoader(train, batch_size=args.batch, num_workers=args.workers,
                    drop_last=True, persistent_workers=args.workers > 0)
    vl = DataLoader(val, batch_size=args.batch, num_workers=2)

    params = []
    if not args.freeze_head:
        params += list(head.parameters())
    else:
        for p in head.parameters():
            p.requires_grad_(False)
    if not args.freeze_sep:
        params += list(sep.parameters())
    else:
        for p in sep.parameters():
            p.requires_grad_(False)
    opt = torch.optim.Adam(params, lr=args.lr)

    def run(batch):
        mix = batch["mixture"].to(device)
        dry = batch["dry"].to(device)
        valid = batch["valid"].to(device)
        n_ctrl = batch["az"].shape[-1]
        az_f, el_f, _ = head(mix)
        idx = torch.linspace(0, az_f.shape[-1] - 1, n_ctrl, device=device).round().long()
        az_c, el_c = az_f[..., idx], el_f[..., idx]
        if args.cond == "music":
            # the separator is conditioned on the classical MUSIC tracks, so the
            # tower being fine-tuned is the one that can still use them
            az_c, el_c = batch["cond_az"].to(device), batch["cond_el"].to(device)
        S = sep(mix, az_c, el_c, mask=True)
        y = sep.to_time(S, mix.shape[-1])
        if args.tau_db is not None:
            loss, per = pit_si_sdr_tau(y, dry, valid, args.tau_db)
        else:
            loss, per = pit_si_sdr(y, dry, valid)
        sc = None
        if args.sc_weight > 0:
            sc = self_consistency_loss(S, az_c, el_c, mix, order)
            loss = loss + args.sc_weight * sc
        ang = None
        if args.ang_weight > 0:
            # scored only where the source is SOUNDING -- the same 20 dB-below-own-
            # 90th-percentile rule the head's synthetic training used, so a silent
            # frame's direction (which nothing can know) is not a target
            n_fr = az_f.shape[-1]
            az_r, el_r = resample_ref(batch["az"].to(device), batch["el"].to(device), n_fr)
            act = (frame_activity(dry, valid, n_fr)
                   & torch.isfinite(az_r) & torch.isfinite(el_r))
            ang, _ = pit_direction_loss(az_f, el_f, torch.nan_to_num(az_r),
                                        torch.nan_to_num(el_r), act)
            loss = loss + args.ang_weight * ang
        return loss, per, (float(sc) if sc is not None else None), \
            (float(ang) if ang is not None else None)

    def evaluate():
        head.eval(); sep.eval()
        joint, oracle = [], []
        with torch.no_grad():
            for batch in vl:
                valid = batch["valid"].to(device)
                _, per, _, _ = run(batch)
                joint += per[valid > 0].cpu().tolist()
                # same separator on the isolated-render reference: the ceiling
                y = sep.separate(batch["mixture"].to(device),
                                 torch.nan_to_num(batch["az"]).to(device),
                                 torch.nan_to_num(batch["el"]).to(device),
                                 length=batch["mixture"].shape[-1], mask=True)
                _, per2 = si_sdr_loss(y, batch["dry"].to(device), valid)
                oracle += per2[valid > 0].cpu().tolist()
        head.train(); sep.train()
        return float(np.nanmedian(joint)), float(np.nanmedian(oracle)), len(joint)

    log = open(os.path.join(args.out, "log.jsonl"), "a")
    tag = "both" if not (args.freeze_sep or args.freeze_head) else (
        "head only" if args.freeze_sep else "sep only")
    print(f"train mixing={args.mixing} levels={args.levels}; "
          f"val mixing={args.val_mixing} levels={args.val_levels}", flush=True)
    print(f"real fine-tune from {args.init} ({tag}), "
          f"{len(train.ids)} train scenes / {len(val.ids)} val scenes (test untouched)", flush=True)

    best = None
    j0, o0, n0 = evaluate()
    rec = {"step": 0, "kind": "val", "joint": j0, "oracle_ref": o0, "n": n0}
    log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)
    best = j0
    torch.save({"head": head.state_dict(), "sep": sep.state_dict(), "step": 0,
                "args": vars(args), "sep_args": ck["sep_args"],
                "head_args": ck["head_args"], "val_joint": j0},
               os.path.join(args.out, "best.pt"))

    step, t0 = 0, time.time()
    for batch in tl:
        if step >= args.steps:
            break
        loss, per, sc, ang = run(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        step += 1
        if step % 25 == 0:
            print(f"  step {step:4d}  loss {float(loss):+.3f}  "
                  + (f"sc {sc:+.2f} dB  " if sc is not None else "")
                  + (f"ang {ang:.4f}  " if ang is not None else "")
                  + f"{(time.time() - t0) / step:.2f} s/step", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            j, o, n = evaluate()
            rec = {"step": step, "kind": "val", "joint": j, "oracle_ref": o, "n": n}
            log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)
            if j > best:                       # keep the best on VAL-side scenes
                best = j
                torch.save({"head": head.state_dict(), "sep": sep.state_dict(),
                            "step": step, "args": vars(args),
                            "sep_args": ck["sep_args"], "head_args": ck["head_args"],
                            "val_joint": j}, os.path.join(args.out, "best.pt"))
    torch.save({"head": head.state_dict(), "sep": sep.state_dict(), "step": step,
                "args": vars(args), "sep_args": ck["sep_args"],
                "head_args": ck["head_args"]}, os.path.join(args.out, "last.pt"))
    print(f"done. best val-side SI-SDR {best:+.2f} dB "
          f"(step 0 was {j0:+.2f})", flush=True)


if __name__ == "__main__":
    main()
