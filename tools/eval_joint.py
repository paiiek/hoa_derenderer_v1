#!/usr/bin/env python
"""The system measurement: what does the separator do on ESTIMATED trajectories?

Everything before this fed the separator the oracle trajectory, so no number so
far is a system number. `model_gate.md` §1 measured what the oracle is worth:
handing over the true trajectory instead of a classical estimate is +6.7 dB.
This tool asks how much of that the head gives back.

Six arms, all on the SAME scenes, all through the same separator, so the only
thing that varies is where the conditioning came from:

    oracle    + model / unit     -- the upper bound, and the classical readout at it
    head      + model / unit     -- THE SYSTEM
    classical + model / unit     -- fine-grid per-frame peak-picking (642 directions,
                                    no memory), assignment resolved against the truth,
                                    i.e. the floor with every ambiguity in its favour

The `unit` arms matter as much as the `model` ones: they separate "the head found
the source" from "the mask cleaned it up".

Angular error is reported alongside but does not decide anything, and it is
scored on ACTIVE frames only (`harmonic_floor.md` §0).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baseline_sweep import estimate_beamform  # noqa: E402
from spatial.doa import music_peaks, narrowband_music_peaks  # noqa: E402
from spatial.conventions import angular_error_deg  # noqa: E402
from spatial.tracking import (  # noqa: E402
    link_frames_blind, link_frames_gated, link_frames_tracked,
)
from separation_floor import assign_frames  # noqa: E402
from model.dataset import SceneDataset  # noqa: E402
from model.separator import (  # noqa: E402
    TrajectorySeparator, sa_sdr, si_metrics, si_sdr_loss,
)
from model.traj_head import TrajectoryHead  # noqa: E402
from model.train_traj import (  # noqa: E402
    angular_error, best_permutation, frame_activity, match_error, resample_ref,
)

SR, CTRL = 16000, 50.0


def to_control(t_src, az, el, n_ctrl, dur):
    """Resample an estimated direction field onto the separator's control grid.

    Nearest neighbour, like `resample_traj` -- interpolating angles across a gap
    would invent a direction, and these estimates have gaps by construction.
    """
    t_dst = np.linspace(0.0, dur, n_ctrl)
    idx = np.clip(np.searchsorted(t_src, t_dst), 0, len(t_src) - 1)
    return az[idx], el[idx]


def classical_trajectory(mixture_np, specs, order, k, n_ctrl, dur, blind=False, gate=30.0,
                         spec="bartlett", k_sub=3):
    """Fine-grid peak-picking, per frame.

    `blind=False` resolves the frame-to-frame assignment against the truth
    (`assign_frames`) -- the floor with every ambiguity in its favour.
    `blind=True` links frames to each other instead, which is what a classical
    tracker can actually do without knowing the answer.
    """
    # Which spectrum the classical arm reads. Every synthetic margin in this
    # project was measured against the Bartlett one; on real data giving this arm
    # MUSIC flipped the sign of the claim (SUBSPACE_LEG_STATUS.md), so the
    # synthetic numbers owe the same re-measurement.
    # 'nbmusic' is the front end the real-data leg settled on (SB17); the
    # synthetic conditions owe their numbers against THAT arm, not against the
    # broadband covariance that violated MUSIC's narrowband assumption.
    if spec == "nbmusic":
        t, az, el = narrowband_music_peaks(mixture_np, SR, order, k, k_sub=k_sub)
    elif spec == "music":
        t, az, el = music_peaks(mixture_np, SR, order, k, k_sub=k_sub)
    else:
        t, az, el = estimate_beamform(mixture_np, SR, order, k)
    if blind == "gate":
        az_s, el_s = link_frames_gated(az, el, gate_deg=gate)
    elif blind == "track":
        az_s, el_s = link_frames_tracked(az, el, gate_deg=gate)
    elif blind:
        az_s, el_s = link_frames_blind(az, el)
    else:
        az_s, el_s = assign_frames(t, az, el, specs)
    out_az, out_el = [], []
    for j in range(az_s.shape[1]):
        a, e = to_control(t, az_s[:, j], el_s[:, j], n_ctrl, dur)
        out_az.append(a); out_el.append(e)
    return np.stack(out_az), np.stack(out_el)


def linked_error_deg(az_s, el_s, t, specs):
    """Median angular error of a linked track set, best permutation, numpy side.

    Used to calibrate a linker without paying for the separator.
    """
    import itertools
    ref_az = np.stack([np.interp(t, s.t_ctrl, s.az_deg) for s in specs], axis=1)
    ref_el = np.stack([np.interp(t, s.t_ctrl, s.el_deg) for s in specs], axis=1)
    n_src = len(specs)
    best = None
    for perm in itertools.permutations(range(az_s.shape[1]), n_src):
        e = np.concatenate([
            angular_error_deg(ref_az[:, i], ref_el[:, i],
                              az_s[:, p], el_s[:, p]).ravel()
            for i, p in enumerate(perm)])
        e = e[np.isfinite(e)]
        m = float(np.median(e)) if e.size else np.inf
        if best is None or m < best:
            best = m
    return best


def estimate_k(az_hf, el_hf, thresh_deg):
    """Blind source count: slots that track the same direction are one source.

    The head always emits k_max slots. When the scene has fewer sources the
    spare slots do not go quiet -- they duplicate a source -- so the count is a
    clustering question, not a thresholding one. Single-link merge on the median
    angular distance between slot trajectories; returns (k_hat, representatives).
    """
    k = az_hf.shape[0]                       # (K, N), slots first
    d = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            e = angular_error_deg(az_hf[i], el_hf[i], az_hf[j], el_hf[j])
            d[i, j] = d[j, i] = float(np.median(e))
    parent = list(range(k))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a

    for i in range(k):
        for j in range(i + 1, k):
            if d[i, j] < thresh_deg:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(k):
        groups.setdefault(find(i), []).append(i)
    reps = [g[0] for g in groups.values()]
    return len(reps), sorted(reps)


def score_pit(y, dry, valid, mix_w):
    """SI-SDR with the estimate-to-source assignment chosen to maximise it.

    Permutation-invariant scoring is the standard convention for unordered
    separation and is applied identically to every arm, so it is not a favour to
    one of them -- it removes a label ambiguity in the METRIC, and tells the
    estimator nothing about where the sources are. That is the difference between
    this and `assign_frames`, which repairs the ESTIMATE using the truth.

    A true source with no estimate assigned to it (k_hat < k) is charged the
    do-nothing SI-SDR of the omni mixture channel against that stem: failing to
    output a source is worth exactly as much as not having tried. Extra estimates
    (k_hat > k) are discarded and cost nothing, so this metric does not penalise
    over-counting -- a limit of the measurement, recorded rather than hidden.
    """
    from scipy.optimize import linear_sum_assignment as lsa
    ref = dry[0][valid[0] > 0]                          # (k, T) true stems
    est = y[0]                                          # (Ke, T)
    k, ke = ref.shape[0], est.shape[0]
    sis = np.empty((ke, k))
    for a in range(ke):
        for b in range(k):
            _, s = si_sdr_loss(est[a][None, None], ref[b][None, None],
                               torch.ones(1, 1, device=est.device))
            sis[a, b] = float(s)
    _, s_do = si_sdr_loss(mix_w[None, None].expand(1, k, -1), ref[None],
                          torch.ones(1, k, device=est.device))
    do = s_do[0].cpu().numpy()
    r, c = lsa(-sis)
    out = do.copy()
    out[c] = sis[r, c]
    # the assignment is returned so that any OTHER metric computed on these
    # outputs uses the same pairing. Computing SI-SIR on the unpermuted order was
    # the same bug as the 24 dB one in section 0, and it announced itself the same
    # way: SI-SIR came out BELOW SI-SDR, which the decomposition forbids.
    return out.tolist(), dict(zip(c.tolist(), r.tolist()))


def count_report(hits, conf, thresh):
    """Source counting, reported so the number cannot flatter itself.

    k is drawn from {2, 3}, so this is a BINARY problem and a majority-class
    guesser already scores whatever the commoner class is worth. Plain accuracy
    against that baseline is close to meaningless, and a bare "67% correct" reads
    as a result when it is barely above chance -- so the baseline, an interval,
    and a chance-corrected scalar are all mandatory here, not optional polish.
    """
    n = len(hits)
    if not n:
        return ""
    acc = float(np.mean(hits))
    truths = [a for (a, _), c in conf.items() for _ in range(c)]
    major = max(truths.count(v) for v in set(truths)) / n
    # Wilson interval: correct near the boundary where the normal approximation
    # is not, and the lower bound is the number that decides whether the counter
    # beats chance at all
    z = 1.96
    d = 1 + z ** 2 / n
    c = (acc + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(acc * (1 - acc) / n + z ** 2 / (4 * n ** 2)) / d
    per_class = {}
    for (a, b), cnt in conf.items():
        per_class.setdefault(a, [0, 0])
        per_class[a][1] += cnt
        if a == b:
            per_class[a][0] += cnt
    recalls = {a: v[0] / v[1] for a, v in per_class.items()}
    bal = float(np.mean(list(recalls.values())))

    ks = sorted(per_class)
    if len(ks) == 2:
        a, b = ks
        tp = conf.get((a, a), 0); fn = conf.get((a, b), 0)
        fp = conf.get((b, a), 0); tn = conf.get((b, b), 0)
        den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        mcc = (tp * tn - fp * fn) / den if den > 0 else float("nan")
    else:
        mcc = float("nan")

    out = [f"source count (blind, merge at {thresh:.0f}deg), n={n}:", ""]
    out.append(f"- accuracy **{100 * acc:.0f}%**, 95% Wilson CI "
               f"[{100 * (c - h):.0f}%, {100 * (c + h):.0f}%]")
    out.append(f"- majority-class baseline **{100 * major:.0f}%** "
               f"(k is binary here -- read the accuracy against THIS, not against 0)")
    out.append(f"- balanced accuracy {100 * bal:.0f}%, MCC {mcc:+.2f} "
               f"(chance-corrected; 0 = chance)")
    out.append("- per-class recall: " + ", ".join(f"k={a} {100 * r:.0f}%"
                                                  for a, r in sorted(recalls.items())))
    out.append("- confusion: " + ", ".join(f"true {a} -> {b}: {n_}"
                                           for (a, b), n_ in sorted(conf.items())))
    out.append("")
    return "\n".join(out)


def paired(a, b, scenes, n_boot=10000, seed=0):
    """Median per-item delta a-b, with a bootstrap CI resampled over SCENES.

    Every arm is measured on the same scenes in the same order, so comparing two
    marginal medians throws away the pairing and hands a reviewer one line of
    arithmetic: a 1-3 dB claim inside a 7 dB per-scene IQR is not supportable
    unpaired at this n. The scene, not the source, is the sampling unit -- two
    stems from one scene share its difficulty, its room and its content.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    scenes = np.asarray(scenes)
    if a.shape != b.shape or a.shape != scenes.shape:
        return (np.nan,) * 4
    d = a - b
    ok = np.isfinite(d)
    d, scenes = d[ok], scenes[ok]
    if not d.size:
        return (np.nan,) * 4
    uniq = np.unique(scenes)
    rng = np.random.default_rng(seed)
    idx = {s: np.flatnonzero(scenes == s) for s in uniq}
    boot = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        boot[i] = np.median(np.concatenate([d[idx[s]] for s in pick]))
    return (float(np.median(d)), float(np.percentile(boot, 2.5)),
            float(np.percentile(boot, 97.5)), float(np.std(d, ddof=1)))


def med(v):
    v = np.asarray([x for x in v if np.isfinite(x)], dtype=float)
    return float(np.median(v)) if v.size else float("nan")


def iqr(v):
    v = np.asarray([x for x in v if np.isfinite(x)], dtype=float)
    return (float(np.percentile(v, 25)), float(np.percentile(v, 75))) if v.size else (np.nan,) * 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sep", default="runs/oracle_traj_anechoic/last.pt")
    ap.add_argument("--head", default="runs/traj_head_anechoic/last.pt")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed0", type=int, default=3 * 10 ** 7,
                    help="disjoint from train (0..), val (1e7..) and verify (2e7..)")
    ap.add_argument("--anechoic-only", action="store_true")
    ap.add_argument("--dur", type=float, default=4.0)
    ap.add_argument("--blind", action="store_true",
                    help="also run arms with the permutation and source-count "
                         "oracles removed, and the classical arm linking frames "
                         "to each other instead of to the truth")
    ap.add_argument("--k-thresh", type=float, default=20.0,
                    help="slot-merge threshold in degrees for estimate_k; "
                         "calibrate on val seeds with --calibrate-k, never on these")
    ap.add_argument("--track-gate", type=float, default=30.0,
                    help="gate for link_frames_tracked; 180 disables coasting")
    ap.add_argument("--room", type=float, nargs=3, default=None,
                    metavar=("LX", "LY", "LZ"),
                    help="shoebox dimensions; adds coherent early reflections to "
                         "every reverberant scene. The isotropic tail alone can "
                         "only blur the true peak, never create a competing one, "
                         "so this is the condition that tests whether the gated "
                         "tracker's win survives real reflection structure.")
    ap.add_argument("--joint", default=None,
                    help="a checkpoint from train_joint.py: its head AND its "
                         "separator replace --head/--sep, so the pair that was "
                         "trained together is also evaluated together.")
    ap.add_argument("--sep2", default=None,
                    help="a second separator, run on the SAME scenes so the two "
                         "can be compared paired. Comparing two separators across "
                         "two runs would repeat the mistake this tool just had to "
                         "retract -- the pairing is the whole statistical power.")
    ap.add_argument("--drr", type=float, nargs="+", default=None,
                    help="DRR values to draw from. Set it equal to the room run's "
                         "when measuring what the ROOM changed, or the comparison "
                         "confounds reflections with the condition mix.")
    ap.add_argument("--refl-order", type=int, default=2)
    ap.add_argument("--absorption", type=float, default=0.3)
    ap.add_argument("--classic-spec", default="bartlett",
                    choices=["bartlett", "music", "nbmusic"],
                    help="spectrum the classical arm reads. The synthetic margins "
                         "(H4/H5) were all measured against the Bartlett arm; on "
                         "real data the MUSIC arm flips the sign of the claim.")
    ap.add_argument("--classic-ksub", type=int, default=3,
                    help="signal-subspace rank for --classic-spec music, held at "
                         "the head's constant rather than the true count")
    ap.add_argument("--gate-deg", type=float, default=25.0,
                    help="gate for link_frames_gated; calibrate on val seeds")
    ap.add_argument("--dump", default=None,
                    help="write per-item values as JSON. Scenes are deterministic "
                         "from the seed, so two runs that differ in one setting "
                         "can then be compared PAIRED offline instead of by "
                         "subtracting medians -- the mistake this tool retracted.")
    ap.add_argument("--oracle-k", action="store_true",
                    help="hand the blind arms the TRUE source count. Run it "
                         "against the blind-k run to price the counter: the "
                         "delta is what counting costs, which is the number a "
                         "reviewer asks for when the counter is weak.")
    ap.add_argument("--calibrate-gate", action="store_true",
                    help="sweep --gate-deg on VAL seeds by angular error, nothing else")
    ap.add_argument("--calibrate-k", action="store_true",
                    help="sweep --k-thresh and report counting accuracy, nothing else")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.joint:
        ckj = torch.load(args.joint, map_location=device, weights_only=False)
        order = ckj["sep_args"]["order"]
        sep = TrajectorySeparator(order=order, hidden=ckj["sep_args"]["hidden"],
                                  film=ckj["sep_args"].get("film", False),
                                  ar=ckj["sep_args"].get("ar", False)).to(device)
        sep.load_state_dict(ckj["sep"]); sep.eval()
        head = TrajectoryHead(order=order,
                              hidden=ckj["head_args"]["hidden"],
                              spec_kind=ckj["head_args"].get("spec_kind", "bartlett"),
                              k_sub=ckj["head_args"].get("k_sub", 3)).to(device)
        head.load_state_dict(ckj["head"]); head.eval()
        cks = {"step": ckj["step"], "args": ckj["sep_args"]}
        ckh = {"step": ckj["step"], "args": ckj["head_args"]}
        return _run(args, device, sep, head, order, cks, ckh)
    cks = torch.load(args.sep, map_location=device, weights_only=False)
    order = cks["args"]["order"]
    sep = TrajectorySeparator(order=order, hidden=cks["args"]["hidden"]).to(device)
    sep.load_state_dict(cks["model"]); sep.eval()

    sep2 = None
    if args.sep2:
        ck2 = torch.load(args.sep2, map_location=device, weights_only=False)
        sep2 = TrajectorySeparator(order=ck2["args"]["order"],
                                   hidden=ck2["args"]["hidden"]).to(device)
        sep2.load_state_dict(ck2["model"]); sep2.eval()

    ckh = torch.load(args.head, map_location=device, weights_only=False)
    head = TrajectoryHead(order=order, hidden=ckh["args"]["hidden"],
                          spec_kind=ckh["args"].get("spec_kind", "bartlett"),
                          k_sub=ckh["args"].get("k_sub", 3)).to(device)
    head.load_state_dict(ckh["model"]); head.eval()
    return _run(args, device, sep, head, order, cks, ckh, sep2)


def _run(args, device, sep, head, order, cks, ckh, sep2=None):
    cond = dict(rho=(0.0,), drr_db=(None,)) if args.anechoic_only else {}
    if args.room is not None:
        cond.update(room=tuple(args.room), refl_order=args.refl_order,
                    absorption=args.absorption)
        cond.setdefault("drr_db", (10.0, 0.0))    # a room with no reverb is not a room
    if args.drr is not None:
        cond["drr_db"] = tuple(args.drr)
    ds = SceneDataset(args.n, order=order, dur=args.dur, seed0=args.seed0, **cond)

    names = ["oracle", "head", "classical"]
    if args.blind:
        names += ["head_blind", "classical_blind", "classical_track", "classical_gate"]
    if sep2 is not None:
        names += [f"{n}#2" for n in names]
    arms = {f"{src}+{m}": [] for src in names for m in ("model", "unit")}
    deg = {"head": [], "classical": []}
    deg_k = {"head": {}, "classical": {}}
    by_k = {src: {} for src in names}
    scene_of = []                      # sampling unit for the paired bootstrap
    sir = {src: [] for src in names}
    sasdr = {src: [] for src in names}      # one value per SCENE, not per source
    k_hits, k_conf = [], {}

    if args.calibrate_k:
        return calibrate_k(head, order, args, device)
    if args.calibrate_gate:
        return calibrate_gate(order, args)

    print(f"# Joint estimation: {os.path.basename(os.path.dirname(args.head))} head "
          f"+ {os.path.basename(os.path.dirname(args.sep))} separator\n")
    print(f"n={args.n} scenes, seed0={args.seed0}, order {order}, "
          f"{'anechoic rho=0' if args.anechoic_only else 'all conditions'}, "
          f"head step {ckh['step']}, separator step {cks['step']}.\n")

    for i in range(args.n):
        b = ds[i]
        k = int(b["k"])
        mix = b["mixture"].unsqueeze(0).to(device)
        dry = b["dry"].unsqueeze(0).to(device)
        valid = b["valid"].unsqueeze(0).to(device)
        az_o = b["az"].unsqueeze(0).to(device)
        el_o = b["el"].unsqueeze(0).to(device)
        n_ctrl = az_o.shape[-1]
        length = mix.shape[-1]

        with torch.no_grad():
            az_hf, el_hf, _ = head(mix)                     # frame rate
            n_fr = az_hf.shape[-1]
        # frame rate -> control rate, nearest
        idx = torch.linspace(0, n_fr - 1, n_ctrl, device=device).round().long()
        az_h, el_h = az_hf[..., idx], el_hf[..., idx]

        # The head is PIT-trained, so its slot j is not source j, while
        # si_sdr_loss charges y[j] against dry[j]. Without this the head arm is
        # scored against the wrong stems -- measured at 24 dB, i.e. larger than
        # every effect in the table, and invisible to the angular metric, which
        # is permutation-invariant. The classical arm already gets exactly this
        # treatment (assign_frames, oracle-assisted); permutation is declared an
        # oracle at this stage in the module docstring, so the arms now match.
        az_rf0, el_rf0 = resample_ref(az_o, el_o, n_fr)
        act0 = frame_activity(dry, valid, n_fr) & torch.isfinite(az_rf0) & torch.isfinite(el_rf0)
        perm = best_permutation(az_hf, el_hf, torch.nan_to_num(az_rf0),
                                torch.nan_to_num(el_rf0), act0)
        az_hf, el_hf = az_hf[:, perm], el_hf[:, perm]
        az_h, el_h = az_h[:, perm], el_h[:, perm]

        az_c, el_c = classical_trajectory(
            b["mixture"].numpy().T,          # (C,T) -> (T,C), what the DSP tools take
            _specs_for(ds, i), order, k, n_ctrl, args.dur, spec=args.classic_spec, k_sub=args.classic_ksub)
        az_c = torch.from_numpy(az_c).float().unsqueeze(0).to(device)
        el_c = torch.from_numpy(el_c).float().unsqueeze(0).to(device)
        pad = az_o.shape[1] - az_c.shape[1]
        if pad > 0:                       # pad source axis to k_max like the dataset
            az_c = torch.nn.functional.pad(az_c, (0, 0, 0, pad), value=float("nan"))
            el_c = torch.nn.functional.pad(el_c, (0, 0, 0, pad), value=float("nan"))

        conds = [("oracle", (az_o, el_o)), ("head", (az_h, el_h)),
                 ("classical", (az_c, el_c))]

        if args.blind:
            # source count, estimated from the head's own slots
            k_hat, reps = estimate_k(az_hf[0].cpu().numpy(), el_hf[0].cpu().numpy(),
                                     args.k_thresh)
            if args.oracle_k:
                k_hat, reps = k, list(range(k))
            k_hits.append(k_hat == k)
            k_conf[(k, k_hat)] = k_conf.get((k, k_hat), 0) + 1
            sel = torch.tensor(reps, device=device)
            conds.append(("head_blind", (az_h[:, sel], el_h[:, sel])))

            az_cb, el_cb = classical_trajectory(
                b["mixture"].numpy().T, _specs_for(ds, i), order, k_hat,
                n_ctrl, args.dur, blind=True, spec=args.classic_spec, k_sub=args.classic_ksub)
            conds.append(("classical_blind",
                          (torch.from_numpy(az_cb).float().unsqueeze(0).to(device),
                           torch.from_numpy(el_cb).float().unsqueeze(0).to(device))))

            az_ct, el_ct = classical_trajectory(
                b["mixture"].numpy().T, _specs_for(ds, i), order, k_hat,
                n_ctrl, args.dur, blind="track", gate=args.track_gate, spec=args.classic_spec, k_sub=args.classic_ksub)
            conds.append(("classical_track",
                          (torch.from_numpy(az_ct).float().unsqueeze(0).to(device),
                           torch.from_numpy(el_ct).float().unsqueeze(0).to(device))))

            az_cg, el_cg = classical_trajectory(
                b["mixture"].numpy().T, _specs_for(ds, i), order, k_hat,
                n_ctrl, args.dur, blind="gate", gate=args.gate_deg, spec=args.classic_spec, k_sub=args.classic_ksub)
            conds.append(("classical_gate",
                          (torch.from_numpy(az_cg).float().unsqueeze(0).to(device),
                           torch.from_numpy(el_cg).float().unsqueeze(0).to(device))))

        # angular error for every conditioning, not just two: the gated linker
        # beating the truth-assisted one is a claim that has to be attributable,
        # and "worse angles, better dB" vs "better angles" are different stories
        fr_idx = torch.linspace(0, n_ctrl - 1, n_fr, device=device).round().long()
        for name, (a, e) in conds:
            if name in ("oracle", "head"):
                continue
            az_rf2, el_rf2 = resample_ref(az_o, el_o, n_fr)
            act2 = (frame_activity(dry, valid, n_fr)
                    & torch.isfinite(az_rf2) & torch.isfinite(el_rf2))
            if not act2.any():
                continue
            af, ef = a[..., fr_idx], e[..., fr_idx]
            if af.shape[1] < act2.shape[1]:      # k_hat < k: pad so the match is defined
                pad = act2.shape[1] - af.shape[1]
                af = torch.nn.functional.pad(af, (0, 0, 0, pad), value=0.0)
                ef = torch.nn.functional.pad(ef, (0, 0, 0, pad), value=0.0)
            af, ef = af[:, :act2.shape[1]], ef[:, :act2.shape[1]]
            deg.setdefault(name, []).append(
                match_error(torch.nan_to_num(af), torch.nan_to_num(ef),
                            torch.nan_to_num(az_rf2), torch.nan_to_num(el_rf2), act2))

        scene_of.extend([i] * int(valid.sum().item()))

        if sep2 is not None:
            conds = conds + [(f"{n}#2", ae) for n, ae in conds]

        for name, (a, e) in conds:
            net = sep2 if name.endswith("#2") else sep
            for m, use in (("model", True), ("unit", False)):
                with torch.no_grad():
                    y = net.separate(mix, a, e, length=length, mask=use)
                    if name.replace("#2", "") in (
                            "head_blind", "classical_blind", "classical_track",
                            "classical_gate"):
                        # no oracle permutation and possibly the wrong count:
                        # the assignment is chosen to maximise the metric, and a
                        # source left without an estimate is charged do-nothing
                        v, pit_map = score_pit(y, dry, valid, mix[0, 0])
                    else:
                        _, per = si_sdr_loss(y, dry, valid)
                        v = per[valid > 0].cpu().numpy().tolist()
                        pit_map = {j: j for j in range(int(valid.sum().item()))}
                arms[f"{name}+{m}"].extend(v)
                if m == "model":
                    by_k[name].setdefault(k, []).extend(v)
                    # leakage, separately from distortion: a de-renderer that
                    # leaks puts the wrong sound in the wrong place
                    # one entry per (scene, true source) IN TRUE-SOURCE ORDER, and
                    # NaN when the count estimate left a source unmatched -- the
                    # arms have to stay index-aligned or the paired statistics
                    # below are comparing different sources to each other
                    refs = dry[0][valid[0] > 0]
                    with torch.no_grad():
                        # cardinality-aware: every output is in the sum, so a
                        # spurious source is charged its whole energy
                        sasdr[name].append(float(sa_sdr(y[0], refs)))
                        for src_i in range(refs.shape[0]):
                            out_i = pit_map.get(src_i)
                            if out_i is None or out_i >= y.shape[1]:
                                sir[name].append(float("nan")); continue
                            roll = torch.cat([refs[src_i:src_i + 1],
                                              refs[:src_i], refs[src_i + 1:]], 0)
                            sir[name].append(float(si_metrics(y[0, out_i], roll)[1]))

        # angular error, active frames only
        az_rf, el_rf = resample_ref(az_o, el_o, n_fr)
        act = frame_activity(dry, valid, n_fr) & torch.isfinite(az_rf) & torch.isfinite(el_rf)
        if act.any():
            az_rf, el_rf = torch.nan_to_num(az_rf), torch.nan_to_num(el_rf)
            eh = match_error(az_hf, el_hf, az_rf, el_rf, act)
            deg["head"].append(eh); deg_k["head"].setdefault(k, []).append(eh)
            az_cf = az_c[..., torch.linspace(0, n_ctrl - 1, n_fr, device=device).round().long()]
            el_cf = el_c[..., torch.linspace(0, n_ctrl - 1, n_fr, device=device).round().long()]
            ec = match_error(torch.nan_to_num(az_cf), torch.nan_to_num(el_cf),
                             az_rf, el_rf, act)
            deg["classical"].append(ec); deg_k["classical"].setdefault(k, []).append(ec)

    ks = sorted({k for d in by_k.values() for k in d})
    head_cols = " | ".join(f"k={k}" for k in ks)
    print(f"| conditioning | + model | + unit (classical readout) | {head_cols} |")
    print("|---|---|---|" + "---|" * len(ks))
    for src in names:
        lo, hi = iqr(arms[f"{src}+model"])
        cells = " | ".join(f"{med(by_k[src].get(k, [])):+.2f}" for k in ks)
        print(f"| {src} | **{med(arms[f'{src}+model']):+.2f}** [{lo:+.1f}, {hi:+.1f}] "
              f"| {med(arms[f'{src}+unit']):+.2f} | {cells} |")
    print()
    if args.blind and not args.oracle_k:
        print(count_report(k_hits, k_conf, args.k_thresh))
    print("median SA-SDR (cardinality-aware; over-counting is NOT free here): "
          + ", ".join(f"{n} {med(v):.1f}" for n, v in sasdr.items() if v) + " dB\n")
    print("median SI-SIR (leakage; SI-SDR cannot separate leaked from distorted): "
          + ", ".join(f"{n} {med(v):.1f}" for n, v in sir.items() if v) + " dB\n")
    print(f"\nmedian angular error (active frames): head **{med(deg['head']):.1f}deg**, "
          f"classical fine grid {med(deg['classical']):.1f}deg")
    # by k, because the dB gap at k=3 has to be attributable to something: if the
    # head's DIRECTIONS hold up at k=3 then its dB collapse is not a direction failure
    for src in ("head", "classical"):
        print(f"  {src}: " + ", ".join(
            f"k={k} {med(v):.1f}deg" for k, v in sorted(deg_k[src].items())))
    for src in names:
        if src in deg and src not in ("head", "classical"):
            print(f"  {src}: {med(deg[src]):.1f}deg")

    print("\n## Verdict\n")
    print("Paired per-scene deltas, median [95% bootstrap CI over scenes], with the\n"
          "SD of the per-scene difference -- the quantity that decides whether an\n"
          "effect this size is supportable at this n.\n")
    print("| comparison | delta dB | 95% CI | paired SD |")
    print("|---|---|---|---|")

    def row(label, a, b):
        m, lo, hi, sd = paired(arms[a], arms[b], scene_of)
        star = "**" if (np.isfinite(lo) and np.isfinite(hi) and lo * hi > 0) else ""
        print(f"| {label} | {star}{m:+.2f}{star} | [{lo:+.2f}, {hi:+.2f}] | {sd:.1f} |")

    row("head+model vs classical floor (classical+unit)", "head+model", "classical+unit")
    row("cost of estimating the trajectory (head - oracle)", "head+model", "oracle+model")
    row("head vs classical conditioning, same separator", "head+model", "classical+model")
    if args.blind:
        row("cost of dropping the permutation and count oracles",
            "head_blind+model", "head+model")
        row("blind system vs blind classical, nearest neighbour",
            "head_blind+model", "classical_blind+model")
        row("blind system vs constant-velocity tracking (a WEAKER competitor)",
            "head_blind+model", "classical_track+model")
        row("**blind system vs gated linking -- the strongest classical arm**",
            "head_blind+model", "classical_gate+model")
        row("gated linking vs the truth-assisted classical arm",
            "classical_gate+model", "classical+model")
    if args.blind:
        print("\nLeakage, paired the same way (SI-SIR; higher is cleaner):\n")
        print("| comparison | delta dB | 95% CI | paired SD |")
        print("|---|---|---|---|")
        for lab, a, b in (("head_blind vs gated linking", "head_blind", "classical_gate"),
                          ("head_blind vs oracle conditioning", "head_blind", "oracle")):
            m, lo, hi, sd = paired(sir[a], sir[b], scene_of)
            star = "**" if (np.isfinite(lo) and np.isfinite(hi) and lo * hi > 0) else ""
            print(f"| {lab} | {star}{m:+.2f}{star} | [{lo:+.2f}, {hi:+.2f}] | {sd:.1f} |")

    if sep2 is not None:
        print("\nSecond separator on the SAME scenes (positive = sep2 better):\n")
        print("| conditioning | delta dB | 95% CI | paired SD |")
        print("|---|---|---|---|")
        for n in [x for x in names if not x.endswith("#2")]:
            m, lo, hi, sd = paired(arms[f"{n}#2+model"], arms[f"{n}+model"], scene_of)
            star = "**" if (np.isfinite(lo) and np.isfinite(hi) and lo * hi > 0) else ""
            print(f"| {n} | {star}{m:+.2f}{star} | [{lo:+.2f}, {hi:+.2f}] | {sd:.1f} |")

    if args.dump:
        import json as _json
        with open(args.dump, "w") as fh:
            _json.dump({"arms": arms, "sir": sir, "sasdr": sasdr,
                        "scene_of": scene_of, "args": vars(args)}, fh)
        print(f"\nper-item values written to {args.dump}")

    print("\nBold delta = CI excludes zero. A delta whose CI straddles zero is a tie, "
          "however large it looks.")


def calibrate_gate(order, args):
    """Pick the gate on VAL seeds, by angular error -- no separator, no test seeds.

    Angular error rather than dB because the linker's whole job is which peak
    belongs to which track; if it cannot get the directions onto the right tracks
    the separator cannot fix it, and the sweep costs a GPU-free minute instead of
    an hour.
    """
    cond = dict(rho=(0.0,), drr_db=(None,)) if args.anechoic_only else {}
    ds = SceneDataset(args.n, order=order, dur=args.dur, seed0=10 ** 7, **cond)
    gates = (10, 15, 20, 25, 30, 45, 60, 180)
    rows = {g: [] for g in gates}
    rows["nn"] = []
    for i in range(args.n):
        b = ds[i]
        specs = _specs_for(ds, i)
        t, az, el = estimate_beamform(b["mixture"].numpy().T, SR, order, int(b["k"]))
        a, e = link_frames_blind(az, el)
        rows["nn"].append(linked_error_deg(a, e, t, specs))
        for g in gates:
            a, e = link_frames_gated(az, el, gate_deg=g)
            rows[g].append(linked_error_deg(a, e, t, specs))
    print(f"# link_frames_gated calibration on val seeds (1e7), n={args.n}\n")
    print("| gate | median linked angular error |")
    print("|---|---|")
    print(f"| nearest neighbour (no gate) | {med(rows['nn']):.1f}deg |")
    for g in gates:
        print(f"| {g} deg | {med(rows[g]):.1f}deg |")
    return 0


def calibrate_k(head, order, args, device):
    """Pick the slot-merge threshold on VAL seeds, so the test seeds stay unseen."""
    cond = dict(rho=(0.0,), drr_db=(None,)) if args.anechoic_only else {}
    ds = SceneDataset(args.n, order=order, dur=args.dur, seed0=10 ** 7, **cond)
    truth, fields = [], []
    for i in range(args.n):
        b = ds[i]
        with torch.no_grad():
            az_hf, el_hf, _ = head(b["mixture"].unsqueeze(0).to(device))
        truth.append(int(b["k"]))
        fields.append((az_hf[0].cpu().numpy(), el_hf[0].cpu().numpy()))
    print(f"# estimate_k calibration on val seeds (1e7), n={args.n}\n")
    print("| merge threshold | correct |")
    print("|---|---|")
    for th in (5, 10, 15, 20, 25, 30, 40, 60):
        hits = [estimate_k(a, e, th)[0] == kk for kk, (a, e) in zip(truth, fields)]
        print(f"| {th} deg | {100.0 * np.mean(hits):.0f}% |")
    return 0


def _specs_for(ds, i):
    """Rebuild the scene's SourceSpec list -- the dataset is deterministic from index."""
    import numpy as np
    from data.synth import SourceSpec, random_walk_trajectory, structured_stems
    seed = ds.seed0 + int(i)
    k, rho, _ = ds._draw(seed)
    n_ctrl = int(round(ds.dur * CTRL)) + 1
    n = int(round((n_ctrl - 1) / CTRL * ds.sr)) + 1
    stems = structured_stems(k, n, rho, np.random.default_rng(seed * 977), ds.sr)
    specs = []
    for j in range(k):
        rng = np.random.default_rng(seed * 100 + j)
        t, az, el, dist = random_walk_trajectory(ds.dur, CTRL, rng)
        specs.append(SourceSpec(dry=stems[j], az_deg=az, el_deg=el, dist=dist,
                                t_ctrl=t, label=f"s{j}"))
    return specs


if __name__ == "__main__":
    raise SystemExit(main())
