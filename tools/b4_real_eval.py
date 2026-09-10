#!/usr/bin/env python
"""B4' -- the system, measured on real recordings.

Everything so far is synthetic. This runs the same arms on AMBISONIC-DML.

Three facts from B1-B4 shape the construction, and none of them were assumed:

  * each real FILE holds ONE source (`dry` and `hoa` correlate ~1.0), so a k=2/3
    mixture has to be built by summing files. What the files ARE was established
    later and changes how that sum should be read: `annotations.xlsx` says the
    corpus is two multitrack MUSICAL PIECES (DIALOGUE, 110 tracks: Kick, Snare,
    Bell Pattern, Piano...), each track rendered separately along its own
    trajectory. So `--mixing session` rebuilds the piece at a real instant using
    the inverted sync logs (`b6_session_index.py`) and the co-occurrence is the
    composer's; `--mixing offset` is the older draw, where it is ours.
  * the files carry a per-channel gain that is neither SN3D nor N3D
    (`B4_HOA_CALIBRATION.md`). Each scene is divided by its own fitted gain
    before summing, which is what makes the sum a coherent AmbiX scene.
  * the movement CSVs do not describe the audio (`B2_CAPTURE_CHECK.md`), so the
    reference direction is read from each source's ISOLATED render instead --
    before mixing, never from the mixture being scored. That reading is the one
    validated at R^2~1.00 over all 36 channels, with a shuffle control.

    python3 tools/b4_real_eval.py --joint runs/joint_allcond2/last.pt --n 80
    python3 tools/b4_real_eval.py --mixing session --levels authored --side test
"""
from __future__ import annotations

import argparse
import json
import dataclasses
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
from scipy.optimize import linear_sum_assignment
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.separator import TrajectorySeparator, sa_sdr, si_metrics  # noqa: E402
from spatial.closed_loop import refine_once  # noqa: E402
from spatial.conventions import angular_error_deg  # noqa: E402
from spatial.doa import (steered_power_peaks, music_peaks, apml_peaks,  # noqa: E402
                        narrowband_music_peaks, dpd_music_peaks,
                        narrowband_music_peaks_scored)
from spatial.tracking import (link_frames_gated, link_frames_soft,  # noqa: E402
                              link_frames_soft_kernel, link_frames_soft_fb,
                              link_frames_pda,
                              link_frames_soft_adapt, link_frames_soft_global,
                              link_frames_soft_bd, link_frames_soft_rts)
from analyse_joint_traj import boot, load_head  # noqa: E402
from b4_calibrate_hoa import frame_directions  # noqa: E402
from spatial.degrade import degrade_hoa, parse_degrade  # noqa: E402
from eval_joint import estimate_k  # noqa: E402
from count_k import features  # noqa: E402

SPLIT = "data/splits/dml_pairs.json"
CALIB = "runs/b4_calibration_all.json"
SR = 16000                      # what the models were trained at
DUR = 4.0
CLASSIC_GATE_DEG = 20.0         # the val-tuned gate of the synthetic `classical_gate`
CTRL_FPS = 50.0                 # control-rate grid for the reference trajectory
# N3: checkpoint of the learned association scorer (--classic-tracker softlearn).
# Set from --assoc-ckpt in main(); read only by the `softlearn` branch.
SOFTLEARN_CKPT = "runs/assoc_scorer/last.pt"


_GAIN_FALLBACK = None


def calib_rows(group="dialogue", path=None):
    """Calibration rows of ONE group. Scene ids repeat across groups (dialogue 5
    and expedition 5 both exist), so a dict keyed by id alone silently hands one
    scene the other's fitted gains -- that happened to dialogue 5 (a test scene)
    in every run before 2026-08-31 (NUMBERS X41: 9/160 headline windows, X1
    unchanged to 0.01 dB). Files written before the fix carry no `group`; for
    them the first row per id wins, which is the dialogue row (kept order)."""
    rows = json.load(open(path or CALIB))["rows"]
    if all("group" in r for r in rows):
        return [r for r in rows if r["group"] == group]
    seen, out = set(), []
    for r in rows:
        if r["id"] not in seen:
            seen.add(r["id"]); out.append(r)
    return out


def gain_fallback():
    """Cross-scene median gain per channel, used where a scene cannot identify one.

    26 of 91 scenes are strictly HORIZONTAL (the source sits at elevation 0 for
    the whole scene: the Z channel is identically zero, verified). Every channel
    whose spherical harmonic is odd in z -- ACN 2, 5, 7, 10, 12, 14, ... -- is
    then identically zero too, so its gain is unidentifiable and the fit returns
    NaN. Those NaNs propagated into the restored HOA and the finite-check dropped
    the whole scene, silently: the evaluation printed "89 scenes usable" and used
    about 65. The channel content is zero, so ANY finite gain is correct there;
    the cross-scene median is the least arbitrary finite choice.
    """
    global _GAIN_FALLBACK
    if _GAIN_FALLBACK is None:
        g = np.array([r["g"] for r in json.load(open(CALIB))["rows"]], float)
        _GAIN_FALLBACK = np.nanmedian(g, axis=0)
    return _GAIN_FALLBACK


def restore_gain(h, gains):
    """Divide out this scene's fitted per-channel gain -> SN3D."""
    g = np.asarray(gains, float).copy()
    fb = gain_fallback()
    bad = ~np.isfinite(g) | (g == 0)
    g[bad] = np.where(np.isfinite(fb[bad]) & (fb[bad] != 0), fb[bad], 1.0)
    return h / g[None, :]


def load_scene(rec, gains, seconds, offset_s):
    """One real source: SN3D-restored HOA at 16 kHz, its lag-aligned dry, and the
    direction read from the isolated render. Returns None if it cannot be used."""
    info = sf.info(rec["hoa"])
    start = int(offset_s * info.samplerate)
    n = int(seconds * info.samplerate)
    if info.frames < start + n:
        return None
    h, sr = sf.read(rec["hoa"], start=start, frames=n, always_2d=True)
    if h.shape[1] != 36:
        return None

    # The scene-level lag from B3 does NOT hold inside a scene: measured at an
    # arbitrary offset it is off by 400-490 ms, and by a different amount per
    # scene. The sync logs removed sections from both files, so the alignment is
    # piecewise, not a constant. Align THIS window locally: read a wide dry chunk
    # around the expected position and cross-correlate against W.
    lag = int(rec["lag"])
    guard = int(1.5 * sr)
    d_start = max(0, start - lag - guard)
    d_all, _ = sf.read(rec["dry"], start=d_start, frames=n + 2 * guard, always_2d=True)
    if len(d_all) < n + guard:
        return None
    d_all = d_all.mean(axis=1)                  # stereo -> mono, the B2 policy
    w = h[:, 0] - h[:, 0].mean()
    ref = d_all - d_all.mean()
    L = len(ref)
    A = np.fft.rfft(ref, 2 * L)
    B = np.fft.rfft(np.pad(w, (0, L - len(w))), 2 * L)
    cc = np.fft.irfft(A * np.conj(B))[:L]
    shift = int(np.argmax(cc))                  # where in d_all this window starts
    peak = float(cc[shift] / (np.linalg.norm(ref) * np.linalg.norm(w) + 1e-20))
    if shift + n > len(d_all) or peak < 0.3:    # unalignable window: drop it
        return None
    d = d_all[shift:shift + n]

    # direction from the ISOLATED render, before any mixing
    hop = int(sr / CTRL_FPS)
    az, el, amp = frame_directions(h, sr, hop)
    if np.isfinite(az).sum() < 10:
        return None

    h = restore_gain(h, gains)                  # -> SN3D, per this scene's fit

    # a window where a source is silent has no separation task in it, and its
    # all-zero reference makes the SI-SIR Gram matrix singular
    if float(np.sqrt(np.mean(d ** 2))) < 1e-5 or float(np.sqrt(np.mean(h[:, 0] ** 2))) < 1e-6:
        return None

    up, down = SR, sr
    h16 = resample_poly(h, up, down, axis=0)
    d16 = resample_poly(d, up, down)
    if not (np.isfinite(h16).all() and np.isfinite(d16).all()):
        return None                             # a NaN here poisons every metric
    return {"hoa": h16, "dry": d16, "align": peak,
            "az": np.degrees(np.nan_to_num(az, nan=0.0)),
            "el": np.degrees(np.nan_to_num(el, nan=0.0)),
            "amp": amp, "id": rec["id"]}


def classic_tracks(mix, k, order, n_ctrl, tracker="cv", spec="bartlett", k_sub=3,
                   soft_gate_deg=CLASSIC_GATE_DEG, hard_gate_deg=CLASSIC_GATE_DEG,
                   deflate=False, cone_deg=30.0, dpd_thresh=3.0, dpd_soft=False,
                   max_move_deg=15.0, ctx_mult=1, deflate_pick=False,
                   band_weight=False, global_lam=1.0, rts_qr=1.0,
                   pda_q=1.0, pda_r=5.0, pda_gate=0.99, pda_clutter=1e-3,
                   pda_pd=0.95):
    """The classical arm, made conditionable.

    `steered_power_peaks` returns k peaks per frame with NO track identity -- the
    two peaks trade places between adjacent frames (verified on a real mixture),
    so feeding them to the separator as-is conditions each output on a direction
    that jumps between sources. Two repairs, both stated rather than tuned:

      * link frames by minimum total angular movement (Hungarian on the k x k
        cost between the previous frame's directions and this frame's peaks),
      * silent frames come back NaN by design; carry the nearest valid frame's
        direction across them. The separator cannot be conditioned on NaN, and a
        NaN there is what made this arm unreportable in the first pass.

    Returns (az, el) of shape (k, n_ctrl) in degrees, and the filled fraction.
    """
    if tracker in ("softlearn", "softlearnglobal") and spec == "nbmusic":
        # N3: the same narrowband-MUSIC front end, the same hard Hungarian
        # assignment, and a 161-parameter learned scorer in place of the fixed
        # Cauchy update weight. Kept in its own module (tools/softlearn_arm.py)
        # so that no frozen arm's code path is touched by this leg.
        # `softlearnglobal` follows it with the N5 offline global robust fit
        # (--global-lam), stacking the learned causal weight with the offline
        # re-fit to ask whether the two legs repair different errors.
        from softlearn_arm import softlearn_tracks
        return softlearn_tracks(mix, k, order, n_ctrl, SR, DUR, k_sub=k_sub,
                                cone_deg=cone_deg, gate_deg=soft_gate_deg,
                                ckpt=SOFTLEARN_CKPT,
                                global_lam=(global_lam
                                            if tracker == "softlearnglobal"
                                            else None))
    # The spectrum the classical arm reads. Bartlett is what every earlier
    # number in this project used; 'music' gives this arm the SAME evidence
    # upgrade the head got, which is the only comparison that isolates the head.
    if spec == "dpd":
        t, az, el = dpd_music_peaks(mix, SR, order, k, cone_deg=cone_deg,
                                    thresh=dpd_thresh, soft=dpd_soft)
    elif spec == "apml":
        # the ESCALATION path: same band covariances, same MUSIC initialisation,
        # then joint alternating-projection ML refinement. Only ever called on
        # windows the gate flagged, so its cost is paid where the cheap read is
        # unsure rather than everywhere.
        t, az, el, _mv = apml_peaks(mix, SR, order, k, k_sub=k_sub,
                                    cone_deg=cone_deg, max_move_deg=max_move_deg,
                                    ctx_mult=ctx_mult,
                                    deflate_pick=deflate_pick,
                                    band_weight=band_weight)
    elif spec == "nbmusic":
        t, az, el = narrowband_music_peaks(mix, SR, order, k, k_sub=k_sub,
                                           cone_deg=cone_deg)
    elif spec == "music":
        t, az, el = music_peaks(mix, SR, order, k, k_sub=k_sub, deflate=deflate,
                                cone_deg=cone_deg)
    else:
        t, az, el = steered_power_peaks(mix, SR, order, k, cone_deg=cone_deg)
    if len(t) == 0:
        return None
    az, el = az.copy(), el.copy()
    if tracker == "gate":  # hard_gate_deg widens the refusal; see --hard-gate
        # The arm that wins on synthetic (`classical_gate`): the same linker plus
        # a refusal -- a peak further than gate_deg from the track is not believed
        # and the track holds. A method claim has to beat the STRONGEST classical
        # arm, and until now the real evaluation only ran the ungated one.
        az, el = link_frames_gated(az, el, gate_deg=hard_gate_deg)
    elif tracker == "softrts":
        # M1: the classical offline baseline a tracking reviewer asks for -- the
        # causal soft linker followed by a Rauch-Tung-Striebel fixed-interval
        # smoother on a constant-velocity model (Cartesian state on the sphere).
        # Additive; the shipped arms are untouched.
        az, el = link_frames_soft_rts(az, el, gate_deg=soft_gate_deg, qr=rts_qr)
    elif tracker == "softfb":
        # the offline smoother: the reviewer question "why causal?" answered by
        # measurement rather than by argument.
        az, el = link_frames_soft_fb(az, el, gate_deg=soft_gate_deg)
    elif tracker in ("softgauss", "softpda", "softjpda", "softhuber", "softgm",
                     "softconst"):
        # the two ablation siblings of the shipped soft linker: a different
        # robust weight at the same scale, and a PDA-shaped update in which
        # every peak contributes. Both answer reviewer questions about the
        # kernel and about Bar-Shalom, and neither is a policy knob.
        az, el = link_frames_soft_kernel(
            az, el, gate_deg=soft_gate_deg,
            kernel={"softgauss": "gauss", "softpda": "pda",
                    "softjpda": "jpda", "softhuber": "huber",
                    "softgm": "gm", "softconst": "const"}[tracker])
    elif tracker in ("truepda", "truejpda"):
        # H: textbook PDA (Bar-Shalom & Tse 1975) and JPDA (Fortmann,
        # Bar-Shalom & Scheffe 1983) -- the real filters, with the Kalman
        # state, innovation covariance, chi-square gate, Poisson clutter
        # density and p_D the "-shaped" arms lack. Association baselines only:
        # k is given and tracks neither die nor are born, exactly as the shaped
        # arms, so counting is not part of this comparison.
        az, el = link_frames_pda(az, el,
                                 mode=("jpda" if tracker == "truejpda" else "pda"),
                                 q=pda_q, r_deg=pda_r, p_gate=pda_gate,
                                 clutter=pda_clutter, p_D=pda_pd)
    elif tracker == "softadapt":
        # N4: the same soft update with the Cauchy scale c estimated online per
        # track from a running MAD of its own residuals, instead of inherited
        # from the hard gate. Additive; the shipped `soft` path is untouched.
        az, el = link_frames_soft_adapt(az, el, gate_deg=soft_gate_deg)
    elif tracker in ("softglobal", "softglobaladapt", "softglobalquad"):
        # N5: offline global robust fit of the whole window (Cauchy data term +
        # quadratic smoothness, IRLS, tridiagonal solve per track), seeded and
        # re-assigned from the existing forward soft pass.
        az, el = link_frames_soft_global(
            az, el, gate_deg=soft_gate_deg, lam=global_lam,
            adaptive=(tracker == "softglobaladapt"),
            robust=(tracker != "softglobalquad"))
    elif tracker == "soft":
        # the fourth tracker lever: the same gate, spent as a cost. Only ever
        # selected for the ESCALATION arm (--escalate-tracker soft), so the
        # shipped arm both arms are paired against is untouched.
        az, el = link_frames_soft(az, el, gate_deg=soft_gate_deg)
    prev, prev2 = None, None
    for f in range(len(t)) if tracker != "gate" else ():
        if not np.isfinite(az[f]).all():
            continue
        if prev is not None:
            if tracker == "cv" and prev2 is not None:
                # constant-velocity prediction instead of last-position. A
                # nearest-neighbour linker mis-assigns exactly when two sources
                # cross, which is when they are closest and the assignment
                # matters most; extrapolating one step carries the crossing.
                # Predict on the unit sphere, then read the angles back.
                p1 = _unit(prev[0], prev[1])
                p0 = _unit(prev2[0], prev2[1])
                pred = 2 * p1 - p0
                pred = pred / (np.linalg.norm(pred, axis=-1, keepdims=True) + 1e-12)
                pa = np.degrees(np.arctan2(pred[:, 1], pred[:, 0]))
                pe = np.degrees(np.arcsin(np.clip(pred[:, 2], -1, 1)))
            else:
                pa, pe = prev[0], prev[1]
            cost = np.array([[angular_error_deg(pa[i], pe[i], az[f, j], el[f, j])
                              for j in range(k)] for i in range(k)])
            r, c = linear_sum_assignment(np.nan_to_num(cost, nan=180.0))
            order_idx = np.empty(k, int)
            order_idx[r] = c
            az[f], el[f] = az[f][order_idx], el[f][order_idx]
        prev2, prev = prev, (az[f], el[f])

    good = np.isfinite(az).all(axis=1)
    filled = 1.0 - float(good.mean())
    if good.sum() == 0:
        return None
    idx = np.where(good)[0]
    near = idx[np.argmin(np.abs(np.arange(len(t))[:, None] - idx[None, :]), axis=1)]
    az, el = az[near], el[near]                      # nearest valid frame, per frame

    # frame times -> the control grid the separator is conditioned on
    tc = np.linspace(0.0, DUR, n_ctrl)
    az_c = np.stack([np.interp(tc, t, az[:, j]) for j in range(k)])
    el_c = np.stack([np.interp(tc, t, el[:, j]) for j in range(k)])
    return az_c, el_c, filled


def classic_tracks_softbd(mix, order, n_ctrl, spec="nbmusic", k_sub=3,
                          cone_deg=30.0, soft_gate_deg=CLASSIC_GATE_DEG,
                          k_max=3, lam=0.3, birth_score=1.6, birth_frames=3,
                          e_floor=0.25, death_frames=8, e_keep=0.35,
                          birth_coh=0.0, birth_flat=1.0):
    """The classical arm with the SOURCE COUNT estimated by the linker (N1).

    A separate builder rather than a branch inside `classic_tracks`, because
    everything downstream of the peak picker differs: the front end is asked for
    `k_max` peaks whatever k is, the linker returns a variable number of tracks,
    and the re-ordering pass `classic_tracks` runs afterwards assumes a fixed k.
    `classic_tracks` is untouched, so every shipped arm keeps its numbers.

    Returns (az_c, el_c, filled), k_hat, info -- or None if the window has no
    usable frame.
    """
    if spec != "nbmusic":
        raise SystemExit("--classic-tracker softbd needs --classic-spec nbmusic")
    t, az, el, sc, coh = narrowband_music_peaks_scored(
        mix, SR, order, k_max, k_sub=k_sub, cone_deg=cone_deg, return_coh=True)
    if len(t) == 0:
        return None
    az, el, info = link_frames_soft_bd(
        az, el, sc, gate_deg=soft_gate_deg, k_max=k_max, lam=lam,
        birth_score=birth_score, birth_frames=birth_frames, e_floor=e_floor,
        death_frames=death_frames, e_keep=e_keep, coh=coh, birth_coh=birth_coh,
        birth_flat=birth_flat)
    k_hat = int(info["k_hat"])
    good = np.isfinite(az).all(axis=1)
    filled = 1.0 - float(good.mean())
    if good.sum() == 0:
        return None
    idx = np.where(good)[0]
    near = idx[np.argmin(np.abs(np.arange(len(t))[:, None] - idx[None, :]), axis=1)]
    az, el = az[near], el[near]
    tc = np.linspace(0.0, DUR, n_ctrl)
    az_c = np.stack([np.interp(tc, t, az[:, j]) for j in range(k_hat)])
    el_c = np.stack([np.interp(tc, t, el[:, j]) for j in range(k_hat)])
    return (az_c, el_c, filled), k_hat, info


def arm_quality(y, mix_t):
    """A TRUTH-FREE read of how well one arm separated -- no references anywhere.

    The escalation measurement showed AP-ML is a high-variance lever: on the
    escalated windows the mean gain is large and the median is slightly negative,
    i.e. it wins a few windows enormously and loses many by a little. That shape
    asks for an accept/reject test rather than unconditional acceptance -- but the
    test has to cost no truth or it is an oracle in a hat.

    Two statistics, both computed from the separator's own outputs:
      * `xtalk`  -- median |correlation| between output stems. A trajectory that
        points two slots at one source leaves the outputs correlated.
      * `keep`   -- output energy retained relative to the omni input. A masking
        separator conditioned on a wrong direction throws energy away.
    """
    z = y[0]
    z = z - z.mean(dim=-1, keepdim=True)
    nrm = z.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    c = (z / nrm) @ (z / nrm).transpose(0, 1)
    k = z.shape[0]
    off = [abs(float(c[i, j])) for i in range(k) for j in range(i + 1, k)]
    e_in = float((mix_t[0, 0] ** 2).sum()) + 1e-20
    return {"xtalk": float(np.median(off)) if off else 0.0,
            "keep": float((y[0] ** 2).sum()) / e_in}


def score_arm(y, dry_t, k):
    """Permutation-invariant SI-SDR / SA-SDR for one arm's output.

    Factored out when the escalation arm was added, so a new arm cannot be
    scored by a near-copy that drifts from the one the headline uses. Same
    convention as the synthetic evaluation: best assignment of estimates to
    sources, chosen once per window.
    """
    best = None
    for perm in _assignments(y.shape[1], k):
        vals = []
        for j in range(k):
            # si_metrics scores refs[0] as the target, so put source j first
            order = [j] + [c for c in range(k) if c != j]
            vals.append(si_metrics(y[0, perm[j]], dry_t[0][order])[0].item())
        sd = float(np.mean(vals))
        if best is None or sd > best[0]:
            best = (sd, perm)
    sd, perm = best
    return {"si_sdr": sd, "sa_sdr": float(sa_sdr(y[:, list(perm)], dry_t).item())}


def score_arm_strict(y, dry_t, k):
    """SI-SDR with NO FREE OUTPUT: every estimate must answer for itself.

    `score_arm` chooses the best assignment of estimates to references
    (`_assignments`, non-injective so an under-count is charged), and with more
    estimates than references the surplus ones are simply never chosen -- they
    cost nothing at all. That is the right convention for the paper's known-k
    and under-counting arms, where it never bites, and the wrong one for an arm
    that OVER-counts: a tracker could emit a spurious third stem for free and be
    scored on its best two.

    Here every output is assigned to some reference (surjective onto the
    outputs, so nothing is discarded), outputs that land on the same reference
    are SUMMED, and the resulting k signals are scored permutation-invariantly.
    An extra stem that is a duplicate of a real source therefore has to add
    coherently to it, and an extra stem that is a reflection or a smear is added
    as noise to whichever source it least damages. When k_out <= k_ref this is
    the same optimisation as `score_arm` restricted to using every output, so
    the two agree wherever no output was free to begin with.
    """
    from itertools import product
    k_out = y.shape[1]
    if k_out < k:
        # Fewer outputs than sources: there is no surplus output to be free, and
        # forcing a one-to-one map would leave a reference with silence, which is
        # a different (and much harsher) charge than the shipped metric makes.
        # An under-count is already charged by `score_arm`, so use it unchanged.
        return {"si_sdr": score_arm(y, dry_t, k)["si_sdr"]}
    best = None
    for amap in product(range(k), repeat=k_out):        # output -> reference
        if len(set(amap)) < k:
            continue                                    # leaves a reference unserved
        z = torch.stack([sum(y[0, o] for o in range(k_out) if amap[o] == r)
                         if any(amap[o] == r for o in range(k_out))
                         else torch.zeros_like(y[0, 0]) for r in range(k)])
        vals = []
        for j in range(k):
            order = [j] + [c for c in range(k) if c != j]
            vals.append(si_metrics(z[j], dry_t[0][order])[0].item())
        sd = float(np.mean(vals))
        if best is None or sd > best:
            best = sd
    return {"si_sdr": float(best) if best is not None else float("nan")}


def frame_hungarian_deg(az_a, el_a, az_b, el_b):
    """Median over frames of the Hungarian-matched angular error, in degrees.

    The convention of `baseline_sweep.py`: ordering is free to the estimator.
    Both learned and classical arms are scored with THIS function, because the
    first pass scored the head slot-by-slot against source-by-source -- an
    unmatched comparison against a PIT-trained head, which charges it for a
    label ambiguity the classical arm was never charged for.
    """
    ka, n = az_a.shape
    kb = az_b.shape[0]
    errs = []
    for f in range(n):
        # rectangular when the count is estimated: score the pairs that exist and
        # report the count error separately, rather than folding a missing source
        # into an angle. Angle is not the yardstick for counting -- see §7.
        cost = np.array([[angular_error_deg(az_a[i, f], el_a[i, f],
                                            az_b[j, f], el_b[j, f])
                          for j in range(kb)] for i in range(ka)])
        r, c = linear_sum_assignment(np.nan_to_num(cost, nan=180.0))
        errs.append(float(cost[r, c].mean()))
    return float(np.nanmedian(errs))


def scene_perm_deg(az_a, el_a, az_b, el_b):
    """Same, but ONE assignment for the whole window (`train_traj.best_permutation`).

    Stricter than the per-frame version and the right one for a tracker: slots
    are supposed to carry identity across time. The gap between the two numbers
    IS the track-consistency the separator needs.
    """
    ka, kb = az_a.shape[0], az_b.shape[0]
    m = min(ka, kb)
    cost = np.array([[float(np.nanmedian(angular_error_deg(
        az_a[i], el_a[i], az_b[j], el_b[j]))) for j in range(kb)]
        for i in range(ka)])
    r, c = linear_sum_assignment(np.nan_to_num(cost, nan=180.0))
    return float(np.nanmedian(cost[r, c])) if m else float("nan")


def select_slots(az_hf, el_hf, k, thresh_deg=20.0):
    """Which k of the head's k_max slots to condition on -- chosen BLIND.

    The head always emits k_max slots and the spare ones duplicate a source
    rather than going quiet (`eval_joint.estimate_k`). The first pass took slots
    0..k-1, which is neither the synthetic convention nor defensible: slot order
    means nothing in a PIT-trained head. Cluster the slots by their own mutual
    distance and keep one representative per cluster; if the clustering finds
    fewer than k, fill with the slots furthest from those already taken. Nothing
    here looks at the reference.
    """
    _, reps = estimate_k(az_hf, el_hf, thresh_deg)
    reps = list(reps)
    if len(reps) > k:
        keep = [reps[0]]
        while len(keep) < k:
            far = max((s for s in reps if s not in keep),
                      key=lambda s: min(float(np.nanmedian(angular_error_deg(
                          az_hf[s], el_hf[s], az_hf[t], el_hf[t]))) for t in keep))
            keep.append(far)
        reps = keep
    while len(reps) < k:
        rest = [s for s in range(az_hf.shape[0]) if s not in reps]
        far = max(rest, key=lambda s: min(float(np.nanmedian(angular_error_deg(
            az_hf[s], el_hf[s], az_hf[t], el_hf[t]))) for t in reps))
        reps.append(far)
    return sorted(reps)


def _unit(az_deg, el_deg):
    a, e = np.radians(az_deg), np.radians(el_deg)
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)


def to_ctrl(x, n_ctrl):
    idx = np.round(np.linspace(0, len(x) - 1, n_ctrl)).astype(int)
    return np.asarray(x)[idx]


def draw_offset_in_span(rec, rng, dur):
    """Uniform window start inside span_s minus exclude_s (F recovered pairs).

    Returns None when no 4 s window fits. Records without span_s never reach
    this function -- they keep the shared uniform(5, 25) draw, so the default
    pool's rng stream is byte-identical to what it was before --pairs-file."""
    lo, hi = rec["span_s"]
    runs, cur = [], float(lo)
    for a, b in sorted(rec.get("exclude_s") or []):
        if a - cur >= dur:
            runs.append((cur, a - dur))
        cur = max(cur, float(b))
    if hi - cur >= dur:
        runs.append((cur, hi - dur))
    if not runs:
        return None
    w = np.array([b - a for a, b in runs], float)
    if w.sum() <= 0:
        a, b = runs[int(rng.integers(len(runs)))]
        return float(a)
    a, b = runs[int(rng.choice(len(runs), p=w / w.sum()))]
    return float(rng.uniform(a, b)) if b > a else float(a)


def draw_session(index, pool, k, dur, rng, tries=200):
    """A window of the PIECE: k tracks that were genuinely playing together.

    The corpus is one multitrack piece per group, and `b6_session_index` inverts
    the sync logs into session time. Drawing a session instant and asking which
    tracks cover it makes the co-occurrence the composer's rather than ours --
    the thing the offset-mode draw could not claim. Returns (ids, offsets, t) in
    file seconds, or None.
    """
    span = index["session_span"]
    for _ in range(tries):
        t = float(rng.uniform(0.0, max(1.0, span - dur)))
        act = {}
        for sid in pool:
            segs = index["tracks"].get(str(sid))
            if segs is None:
                continue
            for s, e, off in segs["segs"]:
                if s <= t and t + dur <= e:
                    act[sid] = off + (t - s)
                    break
        if len(act) >= k:
            ids = list(rng.choice(sorted(act), size=k, replace=False))
            return [int(i) for i in ids], [act[int(i)] for i in ids], t
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint", default="runs/joint_both/last.pt")
    # (--baseline-sep / --baseline-head were declared here and never read: both
    # the separator and the head come from --joint. Deleted 2026-08-25 rather
    # than left to look like working knobs -- the --blind-k bug was exactly this
    # failure mode, a flag that parsed and then controlled nothing.)
    ap.add_argument("--n", type=int, default=40, help="mixtures to build")
    ap.add_argument("--k", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="runs/b4_real_eval.json")
    ap.add_argument("--classic-tracker", default="cv",
                    choices=["nn", "cv", "gate", "soft", "softgauss", "softpda",
                             "softjpda", "softhuber", "softgm", "softconst",
                             "softfb", "softrts",
                             "truepda", "truejpda",
                             "softadapt", "softglobal",
                             "softglobaladapt", "softglobalquad", "softbd",
                             "softlearn", "softlearnglobal"],
                    help="how the classical peaks are linked into tracks. 'nn' is "
                         "nearest-neighbour to the last position; 'cv' extrapolates "
                         "a constant-velocity step first, which is what a crossing "
                         "needs. The classical arm should not lose on our linker.")
    # N1 soft-existence thresholds. The linker COUNTS under --classic-tracker
    # softbd, so k_use is its own k_hat and is charged like --blind-k; these are
    # the birth/death knobs that recursion needs, calibrated on val only.
    # defaults = the synthetic val-seed calibration (tools/nov_softbd_calib.py,
    # 89.6% k-hat on 96 SceneDataset scenes from seed 1e7 vs a 55.2% majority);
    # no real val window was used to pick them.
    ap.add_argument("--softbd-kmax", type=int, default=3)
    ap.add_argument("--softbd-lam", type=float, default=0.3)
    ap.add_argument("--softbd-birth-score", type=float, default=2.6)
    ap.add_argument("--softbd-birth-frames", type=int, default=25)
    ap.add_argument("--softbd-e-floor", type=float, default=0.25)
    ap.add_argument("--softbd-death-frames", type=int, default=8)
    ap.add_argument("--softbd-e-keep", type=float, default=0.5)
    ap.add_argument("--softbd-birth-coh", type=float, default=0.0,
                    help="single-plane-wave test at the BIRTH decision: minimum "
                         "across-band median-normalised pseudo-spectrum value a "
                         "candidate peak must reach to start a track. 0 disables "
                         "it and reproduces N1 val run 1 exactly.")
    ap.add_argument("--softbd-birth-flat", type=float, default=1.0,
                    help="the same test read as a SHAPE: largest across-band "
                         "min/mean pseudo-spectrum ratio a candidate may have and "
                         "still be born. A genuine source is band-selective (low "
                         "ratio); a spurious peak is flat at the median in every "
                         "band. 1.0 accepts everything (run 1).")
    # H: the five textbook PDA/JPDA parameters (--classic-tracker truepda /
    # truejpda). Chosen on the TUNING split by angular error alone
    # (docs/40_novelty/H_pda_jpda_tune.md); the defaults here are the grid
    # centre, not the selected setting, which the run commands pass explicitly.
    ap.add_argument("--pda-q", type=float, default=1.0,
                    help="PDA/JPDA process-noise intensity q, deg^2/frame^3")
    ap.add_argument("--pda-r", type=float, default=5.0,
                    help="PDA/JPDA measurement std, degrees (isotropic az/el)")
    ap.add_argument("--pda-gate", type=float, default=0.99,
                    help="PDA/JPDA gate probability P_G; gate = chi2_2(P_G)")
    ap.add_argument("--pda-clutter", type=float, default=1e-3,
                    help="PDA/JPDA Poisson clutter density lambda, per deg^2")
    ap.add_argument("--pda-pd", type=float, default=0.95,
                    help="PDA/JPDA detection probability p_D")
    ap.add_argument("--rts-qr", type=float, default=1.0,
                    help="process-to-measurement noise RATIO q/r of the M1 "
                         "RTS/constant-velocity smoothing baseline "
                         "(--classic-tracker softrts). The absolute scale "
                         "cancels in the smoother gains, so the ratio is the "
                         "whole parameter; large = trust the measurements "
                         "(returns the causal soft linker), small = fit a "
                         "constant-velocity arc. Chosen on val by ANGULAR error "
                         "against the reference trajectories, never by SI-SDR "
                         "(tools/nov_rts_tune.py).")
    ap.add_argument("--global-lam", type=float, default=1.0,
                    help="smoothness weight of the N5 offline global robust fit "
                         "(--classic-tracker softglobal[adapt]); units of "
                         "unit-vector^2 per frame. Swept on val over "
                         "{0.5,1,2,4}; 0 removes the smoothness term.")
    ap.add_argument("--classic-spec", default="bartlett",
                    choices=["bartlett", "music", "nbmusic", "dpd"],
                    help="which spectrum the classical arm reads. Once the head "
                         "was given MUSIC, the strongest classical arm is the "
                         "MUSIC one, and D-3 says the claim must beat that.")
    ap.add_argument("--dpd-thresh", type=float, default=3.0,
                    help="singular-value ratio a time-frequency block must exceed "
                         "to count as owned by one plane wave (--classic-spec dpd)")
    ap.add_argument("--dpd-soft", action="store_true",
                    help="accumulate each kept block's whole matched profile "
                         "instead of one hard vote, so the histogram stays "
                         "continuous where hard votes leave it sparse")
    ap.add_argument("--classic-cone", type=float, default=30.0,
                    help="minimum angular separation the peak picker enforces "
                         "between reported sources. At 30 deg two sources closer "
                         "than that CANNOT both be reported -- a structural "
                         "ceiling, and 3-source scenes hit it far more often.")
    ap.add_argument("--classic-deflate", action="store_true",
                    help="pick MUSIC sources one at a time, projecting each out of "
                         "the covariance first. Targets the measured tail: 3-source "
                         "scenes at high SIR where the quiet source's peak is buried.")
    ap.add_argument("--classic-ksub", type=int, default=3,
                    help="signal-subspace rank for --classic-spec music. Held at "
                         "the head's constant 3 rather than the true count.")
    ap.add_argument("--closed-loop", type=int, default=0,
                    help="N2: iterations of closed-loop EM de-rendering on the "
                         "CLASSIC arm. The separator's stems build per-source TF "
                         "masks, a masked covariance gives each track its own "
                         "direction, and the same Cauchy step re-associates -- "
                         "identity from the stem rather than from proximity. 0 "
                         "(default) leaves the shipped arm untouched; the final "
                         "classic_cond is the last iteration, and every "
                         "iteration is logged in classic_cond_iter.")
    ap.add_argument("--closed-loop-move", type=float, default=30.0,
                    help="divergence guard: the largest angle (deg) one closed-"
                         "loop iteration may move a track at a frame. Beyond it "
                         "the update is slerped back to exactly this bound.")
    ap.add_argument("--closed-loop-mask", default="binary",
                    choices=["ratio", "power", "binary"],
                    help="how the stems' TF mask is sharpened before it weights "
                         "the covariance. `ratio` is the raw |Y_i|/sum|Y_j|; on "
                         "a 24 dB spread it leaves the loud source dominant in "
                         "the quiet track's covariance, so the default is the "
                         "W-disjoint `binary` winner-take-all.")
    ap.add_argument("--closed-loop-mask-power", type=float, default=2.0,
                    help="exponent for --closed-loop-mask power.")
    ap.add_argument("--closed-loop-ctx", type=int, default=0,
                    help="pool each source's masked covariance over +/- this "
                         "many analysis frames of context. Aimed at the measured "
                         "k=3 loss: the mask splits the window's TF bins k ways, "
                         "so at k=3 the rank-1 read is starved of snapshots. "
                         "ctx=1 triples them without touching the mask.")
    ap.add_argument("--closed-loop-no-conf", action="store_true",
                    help="do not scale the closed-loop step by the masked "
                         "covariance's eigen-gap confidence (ablation).")
    ap.add_argument("--escalate-thresh", type=float, default=None,
                    help="head-vs-classic disagreement (deg) above which this "
                         "window is re-estimated with the expensive AP-ML path. "
                         "The gate uses NO truth. Pick the threshold on val "
                         "(tools/escalation_policy.py) and read test once.")
    ap.add_argument("--mixture-anchor", action="store_true",
                    help="also score the unprocessed mixture (the zero of the "
                         "task), so readers can place our deltas on the usual "
                         "SI-SDRi scale. Descriptive only.")
    ap.add_argument("--external-seld", action="store_true",
                    help="also score a published SELD front end (PSELDNets, FOA "
                         "only) in the learned slot, with our soft linker.")
    ap.add_argument("--ext-az-sign", type=float, default=1.0,
                    help="convention constant for the external model, fitted on VAL")
    ap.add_argument("--ext-az-offset", type=float, default=0.0)
    ap.add_argument("--hard-gate", type=float, default=None,
                    help="refusal distance of the HARD gate. The control a "
                         "reviewer asks for first: if simply widening the gate "
                         "buys what the soft cost buys, the soft cost is nothing.")
    ap.add_argument("--soft-gate", type=float, default=None,
                    help="half-belief distance of the soft linker. Defaults to the "
                         "gate the shipped arm already committed to, so the soft "
                         "linker adds no tunable; this exists only to SHOW that.")
    ap.add_argument("--escalate-signal", default="disagree",
                    choices=["disagree", "jitter", "bartlett"],
                    help="the truth-free observable the gate thresholds")
    ap.add_argument("--escalate-invert", action="store_true",
                    help="escalate the windows BELOW the threshold instead. The "
                         "control for 'is the gate doing the work, or would "
                         "spending the same compute anywhere help?' -- run it on "
                         "val, so the test split is still read once.")
    ap.add_argument("--escalate-move", type=float, default=15.0,
                    help="AP-ML refinement radius, degrees. Half the peak "
                         "suppression cone; see spatial.doa._ap_ml_frame.")
    ap.add_argument("--escalate-ctx", type=int, default=1,
                    help="widen the AP-ML covariance to this many analysis "
                         "windows of context (1 = the shipped single window). "
                         "The snapshot-shortage lever; see spatial.doa.apml_peaks "
                         "-- with >1 the expensive path no longer reads exactly "
                         "the same evidence as the cheap one, which has to be "
                         "reported, not hidden.")
    ap.add_argument("--escalate-tracker", default=None,
                    choices=["gate", "soft"],
                    help="linker for the ESCALATION arm only; defaults to the "
                         "shipped --classic-tracker. 'soft' spends the 20-degree "
                         "gate as a cost (spatial.tracking.link_frames_soft).")
    ap.add_argument("--escalate-spec", default="apml",
                    choices=["apml", "nbmusic"],
                    help="spectrum for the ESCALATION arm. 'nbmusic' spends the "
                         "gate's budget WITHOUT the expensive joint ML -- the "
                         "ablation that asks whether a winning escalation lever "
                         "is the expensive path or just the linker riding along.")
    ap.add_argument("--escalate-deflate", action="store_true",
                    help="initialise the escalation pick by sequential deflation "
                         "instead of cone blanking (spatial.doa._pick_deflate). "
                         "Same evidence, different decomposition.")
    ap.add_argument("--escalate-bandweight", action="store_true",
                    help="weight bands by their subspace gap instead of voting "
                         "them equally (spatial.doa._band_confidence). Same "
                         "evidence, different combination.")
    ap.add_argument("--blind-k-mode", default="d13", choices=["d13", "softbd"],
                    help="which head-free counter supplies k when the count is "
                         "estimated. 'd13' is the shipped C4 feature counter and "
                         "is what --blind-k uses. 'softbd' runs the soft-existence "
                         "linker as a COUNTER ONLY (its tracks are discarded) and "
                         "hands k-hat to the shipped linker named by "
                         "--classic-tracker: the two-stage arm of N1 iteration 4. "
                         "Implies blind k; the --blind-k d13 path is untouched.")
    ap.add_argument("--const-khat", type=int, default=None,
                    help="CONSTANT-COUNT CONTROL: use this k-hat for every window "
                         "regardless of the true k, charged exactly like --blind-k "
                         "(true-k references). The majority-class baseline a "
                         "counter must beat; nothing is estimated.")
    ap.add_argument("--blind-k", action="store_true",
                    help="estimate the source count with the head-free d13 counter "
                         "(C4) instead of being handed it. Scoring still uses the "
                         "true references, so a wrong count is charged.")
    ap.add_argument("--d13-thresh", type=float, default=32.3,
                    help="the threshold fitted on synthetic scenes in counting_v2.md, "
                         "transferred untouched")
    ap.add_argument("--degrade", default=None,
                    help="ARRAY NON-IDEALITY STRESS TEST (D leg). Comma-separated "
                         "key=value: snr=<dB re. omni>, gain=<dB sigma>, "
                         "phase=<deg sigma>, order=<truncate to>, ddr=<dB>, "
                         "diffuse=analytic|planewave, npw=<n>, seed=<n>. "
                         "Applied to the loaded HOA mixture before ANY front "
                         "end, identically for every arm in the run; the dry "
                         "references and ground-truth trajectories are never "
                         "touched. Default (None) is a bit-exact identity.")
    ap.add_argument("--degrade-seed", type=int, default=0,
                    help="base seed for the --degrade realisation (per-window "
                         "seed = [this, window index])")
    ap.add_argument("--mixing", default="offset", choices=["offset", "session"],
                    help="'offset' takes the same FILE offset from each track -- the "
                         "co-occurrence is ours. 'session' takes the same SESSION "
                         "instant of the piece, so the sources really did play "
                         "together (tools/b6_session_index.py).")
    ap.add_argument("--levels", default="equal", choices=["equal", "authored"],
                    help="'equal' equalises source RMS (level difference is then a "
                         "separate axis). 'authored' keeps the mix as the piece has "
                         "it, which is the only honest choice with session mixing.")
    ap.add_argument("--side", default="all", choices=["all", "train", "val", "test"],
                    help="restrict the scene pool to one side of "
                         "data/splits/dml_scene_split.json. Anything fine-tuned on "
                         "real data must be read on 'test' -- the whole pool is only "
                         "clean for models that never saw real audio.")
    ap.add_argument("--pairs-file", default=None,
                    help="alternative scene pool (F recovered pairs): a JSON whose 'kept' records "
                         "carry the v1 schema plus key/span_s/exclude_s. Scenes are keyed by 'key' "
                         "(ids repeat across groups), --side must be 'all' and --mixing 'offset'; "
                         "offsets honour span_s/exclude_s. The default pool and its rng stream are "
                         "untouched when this is not given.")
    ap.add_argument("--calib-file", default=None,
                    help="calibration rows for --pairs-file (keyed by 'key'); required with it")
    ap.add_argument("--assoc-ckpt", default="runs/assoc_scorer/last.pt",
                    help="checkpoint of the N3 learned association scorer "
                         "(--classic-tracker softlearn). Trained on the TRAIN "
                         "split only, by tools/train_assoc_scorer.py.")
    args = ap.parse_args()
    global SOFTLEARN_CKPT
    SOFTLEARN_CKPT = args.assoc_ckpt

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.joint, map_location=device, weights_only=False)
    sep = TrajectorySeparator(order=ck["sep_args"]["order"],
                              hidden=ck["sep_args"]["hidden"]).to(device)
    sep.load_state_dict(ck["sep"])
    sep.eval()
    head = load_head(args.joint, device)

    if args.pairs_file:
        if args.side != "all" or args.mixing != "offset":
            raise SystemExit("--pairs-file needs --side all and --mixing offset")
        if not args.calib_file:
            raise SystemExit("--pairs-file needs --calib-file")
        kept = {r["key"]: r for r in json.load(open(args.pairs_file))["kept"]}
        calib = {r["key"]: r for r in json.load(open(args.calib_file))["rows"]
                 if float(np.nanmedian(r["r2"])) >= 0.95}
        usable = sorted(set(kept) & set(calib))     # keys must sort deterministically
    else:
        kept = {r["id"]: r for r in json.load(open(SPLIT))["kept"] if r["group"] == "dialogue"}
        calib = {r["id"]: r for r in calib_rows()
                 if float(np.nanmedian(r["r2"])) >= 0.95}
        usable = sorted(set(kept) & set(calib))
    if args.side != "all" and not args.pairs_file:
        side = set(json.load(open("data/splits/dml_scene_split.json"))[args.side])
        usable = [i for i in usable if i in side]
    print(f"{len(usable)} scenes usable (paired, calibrated, fit R^2 >= 0.95)"
          f"{'' if args.side == 'all' else f', side={args.side}'}")

    session = None
    if args.mixing == "session":
        session = json.load(open("data/splits/dml_session_index.json"))
        print(f"session mixing: piece spans {session['session_span']:.0f} s")

    deg_spec = parse_degrade(args.degrade, seed=args.degrade_seed)
    if not deg_spec.is_identity:
        print(f"DEGRADE: {deg_spec}")

    rng = np.random.default_rng(args.seed)
    rows, skipped, k_hits = [], [], []
    tries = 0
    while len(rows) < args.n and tries < args.n * 12:
        tries += 1
        k = int(rng.choice(args.k))
        if args.mixing == "session":
            got = draw_session(session, usable, k, DUR, rng)
            if got is None:
                continue
            ids, offs_list, t_session = got
            offs = float(t_session)
        else:
            drawn = rng.choice(usable, size=k, replace=False)
            ids = [str(i) for i in drawn] if args.pairs_file else [int(i) for i in drawn]
            offs = float(rng.uniform(5.0, 25.0))
            offs_list = [offs] * k
            if args.pairs_file:
                offs_list = [o if kept[i].get("span_s") is None else draw_offset_in_span(kept[i], rng, DUR)
                             for i, o in zip(ids, offs_list)]
                if any(o is None for o in offs_list):
                    continue
                offs = float(offs_list[0])
        parts = [load_scene(kept[i], calib[i]["g"], DUR, float(o))    # ids already typed per pool
                 for i, o in zip(ids, offs_list)]
        if any(p is None for p in parts):
            continue
        rms = [float(np.sqrt(np.mean(p["hoa"][:, 0] ** 2))) for p in parts]
        if min(rms) < 1e-6:
            continue
        # 'equal' makes level difference a separate axis; 'authored' keeps the
        # levels the piece was mixed at, and then the level spread is part of the
        # measurement rather than something we removed
        scale = [1.0] * k if args.levels == "authored" else [rms[0] / r for r in rms]
        mix = sum(p["hoa"] * s for p, s in zip(parts, scale))
        # D leg: degrade the OBSERVED mixture only. Placed here, before the
        # torch tensor is built, so every arm in this run (learned head,
        # classical front end, oracle reference) sees the same realisation.
        # `dry` below is built from the clean parts on purpose: the degradation
        # models the measurement chain, not the source.
        mix = degrade_hoa(mix, deg_spec, window=len(rows))
        dry = np.stack([p["dry"][: len(mix)] * s for p, s in zip(parts, scale)])
        n_ctrl = int(DUR * CTRL_FPS) + 1
        az_ref = np.stack([to_ctrl(p["az"], n_ctrl) for p in parts])
        el_ref = np.stack([to_ctrl(p["el"], n_ctrl) for p in parts])

        # SI-SIR solves against the Gram of the references. Two real stems that
        # are near-duplicates (the same talker recorded twice) make it singular,
        # and torch raises rather than returning nonsense. Skip those mixtures
        # and COUNT them -- a silently dropped item reads as coverage it isn't.
        if not np.isfinite(dry).all() or not np.isfinite(mix).all():
            skipped.append(list(ids) if args.pairs_file else [int(i) for i in ids])
            continue
        Gr = dry @ dry.T
        if not np.isfinite(Gr).all() or np.linalg.cond(Gr) > 1e8:
            skipped.append(list(ids) if args.pairs_file else [int(i) for i in ids])
            continue

        m = torch.from_numpy(mix.T).float().unsqueeze(0).to(device)      # (1,C,T)
        length = m.shape[-1]
        dry_t = torch.from_numpy(dry).float().unsqueeze(0).to(device)
        az_o = torch.from_numpy(az_ref).float().unsqueeze(0).to(device)
        el_o = torch.from_numpy(el_ref).float().unsqueeze(0).to(device)

        # k-hat from the head-free d13 counter (C4), so the pipeline stops being
        # handed the source count. Threshold is the one fitted on synthetic scenes
        # (`counting_v2.md`), transferred untouched -- refitting it here would make
        # the count an oracle wearing a different hat.
        if args.classic_tracker == "softbd":
            # N1: the linker counts. k_use is the linker's own k_hat, recorded
            # and charged exactly like the --blind-k path below -- score_arm
            # still scores against the true-k references, so an under-count
            # costs a missing source rather than being forgiven.
            cl = classic_tracks_softbd(
                mix, ck["sep_args"]["order"], n_ctrl, spec=args.classic_spec,
                k_sub=args.classic_ksub, cone_deg=args.classic_cone,
                soft_gate_deg=(args.soft_gate or CLASSIC_GATE_DEG),
                k_max=args.softbd_kmax, lam=args.softbd_lam,
                birth_score=args.softbd_birth_score,
                birth_frames=args.softbd_birth_frames,
                e_floor=args.softbd_e_floor,
                death_frames=args.softbd_death_frames,
                e_keep=args.softbd_e_keep,
                birth_coh=args.softbd_birth_coh,
                birth_flat=args.softbd_birth_flat)
            if cl is None:
                skipped.append([int(i) for i in ids])
                continue
            cl, k_use, sbd_info = cl
            k_hits.append(k_use == k)
        elif args.blind_k_mode == "softbd":
            # N1 iteration 4, the TWO-STAGE arm: stage 1 is the soft-existence
            # linker used ONLY as a counter -- its trajectories are thrown away
            # -- and stage 2 is the SHIPPED pipeline (narrowband MUSIC with
            # exactly k_hat peaks, --classic-tracker soft or gate) run on that
            # count. k_hat comes from the same `classic_tracks_softbd` call the
            # --classic-tracker softbd runs make, with the same thresholds, so
            # the k-hat confusion is identical to val run 4 by construction.
            sb = classic_tracks_softbd(
                mix, ck["sep_args"]["order"], n_ctrl, spec=args.classic_spec,
                k_sub=args.classic_ksub, cone_deg=args.classic_cone,
                soft_gate_deg=(args.soft_gate or CLASSIC_GATE_DEG),
                k_max=args.softbd_kmax, lam=args.softbd_lam,
                birth_score=args.softbd_birth_score,
                birth_frames=args.softbd_birth_frames,
                e_floor=args.softbd_e_floor,
                death_frames=args.softbd_death_frames,
                e_keep=args.softbd_e_keep,
                birth_coh=args.softbd_birth_coh,
                birth_flat=args.softbd_birth_flat)
            if sb is None:
                skipped.append([int(i) for i in ids])
                continue
            _, k_use, sbd_info = sb
            k_hits.append(k_use == k)
        elif args.const_khat is not None:
            k_use = int(args.const_khat)
            k_hits.append(k_use == k)
        elif args.blind_k:
            f = features(mix, SR, ck["sep_args"]["order"], None)
            k_use = 3 if f["d13"] >= args.d13_thresh else 2
            k_hits.append(k_use == k)
        else:
            k_use = k

        # BUG FIXED 2026-08-24: this passed the ORACLE k even under --blind-k, so
        # the classical arm silently kept the source count the flag was meant to
        # take away and the first blind-k run came back identical to 0.000000 dB.
        # Scoring still uses the true k references (see score_arm), so an
        # under-count costs a missing source rather than being forgiven.
        cl = cl if args.classic_tracker == "softbd" else classic_tracks(
                            mix, k_use, ck["sep_args"]["order"], n_ctrl,
                            tracker=args.classic_tracker,
                            spec=args.classic_spec, k_sub=args.classic_ksub,
                            deflate=args.classic_deflate,
                            cone_deg=args.classic_cone,
                            soft_gate_deg=(args.soft_gate or CLASSIC_GATE_DEG),
                            hard_gate_deg=(args.hard_gate or CLASSIC_GATE_DEG),
                            dpd_thresh=args.dpd_thresh, dpd_soft=args.dpd_soft,
                            global_lam=args.global_lam,
                            rts_qr=args.rts_qr,
                            pda_q=args.pda_q, pda_r=args.pda_r,
                            pda_gate=args.pda_gate,
                            pda_clutter=args.pda_clutter, pda_pd=args.pda_pd)
        if cl is None:
            skipped.append([int(i) for i in ids])
            continue
        az_cl, el_cl, filled = cl
        az_c = torch.from_numpy(az_cl).float().unsqueeze(0).to(device)
        el_c = torch.from_numpy(el_cl).float().unsqueeze(0).to(device)

        with torch.no_grad():
            az_hf, el_hf, _ = head(m)
            idx = torch.linspace(0, az_hf.shape[-1] - 1, n_ctrl,
                                 device=device).round().long()
            # the blind arm conditions on k_use slots -- which is what "blind"
            # means when the count is estimated. Scoring still uses the true k
            # references, so an under-count costs a missing source rather than
            # being quietly forgiven.
            sel = select_slots(az_hf[0].cpu().numpy(), el_hf[0].cpu().numpy(),
                               min(k_use, az_hf.shape[1]))
            az_h = az_hf[..., idx][:, sel]
            el_h = el_hf[..., idx][:, sel]
            y_or = sep.separate(m, az_o, el_o, length)
            y_hd = sep.separate(m, az_h, el_h, length)
            y_cl = sep.separate(m, az_c, el_c, length)
            # N2 -- closed-loop EM (spatial/closed_loop.py). Iteration 0 IS the
            # shipped open-loop arm, and with --closed-loop 0 not a line of it
            # runs, so this is additive by construction. Each iteration reads
            # the current stems, builds per-source TF masks, re-estimates a
            # SOURCE-SPECIFIC direction per frame from a masked covariance,
            # applies the same Cauchy step to each track, and re-separates.
            cl_iter = []
            if args.closed_loop > 0:
                cl_iter.append(score_arm(y_cl, dry_t, k))
                cl_iter[-1]["deg"] = frame_hungarian_deg(az_ref, el_ref,
                                                         az_cl, el_cl)
                for _it in range(args.closed_loop):
                    stems = y_cl[0].detach().cpu().numpy()
                    az_cl, el_cl = refine_once(
                        mix, stems, az_cl, el_cl, SR, ck["sep_args"]["order"],
                        DUR, gate_deg=(args.soft_gate or CLASSIC_GATE_DEG),
                        max_move_deg=args.closed_loop_move,
                        use_conf=not args.closed_loop_no_conf,
                        mask_mode=args.closed_loop_mask,
                        mask_power=args.closed_loop_mask_power,
                        ctx=args.closed_loop_ctx)
                    az_c = torch.from_numpy(az_cl).float().unsqueeze(0).to(device)
                    el_c = torch.from_numpy(el_cl).float().unsqueeze(0).to(device)
                    y_cl = sep.separate(m, az_c, el_c, length)
                    cl_iter.append(score_arm(y_cl, dry_t, k))
                    cl_iter[-1]["deg"] = frame_hungarian_deg(az_ref, el_ref,
                                                             az_cl, el_cl)

        # the level spread of THIS mixture, in dB -- with authored levels it is a
        # property of the piece, and it is the axis the equal-RMS policy removed
        sir_db = float(20 * np.log10(max(rms) / max(min(rms), 1e-20))) \
            if args.levels == "authored" else 0.0
        row = {"ids": list(ids) if args.pairs_file else [int(i) for i in ids], "k": k, "k_use": int(k_use),
               "offset_s": offs, "mixing": args.mixing, "levels": args.levels, "sir_db": sir_db,
               "classic_filled": filled}
        if args.pairs_file:
            row["offsets"] = [float(o) for o in offs_list]
        if args.classic_tracker == "softbd" or args.blind_k_mode == "softbd":
            row["softbd"] = sbd_info
        if cl_iter:
            # per-iteration SI-SDR (and angular error) of the closed loop.
            # cl_iter[0] is the open-loop arm; classic_cond below is the LAST
            # iteration, so the headline field always names the shipped
            # convention "what this arm finally produced".
            row["classic_cond_iter"] = cl_iter
        for name, y in (("oracle_ref", y_or), ("head_blind", y_hd),
                        ("classic_cond", y_cl)):
            row[name] = score_arm(y, dry_t, k)
            row[name].update(arm_quality(y, m))
        # the no-free-stem reading of the classical arm, recorded alongside the
        # shipped one so an over-counting tracker cannot be scored on its best
        # k of k_out outputs. Costs no separator call. See score_arm_strict.
        row["classic_cond_strict"] = score_arm_strict(y_cl, dry_t, k)
        # angular error against the isolated-render reference. BOTH arms get BOTH
        # conventions -- the first pass scored the head unmatched and the classical
        # arm Hungarian-matched, which is what produced the "classic is more
        # accurate" reading. Matched like-for-like, the comparison is honest.
        az_hn, el_hn = az_h[0].cpu().numpy(), el_h[0].cpu().numpy()
        row["head_deg"] = frame_hungarian_deg(az_ref, el_ref, az_hn, el_hn)
        row["classic_deg"] = frame_hungarian_deg(az_ref, el_ref, az_cl, el_cl)
        row["head_deg_scene"] = scene_perm_deg(az_hn, el_hn, az_ref, el_ref)
        row["classic_deg_scene"] = scene_perm_deg(az_cl, el_cl, az_ref, el_ref)
        # per-source angular error against that source's LEVEL. Measured as
        # improvement (b7_level_floor.py) the separator is nearly level-robust and
        # the head is not, so the question is whether the head simply loses the
        # quiet source. One assignment per window, then error per reference.
        cost_ps = np.array([[float(np.nanmedian(angular_error_deg(
            az_ref[i], el_ref[i], az_hn[j], el_hn[j]))) for j in range(len(az_hn))]
            for i in range(k)])
        r_ps, c_ps = linear_sum_assignment(np.nan_to_num(cost_ps, nan=180.0))
        lev = 20 * np.log10(np.array(rms) * np.array(scale) + 1e-20)
        lev = lev - lev.max()
        row["per_source"] = [{"rel_db": float(lev[i]), "deg": float(cost_ps[i, j])}
                             for i, j in zip(r_ps, c_ps)]
        # the same attribution for the CLASSICAL arm. It was missing, and its
        # absence is why `per_source` read identically across three runs that
        # differ only in the classical spectrum -- it was only ever the head's.
        # The claim it has to support is symmetric: does the classical front end
        # also lose the quiet source, or only ours?
        cost_cs = np.array([[float(np.nanmedian(angular_error_deg(
            az_ref[i], el_ref[i], az_cl[j], el_cl[j]))) for j in range(len(az_cl))]
            for i in range(k)])
        r_cs, c_cs = linear_sum_assignment(np.nan_to_num(cost_cs, nan=180.0))
        row["per_source_classic"] = [{"rel_db": float(lev[i]),
                                      "deg": float(cost_cs[i, j])}
                                     for i, j in zip(r_cs, c_cs)]
        # OBSERVABLE window difficulty -- no truth anywhere in it. The headroom
        # gate (tools/headroom.py) found the loss localised in the top quartile
        # but found NO stored signal that picks those windows better than chance;
        # every truth-free candidate we had (k_use, SIR, NaN-fill) tied the random
        # control. Disagreement between the two independent front ends is the one
        # candidate the pipeline already computes and never recorded. Both
        # conventions, because the gap between them is track inconsistency.
        row["disagree_deg"] = frame_hungarian_deg(az_cl, el_cl, az_hn, el_hn)
        row["disagree_deg_scene"] = scene_perm_deg(az_cl, el_cl, az_hn, el_hn)
        # spread of the classical trajectory itself: a tracker that is jumping
        # around within the window is unsure, and that too costs no truth.
        row["classic_jitter_deg"] = float(np.nanmedian([
            np.nanmedian(np.abs(np.diff(az_cl[j]))) for j in range(len(az_cl))]))
        # A MODEL-FREE version of the same gate. The disagreement gate above uses
        # the head, and a reviewer is right to ask whether the escalation policy
        # therefore depends on the very model this paper reports as dead. It does
        # not have to: two classical readings of the same window -- the Bartlett
        # steered response and the narrowband MUSIC one -- disagree for the same
        # reason, and neither involves a learned parameter. Cheap: Bartlett is
        # already the cheapest front end here.
        cl_b = classic_tracks(mix, k_use, ck["sep_args"]["order"], n_ctrl,
                              tracker=("soft" if args.classic_tracker == "softbd"
                                       else args.classic_tracker),
                              spec="bartlett",
                              cone_deg=args.classic_cone,
                              global_lam=args.global_lam)
        if cl_b is not None:
            row["disagree_bart_deg"] = frame_hungarian_deg(az_cl, el_cl,
                                                           cl_b[0], cl_b[1])
            row["disagree_bart_deg_scene"] = scene_perm_deg(az_cl, el_cl,
                                                            cl_b[0], cl_b[1])

        # --- the ANCHOR arm: the unprocessed mixture itself, copied into every
        # output slot. It separates nothing, so it is the zero of this task and
        # the number every SI-SDRi in the literature is implicitly measured
        # against. Descriptive only -- no policy is ever chosen from it.
        if args.mixture_anchor:
            y_mix = m[:, :1].repeat(1, k, 1) if m.dim() == 3 else None
            if y_mix is not None:
                row["mixture_anchor"] = score_arm(y_mix, dry_t, k)

        # --- the EXTERNAL published learned front end (see tools/pseldnet_arm.py).
        # Same slot as our own head, same soft linker, FOA only. Off by default.
        if args.external_seld:
            from pseldnet_arm import pseldnet_topk
            ex = pseldnet_topk(mix, SR, k_use, n_ctrl, device=args.device,
                               az_sign=args.ext_az_sign, az_offset=args.ext_az_offset)
            if ex is not None:
                az_x, el_x = ex
                az_x, el_x = link_frames_soft(az_x.T, el_x.T,
                                              gate_deg=CLASSIC_GATE_DEG)
                az_x, el_x = az_x.T, el_x.T
                with torch.no_grad():
                    y_x = sep.separate(
                        m,
                        torch.from_numpy(np.ascontiguousarray(az_x)).float().unsqueeze(0).to(device),
                        torch.from_numpy(np.ascontiguousarray(el_x)).float().unsqueeze(0).to(device),
                        length)
                row["external_seld"] = score_arm(y_x, dry_t, k)
                row["external_seld"].update(arm_quality(y_x, m))
                row["external_seld_deg"] = frame_hungarian_deg(az_ref, el_ref, az_x, el_x)
                row["external_seld_deg_scene"] = scene_perm_deg(az_x, el_x, az_ref, el_ref)
                from pseldnet_arm import last_activity
                act = last_activity()
                row["external_activity"] = act[0]
                row["external_confident_frac"] = act[1]

        # --- the ESCALATION arm. Everything above this line is the shipped
        # pipeline; this is the only thing that changes, and it changes only on
        # windows the truth-free gate flagged. Windows below the threshold get
        # the shipped answer copied, so `classic_esc` and `classic_cond` are
        # paired on the SAME window and differ only where compute was spent.
        if args.escalate_thresh is not None:
            # Which truth-free observable the gate reads. `disagree` is the
            # shipped one; `jitter` exists because the soft linker CREATED it --
            # under the hard gate the classical trajectory is piecewise constant
            # so its jitter is identically zero (headroom.py printed DEGENERATE),
            # and once the gate becomes a cost the same quantity turns into a
            # continuous confidence signal. It also uses no learned model at all.
            gate_val = row[{"disagree": "disagree_deg",
                            "jitter": "classic_jitter_deg",
                            "bartlett": "disagree_bart_deg"}[args.escalate_signal]]
            row["escalate_signal"] = args.escalate_signal
            row["escalated"] = bool(gate_val < args.escalate_thresh
                                    if args.escalate_invert
                                    else gate_val >= args.escalate_thresh)
            if row["escalated"]:
                t_esc = time.time()
                cl_e = classic_tracks(mix, k_use, ck["sep_args"]["order"], n_ctrl,
                                      tracker=(args.escalate_tracker
                                               or args.classic_tracker),
                                      spec=args.escalate_spec,
                                      k_sub=args.classic_ksub,
                                      cone_deg=args.classic_cone,
                                      max_move_deg=args.escalate_move,
                                      ctx_mult=args.escalate_ctx,
                                      deflate_pick=args.escalate_deflate,
                                      band_weight=args.escalate_bandweight,
                                      soft_gate_deg=(args.soft_gate
                                                     or CLASSIC_GATE_DEG))
                row["esc_seconds"] = time.time() - t_esc
                if cl_e is None:
                    row["escalated"] = False
                else:
                    az_e, el_e, _ = cl_e
                    with torch.no_grad():
                        y_es = sep.separate(
                            m,
                            torch.from_numpy(az_e).float().unsqueeze(0).to(device),
                            torch.from_numpy(el_e).float().unsqueeze(0).to(device),
                            length)
                    row["classic_esc"] = score_arm(y_es, dry_t, k)
                    row["classic_esc"].update(arm_quality(y_es, m))
                    row["classic_esc_deg"] = frame_hungarian_deg(az_ref, el_ref,
                                                                 az_e, el_e)
                    row["classic_esc_deg_scene"] = scene_perm_deg(az_e, el_e,
                                                                  az_ref, el_ref)
            if "classic_esc" not in row:
                row["classic_esc"] = dict(row["classic_cond"])
                row["classic_esc_deg"] = row["classic_deg"]
                row["classic_esc_deg_scene"] = row["classic_deg_scene"]
        row["head_deg_unmatched"] = float(np.nanmedian(
            angular_error_deg(az_hn[:min(len(az_hn), k)], el_hn[:min(len(az_hn), k)],
                              az_ref[:len(az_hn)], el_ref[:len(az_hn)])))
        rows.append(row)
        print(f"  mix {len(rows):3d} k={k} ids={row['ids']}  "
              f"oracle_ref {row['oracle_ref']['si_sdr']:+6.2f}  "
              f"head {row['head_blind']['si_sdr']:+6.2f}  "
              f"classic {row['classic_cond']['si_sdr']:+6.2f}  "
              f"ang h/c {row['head_deg']:5.1f}/{row['classic_deg']:5.1f}")

    if not rows:
        raise SystemExit("no usable mixtures were built")

    print(f"\n| arm | SI-SDR median [95% CI] | SA-SDR |")
    print("|---|---|---|")
    for name in ("oracle_ref", "head_blind", "classic_cond"):
        s = boot([r[name]["si_sdr"] for r in rows])
        a = boot([r[name]["sa_sdr"] for r in rows])
        print(f"| {name} | {s[0]:+.2f} [{s[1]:+.2f}, {s[2]:+.2f}] | {a[0]:+.2f} |")
    d = boot([r["head_blind"]["si_sdr"] - r["oracle_ref"]["si_sdr"] for r in rows])
    print(f"\npaired head_blind - oracle_ref: {d[0]:+.2f} dB [{d[1]:+.2f}, {d[2]:+.2f}]")
    dc = boot([r["classic_cond"]["si_sdr"] - r["oracle_ref"]["si_sdr"] for r in rows])
    print(f"paired classic_cond - oracle_ref: {dc[0]:+.2f} dB [{dc[1]:+.2f}, {dc[2]:+.2f}]")
    hc = boot([r["head_blind"]["si_sdr"] - r["classic_cond"]["si_sdr"] for r in rows])
    print(f"paired head_blind - classic_cond: {hc[0]:+.2f} dB [{hc[1]:+.2f}, {hc[2]:+.2f}]")
    print("\nangular error vs the isolated-render reference, both conventions:")
    print("| arm | per-frame Hungarian | one permutation per window |")
    print("|---|---|---|")
    for arm in ("head", "classic"):
        f_ = boot([r[f"{arm}_deg"] for r in rows])
        s_ = boot([r[f"{arm}_deg_scene"] for r in rows])
        print(f"| {arm} | {f_[0]:.1f} [{f_[1]:.1f}, {f_[2]:.1f}] | "
              f"{s_[0]:.1f} [{s_[1]:.1f}, {s_[2]:.1f}] |")
    du = boot([r["head_deg_unmatched"] for r in rows])
    print(f"(head, unmatched -- what the first pass reported: {du[0]:.1f} deg)")
    da = boot([r["head_deg"] - r["classic_deg"] for r in rows])
    print(f"paired head - classic, per-frame Hungarian: {da[0]:+.1f} deg "
          f"[{da[1]:+.1f}, {da[2]:+.1f}]")
    print(f"classical arm: mean NaN-filled frames "
          f"{np.mean([r['classic_filled'] for r in rows]):.1%}")

    if k_hits:
        acc = float(np.mean(k_hits))
        n_k = len(k_hits)
        lo = (acc + 1.96**2/(2*n_k) - 1.96*np.sqrt(acc*(1-acc)/n_k + 1.96**2/(4*n_k**2)))/(1+1.96**2/n_k)
        hi = (acc + 1.96**2/(2*n_k) + 1.96*np.sqrt(acc*(1-acc)/n_k + 1.96**2/(4*n_k**2)))/(1+1.96**2/n_k)
        maj = max(np.mean([r["k"] == 2 for r in rows]), np.mean([r["k"] == 3 for r in rows]))
        print(f"blind k-hat accuracy: {acc:.1%} [{lo:.1%}, {hi:.1%}] "
              f"(majority baseline {maj:.1%}, n={n_k})")
    if any(r["levels"] == "authored" for r in rows):
        sp = boot([r["sir_db"] for r in rows])
        print(f"level spread within a mixture (authored): {sp[0]:.1f} dB "
              f"[{sp[1]:.1f}, {sp[2]:.1f}] -- the axis equal-RMS removed")
    if skipped:
        print(f"skipped {len(skipped)} mixtures whose reference Gram was singular "
              f"(near-duplicate stems): {skipped[:6]}{' ...' if len(skipped) > 6 else ''}")
    with open(args.out, "w") as fh:
        json.dump({"n": len(rows), "skipped": skipped,
                   "degrade": dataclasses.asdict(deg_spec),
                   "rows": rows}, fh, indent=1)
    print(f"wrote {args.out}")


def _perms(k):
    from itertools import permutations
    return list(permutations(range(k)))


def _assignments(k_out, k_ref):
    """Every way to answer k_ref references with k_out estimates.

    With an ESTIMATED count the two can differ, and the honest reading of an
    under-count is that one output has to serve two sources -- so assignments are
    not required to be injective. When k_out == k_ref this is a superset of the
    permutations and the best choice is injective anyway.
    """
    from itertools import permutations, product
    if k_out == k_ref:
        return list(permutations(range(k_ref)))
    return list(product(range(k_out), repeat=k_ref))


if __name__ == "__main__":
    sys.exit(main())
