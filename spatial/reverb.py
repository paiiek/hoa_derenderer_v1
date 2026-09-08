"""Room effects: an isotropic late field, and coherent early reflections.

The late-field model came first and its premise is written below. That premise
turned out to decide a result: an isotropic tail dilutes a direction estimate but
never *invents* one, so the only thing it can do to a peak-picking tracker is
blur it. Real early reflections are different in kind -- each is a coherent image
of the source arriving from a wall direction, it persists across frames, and it
moves when the source moves. That is precisely the structure a "one peak per
source, hold still if the peak jumps" tracker assumes away, and our gated tracker
beat a learned head under isotropic reverb alone
(`docs/30_results/joint_estimation.md` 5). Until early reflections are in the
data, that comparison is being run on the tracker's home ground.

`early_reflections` therefore adds a shoebox image-source field. Its
approximations are listed in its own docstring rather than here, because they are
the part a reader has to check.

The diffuse model, unchanged:

This is deliberately not a room simulator. What degrades an intensity or
beamforming estimate is the direct-to-reverberant ratio and the *spatial
isotropy* of the late field, not the exact geometry of the early reflections.
So we synthesise the late field directly:

* the tail is `dry` convolved with exponentially-decaying noise (T60-shaped),
* it is encoded **isotropically** -- an independent tail realisation per
  ambisonic channel, scaled so that the field's directional channels carry the
  energy an ideal diffuse field would,
* direct and tail are summed at a specified DRR.

An isotropic late field has zero mean active intensity, so it does not bias the
estimate towards any direction; it *dilutes* the direct component, which is
exactly the failure mode we want to measure.

Using measured ambisonic RIRs would be more faithful and is a later upgrade;
none of the RIR sets on this machine are higher-order ambisonic.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve

from .conventions import n_channels, unit_vector
from .render import render_moving

__all__ = ["diffuse_tail", "add_reverberation", "measure_drr",
           "image_sources", "early_reflections"]

SPEED_OF_SOUND = 343.0


def _decaying_noise(
    n_ch: int, n: int, sr: int, t60: float, rng: np.random.Generator
) -> np.ndarray:
    """`n_ch` independent T60-shaped noise IRs, one per row.

    The draws are taken as one row-major block, which is the same sequence a
    per-channel loop would consume, so a given `rng` seed keeps producing the
    tails it produced before.
    """
    t = np.arange(n) / sr
    env = 10.0 ** (-3.0 * t / max(t60, 1e-6))
    return rng.standard_normal((n_ch, n)) * env


def diffuse_tail(
    dry: np.ndarray,
    sr: int,
    order: int,
    t60: float,
    rng: np.random.Generator,
    tail_len: float | None = None,
) -> np.ndarray:
    """Isotropic late field for a dry signal. Returns (len(dry), n_channels)."""
    dry = np.asarray(dry, dtype=np.float64).reshape(-1)
    n_ch = n_channels(order)
    n_ir = int(round((tail_len if tail_len is not None else min(t60 * 1.5, 1.5)) * sr))
    n_ir = max(n_ir, 16)

    # One FFT convolution for the whole channel block. Direct convolution here
    # costs len(dry) * n_ir per channel, which at order 5 dominated the whole
    # sweep; this is the same operation, several orders of magnitude cheaper.
    irs = _decaying_noise(n_ch, n_ir, sr, t60, rng)
    out = fftconvolve(dry[None, :], irs, mode="full", axes=1)[:, : len(dry)].T

    # An ideal SN3D diffuse field has equal power in every channel; normalise
    # each channel to unit power so no direction is favoured, then set overall
    # level to match the dry signal's power.
    p = np.sqrt(np.mean(out ** 2, axis=0))
    p[p == 0] = 1.0
    out = out / p
    return out * np.sqrt(np.mean(dry ** 2))


def image_sources(room, receiver, source_xyz, max_order):
    """Shoebox image positions and reflection counts (Allen & Berkley).

    `source_xyz` may carry a leading time axis, so an image of a moving source
    moves with it. Returns (positions, n_reflections) with positions shaped
    `source_xyz.shape[:-1] + (n_images, 3)` and counts shaped (n_images,).

    The direct path -- zero reflections -- is included and is the caller's job to
    drop; keeping it here is what makes the geometry checkable against the
    trivial case.
    """
    room = np.asarray(room, dtype=np.float64)
    receiver = np.asarray(receiver, dtype=np.float64)
    s = np.asarray(source_xyz, dtype=np.float64)
    if room.shape != (3,) or receiver.shape != (3,):
        raise ValueError("room and receiver must be 3-vectors")
    if np.any(room <= 0):
        raise ValueError("room dimensions must be positive")

    n = int(max_order)
    ms = np.arange(-n, n + 1)
    grid = np.stack(np.meshgrid(ms, ms, ms, indexing="ij"), axis=-1).reshape(-1, 3)
    qs = np.stack(np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij"), axis=-1).reshape(-1, 3)

    pos, refl = [], []
    for q in qs:
        for m in grid:
            # (1-2q) mirrors the source about the near wall; 2 m L translates it
            # into the m-th image of the room
            p = (1 - 2 * q) * s + 2 * m * room
            k = np.abs(m - q).sum() + np.abs(m).sum()
            if k > n:
                continue
            pos.append(p)
            refl.append(int(k))
    order_idx = np.argsort(refl, kind="stable")
    pos = np.stack(pos, axis=-2)[..., order_idx, :]
    refl = np.asarray(refl)[order_idx]
    return pos - receiver, refl          # positions relative to the receiver


def early_reflections(
    dry, az_deg, el_deg, dist, t_ctrl, sr, order, room, receiver,
    absorption=0.3, max_order=2, ref_dist=1.0, jitter_m=0.03, rng=None,
):
    """Coherent early reflections for a moving source, encoded ambisonically.

    Each image source is rendered as its own moving source: its direction and its
    1/d attenuation follow the real source, which is the property the isotropic
    tail cannot reproduce and the one a tracker has to survive.

    Approximations, all deliberate and all checkable:

    * the propagation DELAY of each image is fixed at its scene-mean value rather
      than varying per sample. The direct path in `render_moving` carries no delay
      at all, so delays here are relative to it; making the reflections' delays
      time-varying while the direct path has none would model Doppler on the
      reflections only, which is worse than modelling it on neither.
    * walls are frequency-independent, one absorption coefficient for all six.
      Real absorption rises with frequency, so this over-weights high-frequency
      reflections -- i.e. it is, if anything, harder on a direction estimator
      than reality, which is the safe direction for a stress test.
    * specular only. Scattering is left to the diffuse tail, which is what the
      two models are for. **Read the direction of this one carefully**: pure
      image-source reflections are sharper and more coherent than real ones, so
      this model may make the false-peak problem WORSE than reality, not milder.
      It is not "the realistic model" against the diffuse one's "unrealistic" --
      the two are wrong in opposite directions, and a result that only appears
      under one of them is not yet a result.

    `jitter_m` displaces each image by a few centimetres. A perfectly regular
    image lattice produces sweeping-echo artefacts with no physical counterpart,
    and a direction estimator would be reacting to the lattice rather than to
    reflections. The displacement is drawn once per image from `rng`, so a scene
    keeps its geometry across runs; pass a seeded generator.
    """
    dry = np.asarray(dry, dtype=np.float64).reshape(-1)
    az_deg = np.asarray(az_deg, dtype=np.float64)
    el_deg = np.asarray(el_deg, dtype=np.float64)
    dist = np.asarray(dist, dtype=np.float64)
    beta = float(np.sqrt(max(0.0, 1.0 - absorption)))

    # source positions relative to the receiver, then in room coordinates
    u = np.stack([unit_vector(a, e) for a, e in zip(az_deg, el_deg)], axis=0)
    src_room = np.asarray(receiver, dtype=np.float64) + u * dist[:, None]

    rel, refl = image_sources(room, receiver, src_room, max_order)   # (T,I,3), (I,)
    keep = refl > 0
    rel, refl = rel[:, keep, :], refl[keep]
    if jitter_m > 0.0:
        g = np.random.default_rng(0) if rng is None else rng
        rel = rel + g.uniform(-jitter_m, jitter_m, size=(1, rel.shape[1], 3))

    d = np.linalg.norm(rel, axis=-1)                       # (n_ctrl, I)
    d_direct = np.maximum(dist, 1e-6)
    out = np.zeros((len(dry), n_channels(order)))
    for i in range(rel.shape[1]):
        di = np.maximum(d[:, i], 1e-6)
        lag = float(np.mean(di - d_direct)) / SPEED_OF_SOUND
        shift = int(round(lag * sr))
        if shift >= len(dry):
            continue
        x = np.zeros_like(dry)
        if shift >= 0:
            x[shift:] = dry[: len(dry) - shift]
        else:
            x[: len(dry) + shift] = dry[-shift:]
        az_i = np.degrees(np.arctan2(rel[:, i, 1], rel[:, i, 0]))
        el_i = np.degrees(np.arcsin(np.clip(rel[:, i, 2] / di, -1.0, 1.0)))
        y = render_moving(x, az_i, el_i, t_ctrl, sr, order, dist=di,
                          ref_dist=ref_dist)
        out += (beta ** int(refl[i])) * y
    return out


def add_reverberation(
    direct: np.ndarray,
    dry: np.ndarray,
    sr: int,
    order: int,
    t60: float,
    drr_db: float,
    rng: np.random.Generator,
    early: np.ndarray | None = None,
    early_frac: float = 0.5,
) -> np.ndarray:
    """Sum an encoded direct signal with a reverberant field at the given DRR.

    With `early=None` the field is the isotropic tail alone, exactly as before,
    so every number measured under the old model still reproduces.

    With an early-reflection field supplied, DRR keeps its meaning as the ratio of
    direct to TOTAL reverberant energy, and `early_frac` splits that energy
    between the coherent and diffuse parts. The physical level of the image-source
    field is therefore overridden: what is being controlled is the amount of
    reverberation, and what the early field contributes is its STRUCTURE -- image
    directions that move with the source and persist across frames. Tying the
    level to the absorption instead would confound "more reflections" with "more
    reverberation" in every sweep.
    """
    direct = np.asarray(direct, dtype=np.float64)
    tail = diffuse_tail(dry, sr, order, t60, rng)
    p_dir = float(np.mean(direct ** 2))
    if p_dir == 0.0:
        return direct

    parts, weights = [], []
    if early is not None and float(np.mean(np.asarray(early) ** 2)) > 0.0:
        parts.append(np.asarray(early, dtype=np.float64))
        weights.append(float(np.clip(early_frac, 0.0, 1.0)))
    if float(np.mean(tail ** 2)) > 0.0:
        parts.append(tail)
        weights.append(1.0 - weights[0] if weights else 1.0)
    if not parts or sum(weights) == 0.0:
        return direct

    rev = np.zeros_like(direct)
    for part, w in zip(parts, weights):
        if w <= 0.0:
            continue
        p = float(np.mean(part ** 2))
        rev = rev + part * np.sqrt(w * p_dir / p)
    p_rev = float(np.mean(rev ** 2))
    if p_rev == 0.0:
        return direct
    g = np.sqrt(p_dir / p_rev) * 10.0 ** (-drr_db / 20.0)
    return direct + g * rev


def measure_drr(direct: np.ndarray, reverberant: np.ndarray) -> float:
    """DRR in dB between an encoded direct signal and the direct+tail sum."""
    tail = np.asarray(reverberant) - np.asarray(direct)
    p_dir = float(np.mean(np.asarray(direct) ** 2))
    p_tail = float(np.mean(tail ** 2))
    if p_tail == 0.0:
        return float("inf")
    return 10.0 * np.log10(p_dir / p_tail)
