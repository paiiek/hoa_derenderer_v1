"""Scene synthesis: dry stems + trajectories -> (mixture, per-source targets).

This is the training-pair generator. The de-rendering model sees `Scene.mixture`
and must recover `Scene.dry`, `Scene.az/el`, and hence `Scene.sources`.

Two invariants the generator guarantees, both of which are easy to get wrong and
both of which are tested:

1. **One scalar for the whole scene.** The level scalar is computed from the
   mixture and applied identically to the mixture, every per-source ambisonic
   target, and every dry stem. Normalising the mixture and the targets
   separately would break `sum(sources) == mixture` and silently teach the model
   a level relationship that does not exist.
2. **Silence stays silence.** A source whose direction is undefined for part of
   the scene contributes nothing there -- in the mixture and in its own target
   alike -- so the two never disagree.

Scenes are fully determined by their seed, so a dataset is reproducible from a
manifest of seeds rather than from 190 GB of rendered audio.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from spatial.conventions import n_channels
from spatial.render import fixed_scale, mix, render_moving
from spatial.reverb import add_reverberation, early_reflections
from spatial.trajectory import Trajectory, resample, to_angles

__all__ = [
    "Scene",
    "SourceSpec",
    "ReverbSpec",
    "synthesise_scene",
    "random_walk_trajectory",
    "correlated_stems",
]


@dataclass
class SourceSpec:
    """What one source in a scene is made of."""

    dry: np.ndarray          # (T,) mono
    az_deg: np.ndarray       # (C,) control-rate
    el_deg: np.ndarray       # (C,)
    dist: np.ndarray | None  # (C,) or None
    t_ctrl: np.ndarray       # (C,)
    label: str = ""


@dataclass
class ReverbSpec:
    """A reverberant field added to every source at a common DRR.

    The tail is added to each source's *ambisonic target*, not only to the
    mixture, so `sum(sources) == mixture` still holds and each target remains
    exactly what that source contributes to what the model hears. `Scene.dry`
    stays anechoic on purpose: recovering the dry stem from a reverberant mix
    is the task, so the tail must not leak into the label.

    With `room` set, coherent early reflections are added as well and take
    `early_frac` of the reverberant energy. That switch exists because the
    isotropic tail alone cannot create a competing direction, only blur the true
    one -- so every classical-vs-learned comparison made without it was run on
    ground that suits a peak-holding tracker (`docs/30_results/joint_estimation.md`).
    `room=None` reproduces the old model exactly.
    """

    t60: float = 0.6
    drr_db: float = 10.0
    seed: int = 0
    room: tuple[float, float, float] | None = None
    receiver: tuple[float, float, float] | None = None
    absorption: float = 0.3
    refl_order: int = 2
    early_frac: float = 0.5


@dataclass
class Scene:
    mixture: np.ndarray          # (T, n_ch)
    sources: list[np.ndarray]    # each (T, n_ch); sum == mixture
    dry: list[np.ndarray]        # each (T,)
    az_deg: list[np.ndarray]     # each (C,)
    el_deg: list[np.ndarray]
    t_ctrl: np.ndarray           # (C,)
    sr: int
    order: int
    scale: float                 # the single scalar applied to everything
    labels: list[str]
    reverb: "ReverbSpec | None" = None

    @property
    def n_sources(self) -> int:
        return len(self.sources)

    def check(self, atol: float = 1e-9) -> None:
        """Assert the invariants. Cheap enough to call on generated data."""
        s = np.sum(np.stack(self.sources, 0), axis=0)
        if not np.allclose(s, self.mixture, atol=atol):
            raise AssertionError("sum of per-source targets != mixture")
        if np.abs(self.mixture).max() > 1.0:
            raise AssertionError("mixture exceeds full scale")
        for a in self.sources + [self.mixture]:
            if not np.isfinite(a).all():
                raise AssertionError("non-finite samples in scene")


def synthesise_scene(
    specs: list[SourceSpec],
    sr: int,
    order: int,
    headroom_db: float = 3.0,
    reverb: ReverbSpec | None = None,
) -> Scene:
    """Render each source along its path, mix, and apply one level scalar."""
    if not specs:
        raise ValueError("a scene needs at least one source")
    lengths = {len(s.dry) for s in specs}
    if len(lengths) != 1:
        raise ValueError(f"dry stems must share a length, got {sorted(lengths)}")
    grids = {tuple(np.round(s.t_ctrl, 9)) for s in specs}
    if len(grids) != 1:
        raise ValueError("all sources must share one control grid")

    rendered = [
        render_moving(s.dry, s.az_deg, s.el_deg, s.t_ctrl, sr, order, dist=s.dist)
        for s in specs
    ]
    if reverb is not None:
        out = []
        for i, (r, s) in enumerate(zip(rendered, specs)):
            early = None
            if reverb.room is not None:
                rec = reverb.receiver or tuple(np.asarray(reverb.room) / 2.0)
                dist = s.dist if s.dist is not None else np.ones_like(s.az_deg)
                early = early_reflections(
                    s.dry, s.az_deg, s.el_deg, dist, s.t_ctrl, sr, order,
                    reverb.room, rec, absorption=reverb.absorption,
                    max_order=reverb.refl_order,
                    rng=np.random.default_rng(reverb.seed * 7717 + i))
            out.append(add_reverberation(
                r, s.dry, sr, order, reverb.t60, reverb.drr_db,
                np.random.default_rng(reverb.seed * 1000 + i),
                early=early, early_frac=reverb.early_frac))
        rendered = out
    mixture = mix(rendered)

    scale = fixed_scale(mixture, headroom_db=headroom_db)
    scene = Scene(
        mixture=mixture * scale,
        sources=[r * scale for r in rendered],
        dry=[np.asarray(s.dry, dtype=np.float64) * scale for s in specs],
        az_deg=[np.asarray(s.az_deg, dtype=np.float64) for s in specs],
        el_deg=[np.asarray(s.el_deg, dtype=np.float64) for s in specs],
        t_ctrl=np.asarray(specs[0].t_ctrl, dtype=np.float64),
        sr=sr,
        order=order,
        scale=scale,
        labels=[s.label for s in specs],
        reverb=reverb,
    )
    scene.check()
    return scene


def random_walk_trajectory(
    duration: float,
    ctrl_fps: float,
    rng: np.random.Generator,
    radius: float = 5.0,
    speed_deg_s: float = 25.0,
    el_range: tuple[float, float] = (-30.0, 45.0),
):
    """A smooth random path on a sphere. Returns (t_ctrl, az_deg, el_deg, dist).

    Used to synthesise motion when a captured trajectory is not available; the
    captured DML paths are preferred wherever they exist.
    """
    n = int(round(duration * ctrl_fps)) + 1
    t = np.arange(n) / ctrl_fps
    step = speed_deg_s / ctrl_fps

    az = np.empty(n)
    el = np.empty(n)
    az[0] = rng.uniform(-180, 180)
    el[0] = rng.uniform(*el_range)
    v_az = rng.normal(0, step)
    v_el = rng.normal(0, step * 0.3)
    for i in range(1, n):
        v_az = 0.95 * v_az + rng.normal(0, step * 0.3)
        v_el = 0.95 * v_el + rng.normal(0, step * 0.1)
        az[i] = az[i - 1] + v_az
        el[i] = np.clip(el[i - 1] + v_el, *el_range)
    az = (az + 180.0) % 360.0 - 180.0
    dist = np.full(n, radius)
    return t, az, el, dist


def _harmonic_source(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """One unit-power pitched, note-segmented signal.

    White noise is a fine stimulus for measuring DIRECTION -- a direction
    estimator does not care about spectral structure, and flat noise is if
    anything the conservative choice. It is a terrible stimulus for measuring
    SEPARATION: it has no spectral sparsity, so even an oracle ratio mask
    recovers almost nothing and every method looks equally hopeless. Measuring
    the separation floor on noise would flatter this project by making the task
    look harder than it is.

    So: a few harmonics over a random f0, slow vibrato, and note-rate amplitude
    segmentation with gaps. Not a music model -- just enough time-frequency
    sparsity for masking and beam readout to mean what they mean on real stems.
    """
    t = np.arange(n) / sr
    f0 = rng.uniform(90.0, 440.0)
    n_harm = rng.integers(3, 8)
    vib = 1.0 + 0.004 * np.sin(2 * np.pi * rng.uniform(3.0, 6.0) * t
                               + rng.uniform(0, 2 * np.pi))
    x = np.zeros(n)
    for h in range(1, int(n_harm) + 1):
        phase = 2 * np.pi * f0 * h * np.cumsum(vib) / sr + rng.uniform(0, 2 * np.pi)
        x += np.sin(phase) / h

    # note segmentation: piecewise-constant gains with silent gaps
    note = max(int(0.25 * sr), 1)
    env = np.zeros(n)
    for s in range(0, n, note):
        e = min(s + note, n)
        env[s:e] = 0.0 if rng.random() < 0.25 else rng.uniform(0.4, 1.0)
    # short ramps so the gating does not create broadband clicks
    ramp = max(int(0.005 * sr), 1)
    kern = np.ones(ramp) / ramp
    env = np.convolve(env, kern, mode="same")

    x = x * env
    p = float(np.sqrt(np.mean(x ** 2)))
    return x / p if p > 0 else x


def structured_stems(
    k: int,
    n: int,
    rho: float,
    rng: np.random.Generator,
    sr: int = 16000,
) -> list[np.ndarray]:
    """`k` unit-power pitched stems with pairwise correlation `rho`.

    Same shared-component construction as `correlated_stems`, so `rho` means
    exactly what it means there; only the content is sparse instead of flat.
    """
    if not 0.0 <= rho <= 1.0:
        raise ValueError(f"rho must be in [0, 1], got {rho}")
    common = _harmonic_source(n, sr, rng)
    out = []
    for _ in range(k):
        s = np.sqrt(rho) * common + np.sqrt(1.0 - rho) * _harmonic_source(n, sr, rng)
        p = float(np.sqrt(np.mean(s ** 2)))
        out.append(s / p if p > 0 else s)
    return out


def correlated_stems(
    k: int,
    n: int,
    rho: float,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """`k` unit-power stems with pairwise correlation `rho`.

    A music mix is not `k` independent noises: instruments share onsets, share a
    key, and are often bussed through the same processing. The classical floor
    in `docs/30_results/baseline_floor.md` was measured on uncorrelated stems, which is the
    condition most favourable to any method that separates by direction. This
    builds the adversarial case: one shared component plus a private one,

        s_i = sqrt(rho) * c + sqrt(1 - rho) * e_i ,

    which gives exactly `rho` pairwise correlation and unit power per stem, so
    changing `rho` changes nothing about the levels.
    """
    if not 0.0 <= rho <= 1.0:
        raise ValueError(f"rho must be in [0, 1], got {rho}")
    common = rng.standard_normal(n)
    return [
        np.sqrt(rho) * common + np.sqrt(1.0 - rho) * rng.standard_normal(n)
        for _ in range(k)
    ]


def spec_from_capture(
    dry: np.ndarray,
    traj: Trajectory,
    sr: int,
    ctrl_fps: float,
    label: str = "",
) -> SourceSpec:
    """Build a SourceSpec from a captured DML trajectory and a dry stem.

    The dry stem is trimmed or zero-padded to the trajectory's span, so the
    control grid and the audio always describe the same stretch of time.
    """
    t_ctrl, xyz = resample(traj, fps=ctrl_fps)
    az, el, dist = to_angles(xyz)
    n = int(round((len(t_ctrl) - 1) / ctrl_fps * sr)) + 1
    dry = np.asarray(dry, dtype=np.float64)
    if dry.ndim == 2:
        # The real DML dry stems are STEREO (measured: L/R correlation 0.18-0.59,
        # i.e. genuinely two channels, not dual mono). `reshape(-1)` would
        # interleave them into one twice-as-long signal -- silently wrong, and it
        # would not raise. The forward model encodes a MONO point source along one
        # path, so the only coherent policy is to sum to mono here, once, in the
        # single place that builds a SourceSpec.
        if dry.shape[0] < dry.shape[1]:          # (C, T) -> (T, C)
            dry = dry.T
        dry = dry.mean(axis=1)
    dry = dry.reshape(-1)
    if len(dry) < n:
        dry = np.pad(dry, (0, n - len(dry)))
    else:
        dry = dry[:n]
    return SourceSpec(
        dry=dry,
        az_deg=az,
        el_deg=el,
        dist=dist,
        t_ctrl=t_ctrl - t_ctrl[0],
        label=label or os.path.basename(traj.path),
    )
