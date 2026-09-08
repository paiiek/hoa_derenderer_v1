"""On-the-fly synthetic scenes for the trajectory-conditioned separator.

Everything the floors were measured on is reused verbatim -- same trajectories,
same stems, same reverberation, same single scale scalar -- so a model number and
a floor number are comparable without a translation step. The only addition is
that a scene is returned as tensors together with the trajectory the model is
conditioned on.

Stems default to `structured_stems`: the floors showed white noise is the wrong
stimulus for anything about separation (`separation_floor.md` §0), and training
on it would optimise for a condition we already know is unrepresentative.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from data.synth import (
    ReverbSpec, SourceSpec, random_walk_trajectory, structured_stems,
    synthesise_scene,
)
from spatial.conventions import angular_error_deg
from spatial.doa import steered_power_peaks
from spatial.tracking import link_frames_gated

SR = 16000
CTRL = 50.0


class SceneDataset(Dataset):
    """Scenes drawn deterministically from `seed0 + index`.

    Deterministic-from-index rather than randomly sampled so that a validation
    split is a fixed set of scenes and two runs see the same data. Train and val
    must be given disjoint seed ranges by the caller.
    """

    def __init__(self, n_items, k=(2, 3), order=5, dur=4.0, rho=(0.0, 0.5, 0.9),
                 drr_db=(None, 10.0, 0.0), t60=0.6, seed0=0, sr=SR,
                 traj="oracle", gate_deg=20.0, room=None, absorption=0.3,
                 refl_order=2, early_frac=0.5):
        self.n_items = int(n_items)
        self.k = tuple(k)
        self.order = int(order)
        self.dur = float(dur)
        self.rho = tuple(rho)
        self.drr = tuple(drr_db)
        self.t60 = float(t60)
        self.seed0 = int(seed0)
        self.sr = int(sr)
        self.k_max = max(self.k)
        # "oracle" returns the true trajectory; "gate" returns the one the best
        # classical estimator we have actually produces. The separator was trained
        # on oracle trajectories and evaluated on estimated ones, which is a
        # train/test mismatch: it had never seen a track that jitters or holds
        # still through silence. See docs/30_results/joint_estimation.md 5.
        if traj not in ("oracle", "gate"):
            raise ValueError(f"traj must be 'oracle' or 'gate', got {traj!r}")
        self.traj = traj
        self.gate_deg = float(gate_deg)
        # With a room, the reverberant field carries coherent early reflections
        # as well as the isotropic tail -- the condition under which a
        # peak-holding classical tracker is no longer on home ground.
        self.room = None if room is None else tuple(float(v) for v in room)
        self.absorption = float(absorption)
        self.refl_order = int(refl_order)
        self.early_frac = float(early_frac)

    def __len__(self):
        return self.n_items

    def _draw(self, seed):
        """Pick the scene's conditions from its seed, so it is reproducible."""
        rng = np.random.default_rng(seed * 7919 + 13)
        return (int(rng.choice(self.k)), float(rng.choice(self.rho)),
                self.drr[int(rng.integers(len(self.drr)))])

    def _gate_tracks(self, mixture, k, az_true, el_true, n_ctrl):
        """Estimated tracks, ordered so that slot j conditions on source j.

        The ORDERING uses the truth, and nothing else does: it is the same label
        assignment PIT would make, it decides which target the loss compares an
        output to, and it never reaches the network's input. The trajectory the
        separator sees is the estimator's, jitter and all.
        """
        t, a, e = steered_power_peaks(mixture, self.sr, self.order, k)
        a, e = link_frames_gated(a, e, gate_deg=self.gate_deg)
        t_dst = np.linspace(0.0, self.dur, n_ctrl)
        idx = np.clip(np.searchsorted(t, t_dst), 0, max(len(t) - 1, 0))
        a, e = a[idx], e[idx]                       # (n_ctrl, k)

        cost = np.empty((k, k))
        for i in range(k):
            for j in range(k):
                d = angular_error_deg(az_true[i], el_true[i], a[:, j], e[:, j])
                d = d[np.isfinite(d)]
                cost[i, j] = float(np.mean(d)) if d.size else 180.0
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(np.nan_to_num(cost, nan=180.0))

        az = np.array(az_true, copy=True)
        el = np.array(el_true, copy=True)
        for i, j in zip(r, c):
            az[i] = a[:, j].astype(np.float32)
            el[i] = e[:, j].astype(np.float32)
        return az, el

    def __getitem__(self, i):
        seed = self.seed0 + int(i)
        k, rho, drr = self._draw(seed)

        n_ctrl = int(round(self.dur * CTRL)) + 1
        n = int(round((n_ctrl - 1) / CTRL * self.sr)) + 1
        stems = structured_stems(k, n, rho, np.random.default_rng(seed * 977),
                                 self.sr)
        specs = []
        for j in range(k):
            rng = np.random.default_rng(seed * 100 + j)
            t, az, el, dist = random_walk_trajectory(self.dur, CTRL, rng)
            specs.append(SourceSpec(dry=stems[j], az_deg=az, el_deg=el, dist=dist,
                                    t_ctrl=t, label=f"s{j}"))
        reverb = None if drr is None else ReverbSpec(
            t60=self.t60, drr_db=drr, seed=seed, room=self.room,
            absorption=self.absorption, refl_order=self.refl_order,
            early_frac=self.early_frac)
        scene = synthesise_scene(specs, self.sr, order=self.order, reverb=reverb)

        # pad the source axis to k_max so a batch collates; `valid` masks the rest
        T = scene.mixture.shape[0]
        dry = np.zeros((self.k_max, T), dtype=np.float32)
        az = np.full((self.k_max, n_ctrl), np.nan, dtype=np.float32)
        el = np.full((self.k_max, n_ctrl), np.nan, dtype=np.float32)
        valid = np.zeros(self.k_max, dtype=np.float32)
        for j in range(k):
            dry[j] = scene.dry[j][:T]
            az[j] = specs[j].az_deg[:n_ctrl]
            el[j] = specs[j].el_deg[:n_ctrl]
            valid[j] = 1.0

        if self.traj == "gate":
            az, el = self._gate_tracks(scene.mixture, k, az, el, n_ctrl)

        return {
            "mixture": torch.from_numpy(scene.mixture.T.astype(np.float32)),  # (C,T)
            "dry": torch.from_numpy(dry),                                     # (K,T)
            "az": torch.from_numpy(az),                                       # (K,C_ctrl)
            "el": torch.from_numpy(el),
            "valid": torch.from_numpy(valid),
            "k": k,
            "rho": rho,
            "drr": -99.0 if drr is None else float(drr),   # -99 encodes anechoic
        }
