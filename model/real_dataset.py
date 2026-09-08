#!/usr/bin/env python
"""Real DML mixtures as a training set, with the same batch contract as SceneDataset.

The synthetic sweep is the only thing either tower has ever seen. `allcond2` was
trained on synthetic RIRs, and the real evaluation is the first time it meets a
real room -- so "the reverberant prior is the right prior" (real_data_eval.md
§2b) is a statement about a SUBSTITUTE for real reverberation. This dataset
removes the substitution.

What makes it trainable at all is that joint training's objective is the STEM
loss (`train_joint.pit_si_sdr`). It never reads a direction label. B2 established
there is no angular ground truth on this data, and that is exactly the labelling
this objective does not need -- the head is free to point wherever helps the
stems, which is the paper's whole claim about what conditioning is for.

Two honest constraints are built in rather than papered over:

  * scenes are drawn ONLY from the train side of `dml_scene_split.json`. A mixture
    is built from k different train scenes; the test scenes are never touched.
  * a real scene holds one source, so k=2/3 mixtures are summed from k scenes,
    the same construction the evaluation uses -- same loader, same equal-RMS
    policy, same local alignment. If the construction were different here, a gain
    could be the model learning our mixing rather than the room.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
from b4_real_eval import (  # noqa: E402
    CALIB, CTRL_FPS, SPLIT, draw_session, load_scene, to_ctrl,
)

SCENE_SPLIT = "data/splits/dml_scene_split.json"
SESSION_INDEX = "data/splits/dml_session_index.json"
K_MAX = 3


class RealMixtureDataset(Dataset):
    """Mixtures of real scenes. Item i is deterministic in (seed0, i)."""

    def __init__(self, n, side="train", dur=4.0, ks=(2, 3), seed0=0,
                 split=SCENE_SPLIT, offset_range=(5.0, 25.0),
                 mixing="offset", levels="equal", level_range_db=24.0):
        self.n, self.dur, self.ks, self.seed0 = n, dur, tuple(ks), seed0
        self.lo, self.hi = offset_range
        # `levels`:
        #   equal    -- every source at the same RMS (what the first fine-tune saw)
        #   authored -- the levels the piece was mixed at
        #   random   -- each source attenuated by U(0, level_range_db) dB below the
        #               loudest. The evaluation found a 19 dB median spread in real
        #               instants and a -5.25 dB head penalty for it, so 24 dB of
        #               training spread covers the measured range with headroom
        #               rather than being a number we liked.
        self.mixing, self.levels = mixing, levels
        self.level_range_db = level_range_db
        self.session = None
        if mixing == "session":
            self.session = json.load(open(SESSION_INDEX))
        self.kept = {r["id"]: r for r in json.load(open(SPLIT))["kept"]
                     if r["group"] == "dialogue"}
        self.calib = {r["id"]: r for r in json.load(open(CALIB))["rows"]}
        ids = json.load(open(split))[side]
        self.ids = [i for i in ids if i in self.kept and i in self.calib]
        if len(self.ids) < max(self.ks):
            raise SystemExit(f"{side} side has {len(self.ids)} scenes, need {max(self.ks)}")
        self.n_ctrl = int(dur * CTRL_FPS) + 1

    def __len__(self):
        return self.n

    def _build(self, rng):
        k = int(rng.choice(self.ks))
        if self.mixing == "session":
            got = draw_session(self.session, self.ids, k, self.dur, rng)
            if got is None:
                return None
            ids, offs = got[0], got[1]
        else:
            ids = [int(i) for i in rng.choice(self.ids, size=k, replace=False)]
            offs = [float(rng.uniform(self.lo, self.hi))] * k
        parts = [load_scene(self.kept[int(i)], self.calib[int(i)]["g"], self.dur, float(o))
                 for i, o in zip(ids, offs)]
        if any(p is None for p in parts):
            return None
        rms = [float(np.sqrt(np.mean(p["hoa"][:, 0] ** 2))) for p in parts]
        if min(rms) < 1e-6:
            return None
        if self.levels == "authored":
            scale = [1.0] * k
        elif self.levels == "random":
            att = rng.uniform(0.0, self.level_range_db, size=k)
            att[int(rng.integers(k))] = 0.0        # one source is always the loudest
            scale = [(rms[0] / r) * float(10 ** (-a / 20)) for r, a in zip(rms, att)]
        else:
            scale = [rms[0] / r for r in rms]
        mix = sum(p["hoa"] * s for p, s in zip(parts, scale))
        dry = np.stack([p["dry"][: len(mix)] * s for p, s in zip(parts, scale)])
        if not (np.isfinite(mix).all() and np.isfinite(dry).all()):
            return None
        az = np.stack([to_ctrl(p["az"], self.n_ctrl) for p in parts])
        el = np.stack([to_ctrl(p["el"], self.n_ctrl) for p in parts])
        return k, mix, dry, az, el

    def __getitem__(self, i):
        # a failed draw must not return a different-shaped item, so retry with a
        # derived seed rather than falling through to a neighbour's index
        for attempt in range(24):
            rng = np.random.default_rng((self.seed0 + i) * 977 + attempt)
            got = self._build(rng)
            if got is not None:
                break
        else:
            raise RuntimeError(f"item {i}: no usable real mixture in 24 draws")
        k, mix, dry, az, el = got
        pad = K_MAX - k
        # pad the source axis to k_max exactly like SceneDataset: the loss reads
        # `valid` and ignores the padded slots
        dry_p = np.concatenate([dry, np.zeros((pad, dry.shape[1]))], 0) if pad else dry
        az_p = np.concatenate([az, np.full((pad, self.n_ctrl), np.nan)], 0) if pad else az
        el_p = np.concatenate([el, np.full((pad, self.n_ctrl), np.nan)], 0) if pad else el
        valid = np.array([1.0] * k + [0.0] * pad, dtype=np.float32)
        return {
            "mixture": torch.from_numpy(mix.T.copy()).float(),      # (C, T)
            "dry": torch.from_numpy(dry_p).float(),                 # (K_MAX, T)
            "valid": torch.from_numpy(valid),
            "az": torch.from_numpy(az_p).float(),
            "el": torch.from_numpy(el_p).float(),
            "k": k,
        }
