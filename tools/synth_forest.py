#!/usr/bin/env python3
"""Is the SIGN of the soft-association gain stable across several synthetic
"productions" with different stem statistics? (reviewer objection: n = 1 production)

X23 (`tools/synth_softhard.py`) already showed the sign survives in TWO synthetic
acoustic conditions. The remaining reviewer objection is about the *content*: one
real production means one set of stem statistics. This sweeps a small grid of
synthetic productions -- stem source (synthetic harmonic / white-ish noise / real
DIALOGUE dry speech from the TRAIN split only), per-source level spread, source
count, trajectory speed, room-on/off -- and reports one paired row per production
so they can be drawn as a forest plot.

Everything downstream of the scene is the frozen pipeline: narrowband MUSIC front
end, the same two linkers (hard 20 deg gate vs soft Cauchy c = 20 deg), the same
separator checkpoint, k known, `b4_real_eval.score_arm`.

NO held-out/test data is read: synthetic seeds are held out from training seeds,
and the speech stem pool is restricted to `data/splits/dml_scene_split.json`'s
TRAIN ids.

    python3 tools/synth_forest.py --device cuda:0 --n 60 --out runs/synth_forest.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import b4_real_eval as B                                   # noqa: E402
from data.synth import (                                   # noqa: E402
    ReverbSpec, SourceSpec, correlated_stems, random_walk_trajectory,
    structured_stems, synthesise_scene,
)
from model.dataset import CTRL, SR, SceneDataset           # noqa: E402
from model.separator import TrajectorySeparator            # noqa: E402

SPLIT = "data/splits/dml_scene_split.json"
SLAKH = "data/slakh_stems"
PAIRS = "data/splits/dml_pairs.json"


# ---------------------------------------------------------------- speech pool
def train_speech_pool(sr=SR, max_files=24):
    """Dry DIALOGUE stems from TRAIN scenes only, resampled to `sr`.

    The split file is the single authority for which scenes are train; test and
    val ids are never opened.
    """
    import soundfile as sf
    from scipy.signal import resample_poly

    split = json.load(open(SPLIT))
    train_ids = set(int(i) for i in split["train"])
    kept = json.load(open(PAIRS))["kept"]
    out = []
    for row in kept:
        if row.get("group") != "dialogue" or int(row["id"]) not in train_ids:
            continue
        try:
            x, fs = sf.read(row["dry"], dtype="float32", always_2d=False)
        except Exception:
            continue
        if x.ndim > 1:
            x = x.mean(1)
        if fs != sr:
            g = np.gcd(int(fs), int(sr))
            x = resample_poly(x, sr // g, fs // g)
        x = np.asarray(x, dtype=np.float64)
        if not np.isfinite(x).all() or float(np.sqrt(np.mean(x ** 2))) <= 0:
            continue
        out.append(x)
        if len(out) >= max_files:
            break
    if not out:
        raise SystemExit("no train speech stems found")
    return out


def music_pool(d=SLAKH, max_files=24):
    """MIDI-synthesised Slakh2100 instrument stems (train split), 16 kHz mono.

    Prepared by `tools/prep_slakh_stems.py`. These are renders, not recordings.
    """
    import soundfile as sf

    files = sorted(f for f in os.listdir(d) if f.endswith(".wav"))
    if len(files) > max_files:                # stride so all tracks contribute
        files = [files[int(round(i * (len(files) - 1) / (max_files - 1)))]
                 for i in range(max_files)]
    out = []
    for fn in files:
        x, fs = sf.read(os.path.join(d, fn), dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(1)
        assert fs == SR, (fn, fs)
        x = np.asarray(x, dtype=np.float64)
        if np.isfinite(x).all() and float(np.sqrt(np.mean(x ** 2))) > 0:
            out.append(x)
    if not out:
        raise SystemExit(f"no slakh stems in {d}")
    return out


def speech_stems(pool, k, n, rng):
    """`k` unit-power excerpts, each with real energy, from distinct files."""
    idx = rng.permutation(len(pool))[:k] if len(pool) >= k else \
        rng.integers(0, len(pool), k)
    out = []
    for j in idx:
        x = pool[int(j)]
        best = None
        for _ in range(12):                       # reject near-silent excerpts
            if len(x) <= n:
                s = np.pad(x, (0, n - len(x)))
            else:
                o = int(rng.integers(0, len(x) - n))
                s = x[o:o + n]
            p = float(np.sqrt(np.mean(s ** 2)))
            if best is None or p > best[1]:
                best = (s, p)
            if p > 1e-3:
                break
        s, p = best
        out.append(s / p if p > 0 else s)
    return out


# ------------------------------------------------------------------- scenes
class ForestScenes(SceneDataset):
    """`SceneDataset` with the three production knobs it does not expose.

    Subclassed rather than edited into the core so no frozen arm's data path
    changes: `stem_kind`, per-source `level_spread_db`, and `speed_deg_s`.
    """

    def __init__(self, *a, stem_kind="harm", level_spread_db=0.0,
                 speed_deg_s=25.0, pool=None, **kw):
        super().__init__(*a, **kw)
        self.stem_kind = stem_kind
        self.level_spread_db = float(level_spread_db)
        self.speed_deg_s = float(speed_deg_s)
        self.pool = pool
        if stem_kind in ("speech", "music") and pool is None:
            raise ValueError("stem_kind='speech' needs a pool")

    def _stems(self, k, n, rho, seed):
        rng = np.random.default_rng(seed * 977)
        if self.stem_kind == "harm":
            return structured_stems(k, n, rho, rng, self.sr)
        if self.stem_kind == "noise":
            return correlated_stems(k, n, rho, rng)
        if self.stem_kind in ("speech", "music"):
            return speech_stems(self.pool, k, n, rng)   # generic excerpt picker
        raise ValueError(self.stem_kind)

    def __getitem__(self, i):
        seed = self.seed0 + int(i)
        k, rho, drr = self._draw(seed)
        n_ctrl = int(round(self.dur * CTRL)) + 1
        n = int(round((n_ctrl - 1) / CTRL * self.sr)) + 1

        stems = self._stems(k, n, rho, seed)
        grng = np.random.default_rng(seed * 6151 + 5)
        if self.level_spread_db > 0:
            g = grng.uniform(-self.level_spread_db / 2.0,
                             self.level_spread_db / 2.0, size=k)
            stems = [s * (10.0 ** (gi / 20.0)) for s, gi in zip(stems, g)]
        else:
            g = np.zeros(k)

        specs = []
        for j in range(k):
            rng = np.random.default_rng(seed * 100 + j)
            t, az, el, dist = random_walk_trajectory(
                self.dur, CTRL, rng, speed_deg_s=self.speed_deg_s)
            specs.append(SourceSpec(dry=stems[j], az_deg=az, el_deg=el,
                                    dist=dist, t_ctrl=t, label=f"s{j}"))
        reverb = None if drr is None else ReverbSpec(
            t60=self.t60, drr_db=drr, seed=seed, room=self.room,
            absorption=self.absorption, refl_order=self.refl_order,
            early_frac=self.early_frac)
        scene = synthesise_scene(specs, self.sr, order=self.order, reverb=reverb)

        T = scene.mixture.shape[0]
        dry = np.zeros((self.k_max, T), dtype=np.float32)
        az = np.full((self.k_max, n_ctrl), np.nan, dtype=np.float32)
        el = np.full((self.k_max, n_ctrl), np.nan, dtype=np.float32)
        for j in range(k):
            dry[j] = scene.dry[j][:T]
            az[j] = specs[j].az_deg[:n_ctrl]
            el[j] = specs[j].el_deg[:n_ctrl]
        return {"mixture": torch.from_numpy(scene.mixture.T.astype(np.float32)),
                "dry": torch.from_numpy(dry),
                "az": torch.from_numpy(az), "el": torch.from_numpy(el),
                "k": k, "rho": rho, "gains_db": [float(v) for v in g],
                "drr": -99.0 if drr is None else float(drr)}


# ---------------------------------------------------------------- production
def boot_mean(d, n=10000, seed=0):
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(d), (n, len(d)))
    s = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def run(ds, sep, device, order, tag):
    n_ctrl = int(round(ds.dur * CTRL)) + 1
    rows = []
    for i in range(len(ds)):
        it = ds[i]
        k = int(it["k"])
        mix = it["mixture"].numpy().T
        m = it["mixture"].unsqueeze(0).to(device)
        dry_t = it["dry"][:k].unsqueeze(0).to(device)
        az_ref, el_ref = it["az"][:k].numpy(), it["el"][:k].numpy()
        row = {"i": i, "k": k, "rho": it["rho"], "drr": it["drr"],
               "gains_db": it["gains_db"], "prod": tag}
        ok = True
        for arm, tracker in (("hard", "gate"), ("soft", "soft")):
            cl = B.classic_tracks(mix, k, order, n_ctrl, tracker=tracker,
                                  spec="nbmusic")
            if cl is None:
                ok = False
                break
            az_c, el_c, _ = cl
            with torch.no_grad():
                y = sep.separate(m,
                                 torch.from_numpy(az_c).float().unsqueeze(0).to(device),
                                 torch.from_numpy(el_c).float().unsqueeze(0).to(device),
                                 m.shape[-1])
            row[arm] = B.score_arm(y, dry_t, k)
            row[arm]["deg"] = B.frame_hungarian_deg(az_ref, el_ref, az_c, el_c)
        if not ok:
            continue
        rows.append(row)
        d = row["soft"]["si_sdr"] - row["hard"]["si_sdr"]
        print(f"[{tag} {i:3d}] k={k} drr={row['drr']:6.1f} hard {row['hard']['si_sdr']:6.2f} "
              f"soft {row['soft']['si_sdr']:6.2f} d {d:+5.2f} | "
              f"deg {row['hard']['deg']:5.1f}->{row['soft']['deg']:5.1f}", flush=True)
    return rows


def summarise(rows):
    d = np.array([r["soft"]["si_sdr"] - r["hard"]["si_sdr"] for r in rows])
    a = np.array([r["soft"]["deg"] - r["hard"]["deg"] for r in rows])
    return {"n": len(rows), "si_sdr_paired_mean": boot_mean(d),
            "si_sdr_paired_median": float(np.median(d)),
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
            "deg_paired_mean": boot_mean(a),
            "hard_arm_median": float(np.median([r["hard"]["si_sdr"] for r in rows])),
            "soft_arm_median": float(np.median([r["soft"]["si_sdr"] for r in rows]))}


# eight productions; seeds are held out from training and disjoint per production
def productions(pool):
    base = dict(stem_kind="harm", level_spread_db=0.0, speed_deg_s=25.0,
                k=(2, 3), drr_db=(None, 10.0, 0.0), room=None)
    P = [
        ("P1_harm_flat", dict(base)),
        ("P2_harm_spread10", dict(base, level_spread_db=10.0)),
        ("P3_harm_spread20", dict(base, level_spread_db=20.0)),
        ("P4_k2", dict(base, level_spread_db=10.0, k=(2,))),
        ("P5_k3", dict(base, level_spread_db=10.0, k=(3,))),
        ("P6_fast", dict(base, level_spread_db=10.0, speed_deg_s=60.0)),
        ("P7_room", dict(base, level_spread_db=10.0, room=(6.0, 5.0, 3.0),
                         drr_db=(10.0, 0.0))),
        ("P8_speech", dict(base, level_spread_db=10.0, stem_kind="speech")),
        ("P9_noise", dict(base, level_spread_db=10.0, stem_kind="noise")),
        ("P10_slakh", dict(base, level_spread_db=10.0, stem_kind="music")),
    ]
    if pool is None:
        P = [p for p in P if p[0] != "P8_speech"]
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sep", default="runs/joint_allcond2/last.pt")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed0", type=int, default=4 * 10 ** 7)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--only", default="", help="comma-separated production tags")
    ap.add_argument("--out", default="runs/synth_forest.json")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.sep, map_location=device, weights_only=False)
    order = ck["sep_args"]["order"]
    sep = TrajectorySeparator(order=order, hidden=ck["sep_args"]["hidden"]).to(device)
    sep.load_state_dict(ck["sep"])
    sep.eval()

    mpool = None
    try:
        mpool = music_pool()
        print(f"slakh pool: {len(mpool)} train music stems", flush=True)
    except Exception as e:                                    # pragma: no cover
        print("slakh pool unavailable:", e, flush=True)

    pool = None
    try:
        pool = train_speech_pool()
        print(f"speech pool: {len(pool)} train dry stems", flush=True)
    except Exception as e:                                    # pragma: no cover
        print("speech pool unavailable:", e, flush=True)

    only = {s for s in args.only.split(",") if s}
    out = {"sep": args.sep, "n": args.n, "seed0": args.seed0,
           "productions": {}, "summary": {}}
    if os.path.exists(args.out):
        prev = json.load(open(args.out))
        out["productions"] = prev.get("productions", {})
        out["summary"] = prev.get("summary", {})

    for p, (tag, cfg) in enumerate(productions(pool)):
        if only and tag not in only:
            continue
        if cfg["stem_kind"] == "music" and mpool is None:
            print("skip", tag, "(no slakh pool)", flush=True)
            continue
        kw = dict(cfg)
        kw.pop("stem_kind"), kw.pop("level_spread_db"), kw.pop("speed_deg_s")
        ds = ForestScenes(args.n, order=order,
                          seed0=args.seed0 + p * 10 ** 5,
                          stem_kind=cfg["stem_kind"],
                          level_spread_db=cfg["level_spread_db"],
                          speed_deg_s=cfg["speed_deg_s"],
                          pool=(mpool if cfg["stem_kind"] == "music" else pool),
                          **kw)
        t0 = time.time()
        rows = run(ds, sep, device, order, tag)
        s = summarise(rows)
        s["cfg"] = {k: (list(v) if isinstance(v, tuple) else v)
                    for k, v in cfg.items()}
        s["seed0"] = args.seed0 + p * 10 ** 5
        s["secs"] = round(time.time() - t0, 1)
        out["productions"][tag] = rows
        out["summary"][tag] = s
        print(tag, json.dumps(s), flush=True)
        json.dump(out, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
