#!/usr/bin/env python3
"""E: hard-gate vs soft-Cauchy association on STARSS23 real Eigenmike recordings.

Pre-registered in `docs/40_novelty/E_starss23_prereg.md`. Read that first; this
file only executes it. Angular axis only -- STARSS23 ships no dry stems.

    python3 tools/starss23_assoc.py --split train --limit 5 --out runs/e_smoke.json
    python3 tools/starss23_assoc.py --split train --out runs/e_train.json
    python3 tools/starss23_assoc.py --split test  --out runs/e_test.json   # ONCE
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spatial.conventions import angular_error_deg           # noqa: E402
from spatial.doa import narrowband_music_peaks              # noqa: E402
from spatial.tracking import link_frames_gated, link_frames_soft  # noqa: E402
from tools.starss23_select import (FRAME_S, FR_PER_WIN, WIN_S,  # noqa: E402
                                   enumerate_split, read_meta)

SR = 16000          # the paper's rate; STARSS23 is 24 kHz and is resampled
ROOT = "/home/seung/mmhoa/data/starss23"
GATE_DEG = 20.0
LOC_THRESH = 20.0   # SELD-style "localized within" threshold


def frame_hungarian_errs(az_ref, el_ref, az_est, el_est):
    """Per-frame Hungarian-matched angular error, degrees. (k, n) inputs.

    The element-wise sibling of `tools/b4_real_eval.py::frame_hungarian_deg`
    -- same cost, same assignment; the per-frame vector is returned so the
    localized-within-20 share can be read off the same matching.
    """
    ka, n = az_ref.shape
    kb = az_est.shape[0]
    errs = np.full(n, np.nan)
    for f in range(n):
        cost = np.array([[angular_error_deg(az_ref[i, f], el_ref[i, f],
                                            az_est[j, f], el_est[j, f])
                          for j in range(kb)] for i in range(ka)])
        r, c = linear_sum_assignment(np.nan_to_num(cost, nan=180.0))
        errs[f] = float(np.nan_to_num(cost, nan=180.0)[r, c].mean())
    return errs


def window_labels(by_fr, w0, k, t_centres):
    """(k, n_frames) label tracks sampled at the MUSIC frame centres.

    Sources are held in a stable order across the window by their metadata
    source index, so a label track keeps its identity; the Hungarian matching
    then makes estimator ordering free, exactly as in the paper.
    """
    ids = []
    for i in range(FR_PER_WIN):
        for (_cls, src, _az, _el) in by_fr.get(w0 + i, []):
            if src not in ids:
                ids.append(src)
    ids = sorted(ids)
    n = len(t_centres)
    az = np.full((k, n), np.nan)
    el = np.full((k, n), np.nan)
    for j, tc in enumerate(t_centres):
        fr = w0 + int(np.clip(round(tc / FRAME_S - 0.5), 0, FR_PER_WIN - 1))
        ents = by_fr.get(fr, [])
        # keep at most k, preferring the sources that persist across the window
        ents = sorted(ents, key=lambda e: ids.index(e[1]) if e[1] in ids else 99)[:k]
        for s, (_cls, _src, a, e) in enumerate(ents):
            az[s, j], el[s, j] = a, e
    # frames with no label at all: carry the previous label forward, else drop
    return az, el


def run_window(mix, k, by_fr, w0, order=1):
    t, az, el = narrowband_music_peaks(mix, SR, order, k, k_sub=k)
    if len(t) == 0:
        return None
    la, le = window_labels(by_fr, w0, k, t)
    keep = np.isfinite(la).all(0) & np.isfinite(le).all(0)
    if keep.sum() < 5:
        return None
    out = {}
    for name, fn in (("hard", link_frames_gated), ("soft", link_frames_soft)):
        a, e = fn(az.copy(), el.copy(), gate_deg=GATE_DEG)
        errs = frame_hungarian_errs(la[:, keep], le[:, keep],
                                    a.T[:, keep], e.T[:, keep])
        out[name] = {"deg": float(np.nanmedian(errs)),
                     "mean_deg": float(np.nanmean(errs)),
                     "loc20": float(np.mean(errs <= LOC_THRESH))}
    out["n_frames"] = int(keep.sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("train", "test"), required=True)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    wins = enumerate_split(a.root, a.split)
    if a.limit:
        wins = wins[:a.limit]
    rows = []
    cur_clip, mix_full, by_fr = None, None, None
    for n, w in enumerate(wins):
        if w["clip"] != cur_clip:
            wav = os.path.join(a.root, "foa_dev", w["subset"], w["clip"] + ".wav")
            x, sr0 = sf.read(wav, dtype="float64", always_2d=True)
            mix_full = resample_poly(x, SR, sr0, axis=0) if sr0 != SR else x
            by_fr = read_meta(os.path.join(a.root, "metadata_dev", w["subset"],
                                           w["clip"] + ".csv"))
            cur_clip = w["clip"]
        s = int(round(w["start_frame"] * FRAME_S * SR))
        seg = mix_full[s:s + int(WIN_S * SR)]
        if len(seg) < int(WIN_S * SR) * 0.99:
            continue
        r = run_window(seg, w["k"], by_fr, w["start_frame"])
        if r is None:
            continue
        r.update({"clip": w["clip"], "subset": w["subset"],
                  "start_frame": w["start_frame"], "k": w["k"]})
        rows.append(r)
        if n % 100 == 0:
            print(f"  [{n}/{len(wins)}] {w['clip']} f{w['start_frame']} k={w['k']} "
                  f"hard {r['hard']['deg']:5.1f} soft {r['soft']['deg']:5.1f}",
                  flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"split": a.split, "gate_deg": GATE_DEG, "sr": SR,
               "n_windows": len(rows), "rows": rows}, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}  n={len(rows)}")


if __name__ == "__main__":
    main()
