#!/usr/bin/env python3
"""Copy a small Slakh2100 stem subset into the repo as 16 kHz mono WAV.

Slakh2100 stems are MIDI-synthesised instrument renders (not recordings); they
are used here only as a *second stem domain* for the synthetic production forest
(`tools/synth_forest.py`, production P10), never as a second real corpus.

Source (READ ONLY, another user's directory):
    /data1/esshin/slakh2100/slakh2100_flac_redux/train/TrackXXXXX/stems/*.flac
Only the Slakh TRAIN split is opened.

    python3 tools/prep_slakh_stems.py --tracks 30 --stems 5 --secs 60
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SRC = "/data1/esshin/slakh2100/slakh2100_flac_redux/train"
DST = "data/slakh_stems"
SR = 16000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", type=int, default=30)
    ap.add_argument("--stems", type=int, default=5)
    ap.add_argument("--secs", type=float, default=60.0)
    ap.add_argument("--out", default=DST)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    tracks = sorted(os.listdir(SRC))[:a.tracks]
    n_out = 0
    for tr in tracks:
        sd = os.path.join(SRC, tr, "stems")
        if not os.path.isdir(sd):
            continue
        kept = 0
        for fn in sorted(os.listdir(sd)):
            if kept >= a.stems:
                break
            if not fn.endswith(".flac"):
                continue
            x, fs = sf.read(os.path.join(sd, fn), dtype="float32", always_2d=False)
            if x.ndim > 1:
                x = x.mean(1)
            x = np.asarray(x, dtype=np.float64)
            if not np.isfinite(x).all():
                continue
            m = int(a.secs * fs)               # trim at native rate first
            if len(x) > m:                     # loudest contiguous window
                c = np.concatenate([[0.0], np.cumsum(x ** 2)])
                o = int(np.argmax(c[m:] - c[:-m]))
                x = x[o:o + m]
            if fs != SR:
                g = np.gcd(int(fs), SR)
                x = resample_poly(x, SR // g, fs // g)
            if float(np.sqrt(np.mean(x ** 2))) < 1e-4:
                continue                        # silent / unrendered stem
            p = os.path.join(a.out, f"{tr}_{fn[:-5]}.wav")
            sf.write(p, x.astype(np.float32), SR, subtype="FLOAT")
            kept += 1
            n_out += 1
    print(f"wrote {n_out} stems to {a.out}")


if __name__ == "__main__":
    main()
