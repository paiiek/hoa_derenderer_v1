#!/usr/bin/env python
"""Recover SESSION time, so the mixtures stop being ours.

The evaluation's biggest admitted weakness was that we summed scenes: the
components were real renders but the co-occurrence was invented. That framing
was based on a misreading of what the corpus is. It is not a set of independent
scenes. `annotations.xlsx` says DIALOGUE and EXPEDITION are two multitrack
MUSICAL PIECES -- "Kick", "Snare", "Bell Pattern 1", "Piano", 110 tracks in
DIALOGUE -- each track rendered separately to HOA along its own trajectory. The
"full mix" folder that would hold their sum is empty, both here and on the
remote (verified, 1086 remote entries, zero full-mix files).

So the simultaneous scene exists; it was just never shipped. It can be rebuilt,
because `sync logs/<id>_log.csv` is invertible. Its columns are named "Removed
Audio Start/End" but the intervals it lists are the ones KEPT: their total
length equals the file's duration exactly (track 1: 44 intervals, 125.8 s, file
125.79 s; track 3: 48 intervals, 19.5 s, file 19.53 s). They are in SESSION
time, and the file is their concatenation. That gives an exact map

    session time  <->  file offset

per track, and therefore a way to ask "what was playing at 01:12 of the piece,
and where in each track's file does that instant live?"

A mixture built that way is the piece as it was authored: real simultaneity,
real relative levels, real trajectories. Nothing about the co-occurrence is ours.

    python3 tools/b6_session_index.py --report
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import numpy as np

LOGS = ("/home/seung/amb_dataset/dml_download/01.REFINED DATA/DIALOGUE/"
        "PRE_PROCESSED/sync logs")
OUT = "data/splits/dml_session_index.json"


def load_track_map(path):
    """[(session_start, session_end, file_start)] for one track, in seconds.

    The file is the concatenation of the kept intervals in the order listed, so
    the file offset of an interval is the cumulative length of the ones before.
    """
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    segs, cursor = [], 0.0
    for r in rows:
        s = float(r["Removed Audio Start (s)"])
        e = float(r["Removed Audio End (s)"])
        if e <= s:
            continue
        segs.append((s, e, cursor))
        cursor += e - s
    return segs, cursor


def session_to_file(segs, t, dur):
    """File offset for a window [t, t+dur] of session time, or None if the window
    is not fully inside ONE kept interval (a window that straddles a cut is a
    splice, and a splice is not a real observation)."""
    for s, e, off in segs:
        if s <= t and t + dur <= e:
            return off + (t - s)
    return None


def build(logs=LOGS):
    index = {}
    for path in sorted(glob.glob(os.path.join(logs, "*_log.csv"))):
        sid = int(os.path.basename(path).split("_")[0])
        segs, total = load_track_map(path)
        if segs:
            index[sid] = {"segs": segs, "file_len": total,
                          "session_end": max(e for _, e, _ in segs)}
    return index


def active_at(index, t, dur, ids=None):
    """{track id: file offset} for every track playing across [t, t+dur]."""
    out = {}
    for sid, rec in index.items():
        if ids is not None and sid not in ids:
            continue
        off = session_to_file(rec["segs"], t, dur)
        if off is not None:
            out[sid] = off
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dur", type=float, default=4.0)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    index = build()
    span = max(r["session_end"] for r in index.values())
    print(f"{len(index)} tracks, session spans {span:.1f} s "
          f"({span / 60:.1f} min)")

    # how many tracks are simultaneously present, as a function of session time
    grid = np.arange(0.0, span - args.dur, 1.0)
    counts = np.array([len(active_at(index, float(t), args.dur)) for t in grid])
    print(f"tracks simultaneously playing over a {args.dur:.0f} s window: "
          f"median {np.median(counts):.0f}, p10 {np.percentile(counts, 10):.0f}, "
          f"p90 {np.percentile(counts, 90):.0f}, max {counts.max()}")
    print(f"session time with >= 2 tracks: {(counts >= 2).mean():.1%}; "
          f">= 3: {(counts >= 3).mean():.1%}")

    with open(args.out, "w") as fh:
        json.dump({"dur": args.dur, "session_span": span,
                   "tracks": {str(k): {"segs": v["segs"], "file_len": v["file_len"]}
                              for k, v in index.items()}}, fh)
    print(f"wrote {args.out}")

    if args.report:
        import soundfile as sf
        H = ("/home/seung/amb_dataset/dml_download/01.REFINED DATA/DIALOGUE/"
             "PRE_PROCESSED/hoa")
        bad = []
        for sid, rec in list(index.items()):
            p = f"{H}/{sid}.wav"
            if not os.path.exists(p):
                continue
            d = sf.info(p).duration
            if abs(d - rec["file_len"]) > 0.05:
                bad.append((sid, round(d, 3), round(rec["file_len"], 3)))
        print(f"tracks whose file duration disagrees with the log by >50 ms: "
              f"{len(bad)}{'' if not bad else ' ' + str(bad[:8])}")


if __name__ == "__main__":
    main()
