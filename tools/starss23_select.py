#!/usr/bin/env python3
"""Window selection for the STARSS23 association sign check -- METADATA ONLY.

Kept separate from `starss23_assoc.py` so the window list can be computed and
counted for the pre-registration without any audio being read or any DOA being
estimated. Nothing here touches a wav file.

Selection rule (pre-registered):
  * 4 s non-overlapping windows, aligned to the 100 ms metadata frame grid.
  * A window is usable iff the number of simultaneously active sources k is in
    {1, 2} for at least 80 % of its 40 frames, AND the modal k is constant --
    the window's k is that modal value, which is what the known-k front end is
    given. First order supplies a 3-D noise subspace at most, so k <= 2.
  * Frames with k = 0 count against the 80 %.
"""
from __future__ import annotations

import csv
import os
from collections import Counter

FRAME_S = 0.1
WIN_S = 4.0
FR_PER_WIN = int(round(WIN_S / FRAME_S))
MIN_SHARE = 0.8

SPLITS = {"train": ("dev-train-sony", "dev-train-tau"),
          "test": ("dev-test-sony", "dev-test-tau")}


def read_meta(path):
    """frame -> list of (class, source, az_deg, el_deg). Distance is ignored."""
    by_fr = {}
    with open(path, newline="") as fh:
        for row in csv.reader(fh):
            if not row:
                continue
            fr, cls, src = int(row[0]), int(row[1]), int(row[2])
            az, el = float(row[3]), float(row[4])
            by_fr.setdefault(fr, []).append((cls, src, az, el))
    return by_fr


def windows_for_clip(meta_path, dur_frames=None):
    by_fr = read_meta(meta_path)
    if not by_fr:
        return []
    last = max(by_fr) if dur_frames is None else min(max(by_fr), dur_frames - 1)
    out = []
    for w0 in range(0, last + 1 - FR_PER_WIN + 1, FR_PER_WIN):
        ks = [len(by_fr.get(w0 + i, [])) for i in range(FR_PER_WIN)]
        ok = [k for k in ks if k in (1, 2)]
        if len(ok) < MIN_SHARE * FR_PER_WIN:
            continue
        k = Counter(ok).most_common(1)[0][0]
        # the modal k must itself hold for >= 80 % of frames, else the window is
        # a k-transition and "known k" is not defined for it.
        if sum(1 for x in ks if x == k) < MIN_SHARE * FR_PER_WIN:
            continue
        out.append({"start_frame": w0, "k": k,
                    "share": sum(1 for x in ks if x == k) / FR_PER_WIN})
    return out


def enumerate_split(root, split):
    rows = []
    for sub in SPLITS[split]:
        d = os.path.join(root, "metadata_dev", sub)
        for name in sorted(os.listdir(d)):
            if not name.endswith(".csv"):
                continue
            clip = name[:-4]
            for w in windows_for_clip(os.path.join(d, name)):
                rows.append({"subset": sub, "clip": clip, **w})
    return rows


if __name__ == "__main__":
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else "/home/seung/mmhoa/data/starss23"
    for split in ("train", "test"):
        rows = enumerate_split(root, split)
        c = Counter(r["k"] for r in rows)
        print(f"{split:5s} windows={len(rows):5d}  k=1:{c[1]:5d}  k=2:{c[2]:5d}  "
              f"clips={len({r['clip'] for r in rows})}")
