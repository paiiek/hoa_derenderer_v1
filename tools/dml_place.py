#!/usr/bin/env python
"""Move rclone-staged AMBISONIC-DML files onto the manifest's own paths.

The Drive copy we can actually authenticate against (`AMBISONIC_DML`,
1K973oC-0-apIKE833qX2Seh_vSWWdc6E) is a REORGANISED copy of the folder the
original crawl walked -- the link in `DML.md` now resolves to an empty folder.
It adds a fifth path convention on top of the three `dml_inventory.norm()`
already reconciles:

    manifest / SHA256SUMS   02.RAW_DATA/DIALOGUE/01.HOA_Render/...
    this Drive copy         02.RAW_DATA/dialogue/00 HOA Render/...

i.e. lower-cased directory names, spaces for underscores, and a DIFFERENT
numeric prefix on the same directory (00 vs 01). `canon()` below strips the
numeric prefix from DIRECTORY segments only -- never from the filename, because
the refined audio is named `1.wav`, `10.wav`, ... and stripping there would
erase the file's identity.

The staged tree is left in the Drive layout by rclone; this moves each file to
`root/<manifest path>` so that `dml_inventory.py` -- which is the authority on
what is present -- sees it without knowing any of the above. Staging and root
are on one filesystem, so the moves are renames, not copies.

    python tools/dml_place.py --map <tier>_map.json [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dml_inventory import ROOT, load_filelist  # noqa: E402

STAGE = os.path.expanduser("~/amb_dataset/dml_stage")


def canon(p: str) -> str:
    """Convention-free key. Directory segments lose a leading numeric prefix."""
    parts = [x for x in p.split("/") if x]
    out = []
    for i, s in enumerate(parts):
        s = s.strip().lower().replace("-", "_")
        s = re.sub(r"[ ._]+", "_", s)
        if i != len(parts) - 1:                      # directories only
            s = re.sub(r"^\d+_", "", s)
        out.append(s)
    return "/".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True, help="<tier>_map.json: manifest key -> Drive path")
    ap.add_argument("--stage", default=STAGE)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    flist = load_filelist(args.root)
    mapping = json.load(open(args.map))

    moved = skipped = absent = 0
    for key, drive_path in sorted(mapping.items()):
        src = os.path.join(args.stage, drive_path)
        if not os.path.exists(src):
            absent += 1                              # not downloaded yet
            continue
        real = flist[key][1]                         # the manifest's own path
        dst = os.path.join(args.root, real)
        if os.path.exists(dst):
            skipped += 1
            continue
        if args.dry_run:
            moved += 1
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.replace(src, dst)
        moved += 1

    verb = "would move" if args.dry_run else "moved"
    print(f"{verb} {moved}   already in place {skipped}   not staged yet {absent}")
    print(f"\nnow run:  python tools/dml_inventory.py --hash")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
