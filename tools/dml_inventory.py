#!/usr/bin/env python
"""S0 gate: inventory + integrity of the AMBISONIC-DML download.

Why this exists: the download's own `fetch.py --verify` reported `ok=0
missing=998` on a tree with 249 real files. That was a false negative, not data
loss -- the folder ships THREE mutually inconsistent path conventions:

    SHA256SUMS   01.REFINED_DATA/DIALOGUE/ORIGINAL_DATA/dry/1.wav
    Drive tree   01.REFINED DATA/DIALOGUE/ORIGINAL/dry/1.wav
    MANIFEST     02.RAW_DATA/... (underscore) vs on-disk '02.RAW DATA'

plus a typo directory (`01.HOA_Redner` vs `01.HOA_Render`). `norm()` below is
the single authority that reconciles them; nothing else in the project may
re-derive a path mapping.

Usage
    python tools/dml_inventory.py                 # inventory only (fast)
    python tools/dml_inventory.py --hash          # + SHA256 every present file
    python tools/dml_inventory.py --emit-missing  # write refetch worklist
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.expanduser("~/amb_dataset/dml_download")


def norm(p: str) -> str:
    """Canonical key for one dataset file, from any of the three conventions."""
    p = p.strip().lstrip("*").replace(" ", "_")
    p = p.replace("ORIGINAL_DATA", "ORIGINAL")
    p = p.replace("PRE-PROCESSED_DATA", "PRE_PROCESSED")
    p = p.replace("PRE-PROCESSED", "PRE_PROCESSED")
    p = p.replace("HOA_Redner", "HOA_Render")       # upstream typo
    return p


def load_sums(root):
    path = os.path.join(root, "SHA256SUMS")
    if not os.path.exists(path):
        return {}
    out = {}
    for line in open(path):
        digest, _, name = line.strip().partition("  ")
        if digest and name:
            out[norm(name)] = digest
    return out


def load_filelist(root):
    path = os.path.join(root, "_filelist.json")
    if not os.path.exists(path):
        return {}
    return {norm(e["path"]): (e["id"], e["path"])
            for e in json.load(open(path))}


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--hash", action="store_true",
                    help="SHA256 every present file (slow: ~46 GB and up)")
    ap.add_argument("--emit-missing", action="store_true",
                    help="write _refetch.json = missing files with Drive ids")
    args = ap.parse_args()

    sums = load_sums(args.root)
    flist = load_filelist(args.root)
    if not flist:
        print("no _filelist.json -- nothing to inventory", file=sys.stderr)
        return 1

    present, missing, empty = {}, [], []
    for key, (fid, real) in flist.items():
        p = os.path.join(args.root, real)
        if not os.path.exists(p):
            missing.append(key)
        elif os.path.getsize(p) == 0:
            empty.append(key)
        else:
            present[key] = p

    print(f"manifest        {len(flist)}")
    print(f"SHA256SUMS      {len(sums)}  "
          f"(covers {len(set(sums) & set(flist))} of the manifest)")
    print(f"present         {len(present)}")
    print(f"missing         {len(missing)}")
    print(f"zero-byte       {len(empty)}")

    # what the paper actually needs: audio, by split
    def kind(k):
        head = k.split("/")[0]
        return head if k.endswith(".wav") else None
    for head in ("01.REFINED_DATA", "02.RAW_DATA"):
        hv = sum(1 for k in present if kind(k) == head)
        mi = sum(1 for k in missing if kind(k) == head)
        print(f"  wav {head:<16} present {hv:4d}   missing {mi:4d}")

    uncovered = sorted(set(present) - set(sums))
    if uncovered:
        print(f"\n{len(uncovered)} present files have NO checksum "
              f"(cannot be verified): e.g.")
        for u in uncovered[:5]:
            print("   ", u)

    rc = 0
    if args.hash:
        ok = bad = 0
        bad_list = []
        for i, (key, p) in enumerate(sorted(present.items()), 1):
            if key not in sums:
                continue
            if sha256(p) == sums[key]:
                ok += 1
            else:
                bad += 1
                bad_list.append(key)
            if i % 25 == 0:
                print(f"  hashed {i}/{len(present)} ok={ok} corrupt={bad}",
                      flush=True)
        print(f"\nintegrity: ok={ok} corrupt={bad}")
        for b in bad_list[:20]:
            print("  CORRUPT", b)
        if bad_list:
            json.dump(bad_list, open(os.path.join(args.root, "_corrupt.json"),
                                     "w"), indent=1)
            rc = 2

    if args.emit_missing:
        work = [{"id": flist[k][0], "path": flist[k][1]}
                for k in missing + empty]
        out = os.path.join(args.root, "_refetch.json")
        json.dump(work, open(out, "w"), indent=1)
        print(f"\nwrote {out}  ({len(work)} files to refetch)")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
