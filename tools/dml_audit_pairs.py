#!/usr/bin/env python
"""B1 -- what of the received AMBISONIC-DML is actually usable, per scene.

The download is done; this answers the questions the PLAN owes before any
held-out split exists:

  * channels / sample rate / length of every refined wav (36ch @ 48 kHz claimed)
  * which scene ids have a COMPLETE triple (dry, hoa, movement csv). The 30
    absent `DIALOGUE/ORIGINAL/hoa/*.wav` mean some scenes are dry-only, and a
    scene missing either half of the pair cannot enter the split.
  * dry vs hoa length agreement, and audio length vs trajectory time span

It reports; it does not delete or move anything. Output: a JSON dump plus a
markdown table on stdout.

    python3 tools/dml_audit_pairs.py [--out runs/dml_audit.json] [--limit N]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict

import soundfile as sf

ROOT = os.path.expanduser("~/amb_dataset/dml_download/01.REFINED DATA")

# (label, directory). The two categories spell PRE_PROCESSED differently on
# disk -- that inconsistency is the dataset's, not ours.
GROUPS = [
    ("dialogue/original", "DIALOGUE/ORIGINAL"),
    ("dialogue/pre_processed", "DIALOGUE/PRE_PROCESSED"),
    ("expedition/original", "EXPEDITION/ORIGINAL"),
    ("expedition/pre_processed", "EXPEDITION/PRE-PROCESSED"),
]


def ids(d: str, ext: str) -> dict:
    """{scene id: path} for `<id>.<ext>` files. Non-numeric names are reported."""
    out, odd = {}, []
    if not os.path.isdir(d):
        return out, odd
    for n in sorted(os.listdir(d)):
        stem, e = os.path.splitext(n)
        if e.lower() != ext:
            continue
        if re.fullmatch(r"\d+", stem):
            out[int(stem)] = os.path.join(d, n)
        else:
            odd.append(n)
    return out, odd


def info(path: str) -> dict:
    try:
        i = sf.info(path)
        return {"ch": i.channels, "sr": i.samplerate,
                "sec": round(i.frames / i.samplerate, 3), "err": None}
    except Exception as e:                              # a file we cannot read is a finding
        return {"ch": None, "sr": None, "sec": None, "err": str(e)[:120]}


def csv_span(path: str) -> dict:
    """Play-time span of one OSC capture. Kept independent of spatial/trajectory.py
    on purpose: this audits the files as they are, before any parsing policy."""
    t = []
    try:
        with open(path, newline="", encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh):
                v = (row.get("Play Time") or "").strip()
                try:
                    t.append(float(v))
                except ValueError:
                    pass
    except Exception as e:
        return {"rows": 0, "span": None, "err": str(e)[:120]}
    if not t:
        return {"rows": 0, "span": None, "err": "no parseable Play Time"}
    return {"rows": len(t), "span": round(max(t) - min(t), 3), "err": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/dml_audit.json")
    ap.add_argument("--limit", type=int, default=0, help="scenes per group, for a smoke run")
    args = ap.parse_args()

    report = {}
    for label, rel in GROUPS:
        base = os.path.join(ROOT, rel)
        dry, odd_d = ids(os.path.join(base, "dry"), ".wav")
        hoa, odd_h = ids(os.path.join(base, "hoa"), ".wav")
        mov, odd_m = ids(os.path.join(base, "movements"), ".csv")

        both = sorted(set(dry) & set(hoa))
        triple = sorted(set(both) & set(mov))
        scenes = triple[: args.limit] if args.limit else triple

        rows, mism, bad = [], [], []
        for i in scenes:
            d, h = info(dry[i]), info(hoa[i])
            c = csv_span(mov[i])
            r = {"id": i, "dry": d, "hoa": h, "mov": c}
            if d["err"] or h["err"] or c["err"]:
                bad.append(r)
            elif d["sec"] is not None and h["sec"] is not None and abs(d["sec"] - h["sec"]) > 0.05:
                mism.append(r)
            rows.append(r)

        ok = [r for r in rows if not r["dry"]["err"] and not r["hoa"]["err"]]
        report[label] = {
            "counts": {"dry": len(dry), "hoa": len(hoa), "movements": len(mov),
                       "dry+hoa": len(both), "dry+hoa+mov": len(triple),
                       "inspected": len(rows)},
            "dry_only": sorted(set(dry) - set(hoa)),
            "hoa_only": sorted(set(hoa) - set(dry)),
            "pair_without_movement": sorted(set(both) - set(mov)),
            "non_numeric_names": {"dry": odd_d, "hoa": odd_h, "movements": odd_m},
            "hoa_channels": sorted({r["hoa"]["ch"] for r in ok}),
            "hoa_rates": sorted({r["hoa"]["sr"] for r in ok}),
            "dry_channels": sorted({r["dry"]["ch"] for r in ok}),
            "dry_rates": sorted({r["dry"]["sr"] for r in ok}),
            "length_mismatch": [{"id": r["id"], "dry": r["dry"]["sec"], "hoa": r["hoa"]["sec"]}
                                for r in mism],
            "unreadable": [{"id": r["id"], "dry": r["dry"]["err"], "hoa": r["hoa"]["err"],
                            "mov": r["mov"]["err"]} for r in bad],
            "rows": rows,
        }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1)

    print("| group | dry | hoa | mov | dry+hoa | +mov | hoa ch | hoa sr | dry ch | dry sr | len mismatch | unreadable |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for label, r in report.items():
        c = r["counts"]
        print(f"| {label} | {c['dry']} | {c['hoa']} | {c['movements']} | {c['dry+hoa']} | "
              f"{c['dry+hoa+mov']} | {r['hoa_channels']} | {r['hoa_rates']} | "
              f"{r['dry_channels']} | {r['dry_rates']} | {len(r['length_mismatch'])} | "
              f"{len(r['unreadable'])} |")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
