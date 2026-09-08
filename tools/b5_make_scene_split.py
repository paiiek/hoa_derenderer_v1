#!/usr/bin/env python
"""A scene-disjoint train/test split of the real scenes, for real-data training.

Every real number so far was measured with models trained ONLY on synthetic
scenes, so the whole real pool could be used for evaluation without leakage. The
moment we fine-tune on real mixtures that stops being true, and a mixture built
from scene 12 in training and scene 12 in test is leakage even though the two
windows differ -- the same talker, the same room, the same render.

So the split is by SCENE, not by window, and it is stratified on the one axis we
know splits the pool: 26 of 91 scenes are strictly horizontal (elevation 0 for
the whole scene, verified in `b4_real_eval.gain_fallback`). An unstratified draw
could hand the test side most of them and turn a coverage accident into a
result.

    python3 tools/b5_make_scene_split.py --test-frac 0.35
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b4_real_eval import calib_rows  # noqa: E402

SPLIT = "data/splits/dml_pairs.json"
CALIB = "runs/b4_calibration_all.json"
OUT = "data/splits/dml_scene_split.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-frac", type=float, default=0.35)
    ap.add_argument("--val-frac", type=float, default=0.12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    kept = {r["id"]: r for r in json.load(open(SPLIT))["kept"] if r["group"] == "dialogue"}
    rows = calib_rows()
    calib = {r["id"]: r for r in rows if float(np.nanmedian(r["r2"])) >= 0.95}
    horiz = {r["id"] for r in rows if np.isnan(np.asarray(r["g"], float)).any()}
    usable = sorted(set(kept) & set(calib))

    # THREE sides, not two. Choosing a checkpoint on the test side would leak the
    # test set into the reported number even though no test scene was trained on;
    # early stopping is model selection. `val` is carved out of the train side and
    # is what training is allowed to look at.
    rng = np.random.default_rng(args.seed)
    test, val = [], []
    for name, pool in (("horizontal", [i for i in usable if i in horiz]),
                       ("elevated", [i for i in usable if i not in horiz])):
        n_test = int(round(len(pool) * args.test_frac))
        n_val = max(2, int(round(len(pool) * args.val_frac)))
        pick = rng.permutation(pool).tolist()
        test += pick[:n_test]
        val += pick[n_test:n_test + n_val]
        print(f"{name}: {len(pool)} scenes -> {n_test} test, {n_val} val, "
              f"{len(pool) - n_test - n_val} train")
    test = sorted(int(i) for i in test)
    val = sorted(int(i) for i in val)
    train = sorted(int(i) for i in usable if i not in set(test) | set(val))

    obj = {"seed": args.seed, "test_frac": args.test_frac, "val_frac": args.val_frac,
           "note": "scene-disjoint; stratified on horizontal-only vs elevated; "
                   "val is for model selection, test is never looked at in training",
           "train": train, "val": val, "test": test,
           "horizontal_ids": sorted(int(i) for i in horiz)}
    with open(args.out, "w") as fh:
        json.dump(obj, fh, indent=1)
    print(f"train {len(train)} / test {len(test)} scenes -> {args.out}")
    assert not (set(train) & set(test))


if __name__ == "__main__":
    main()
