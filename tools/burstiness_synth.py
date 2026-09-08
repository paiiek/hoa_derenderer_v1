#!/usr/bin/env python3
"""EX-5: does the burst -> gain MECHANISM transfer to the synthetic conditions?

`tools/burstiness.py` showed on the real tuning split that the soft weight's
dB gain sits in the windows where the hard gate produced a >= 1 s burst of
>20 deg error, and that soft removes most of those bursts. `synth_softhard.py`
showed the SIGN reproduces on two synthetic conditions. This joins the two:
replay the same held-out synthetic scenes (same seeds), keep the per-frame
error series of the hard and soft linkers, and split the per-window dB gains
already in `runs/synth_softhard.json` by whether the hard arm burst.
Front end + linkers only; no separator is re-run, no test split is touched.

    python3 tools/burstiness_synth.py --out runs/synth_burstiness.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import b4_real_eval as B                                   # noqa: E402
from burstiness import error_series, stats, BAD_DEG        # noqa: E402
from model.dataset import SceneDataset                     # noqa: E402


def boot(d, n=10000, seed=0):
    rs = np.random.default_rng(seed)
    if len(d) == 0:
        return [float("nan")] * 3
    s = d[rs.integers(0, len(d), (n, len(d)))].mean(1)
    return [float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", default="runs/synth_softhard.json")
    ap.add_argument("--order", type=int, default=5)
    ap.add_argument("--burst-s", type=float, default=1.0)
    ap.add_argument("--out", default="runs/synth_burstiness.json")
    args = ap.parse_args()
    S = json.load(open(args.synth))
    seed0, n = S["seed0"], max(r["i"] for r in S["rows"]) + 1
    gains = {(r["cond"], r["i"]): r for r in S["rows"]}
    conds = {"mixed": SceneDataset(n, order=args.order, seed0=seed0),
             "room": SceneDataset(n, order=args.order, seed0=seed0 + 10 ** 6,
                                  drr_db=(10.0, 0.0), room=(6.0, 5.0, 3.0))}
    fps = 50.0
    burst_frames = int(round(args.burst_s * fps))
    rows = []
    for tag, ds in conds.items():
        n_ctrl = int(round(ds.dur * fps)) + 1
        for i in range(len(ds)):
            if (tag, i) not in gains:
                continue
            it = ds[i]
            k = int(it["k"])
            mix = it["mixture"].numpy().T
            az_ref, el_ref = it["az"][:k].numpy(), it["el"][:k].numpy()
            row = {"cond": tag, "i": i, "k": k,
                   "d_si_sdr": gains[(tag, i)]["soft"]["si_sdr"] - gains[(tag, i)]["hard"]["si_sdr"]}
            ok = True
            for arm, tracker in (("hard", "gate"), ("soft", "soft")):
                cl = B.classic_tracks(mix, k, args.order, n_ctrl, tracker=tracker, spec="nbmusic")
                if cl is None:
                    ok = False
                    break
                az_c, el_c, _ = cl
                e = error_series(az_ref, el_ref, az_c, el_c)
                row[arm] = stats(e)
                # consistency with the separator run's own angle (same code path)
                row[arm]["deg_check"] = float(B.frame_hungarian_deg(az_ref, el_ref, az_c, el_c)
                                              - gains[(tag, i)][arm]["deg"])
            if not ok:
                continue
            rows.append(row)
            print(f"[{tag} {i:3d}] k={k} d {row['d_si_sdr']:+5.2f} hard run {row['hard']['longest_bad_run']:3d} "
                  f"soft run {row['soft']['longest_bad_run']:3d} chk {row['hard']['deg_check']:+.3f}", flush=True)
    out = {"burst_frames": burst_frames, "bad_deg": BAD_DEG, "rows": rows, "summary": {}}
    for tag in ("mixed", "room", "all"):
        sub = [r for r in rows if tag == "all" or r["cond"] == tag]
        d = np.array([r["d_si_sdr"] for r in sub])
        hr = np.array([r["hard"]["longest_bad_run"] for r in sub])
        sr = np.array([r["soft"]["longest_bad_run"] for r in sub])
        burst = hr >= burst_frames
        chk = max(abs(r[a]["deg_check"]) for r in sub for a in ("hard", "soft"))
        s = {"n": len(sub), "max_deg_check": chk,
             "n_burst": int(burst.sum()),
             "gain_burst": boot(d[burst]), "gain_else": boot(d[~burst]),
             "soft_removes_burst": int((sr[burst] < burst_frames).sum()),
             "run_paired_frames": boot((sr - hr).astype(float)),
             "rho_run_gain": float(np.corrcoef(sr - hr, d)[0, 1]),
             "rho_median_gain": float(np.corrcoef(
                 np.array([r["soft"]["median"] - r["hard"]["median"] for r in sub]), d)[0, 1]),
             "jitter_hard": float(np.mean([r["hard"]["jitter"] for r in sub])),
             "jitter_soft": float(np.mean([r["soft"]["jitter"] for r in sub]))}
        out["summary"][tag] = s
        print(tag, json.dumps(s))
    json.dump(out, open(args.out, "w"))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
