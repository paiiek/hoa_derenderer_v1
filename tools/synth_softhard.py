#!/usr/bin/env python3
"""Does soft > hard association survive a SECOND acoustic condition?

The paper's only corpus is one real production. A reviewer's fair ask is the
SIGN of the effect somewhere else. This is the cheapest honest somewhere else:
our own synthetic renderer (the separator's training distribution), held-out
seeds, narrowband MUSIC front end, the same two linkers, the same separator.
It is labelled synthetic and it is a sign check, not a second headline.

Two sub-conditions, both held-out seeds: the default mix (anechoic / DRR 10 /
DRR 0 with an isotropic tail) and a shoebox room with image-source early
reflections, which is where a peak-holding tracker is off its home ground.

    python3 tools/synth_softhard.py --device cuda:1 --out runs/synth_softhard.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import b4_real_eval as B                                   # noqa: E402
from model.dataset import SceneDataset                     # noqa: E402
from model.separator import TrajectorySeparator            # noqa: E402


def boot_mean(d, n=10000, seed=0):
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(d), (n, len(d)))
    s = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def run(ds, sep, device, order, tag):
    n_ctrl = int(round(ds.dur * 50.0)) + 1
    rows = []
    for i in range(len(ds)):
        it = ds[i]
        k = int(it["k"])
        mix = it["mixture"].numpy().T                      # (T,C)
        m = it["mixture"].unsqueeze(0).to(device)
        dry_t = it["dry"][:k].unsqueeze(0).to(device)
        az_ref, el_ref = it["az"][:k].numpy(), it["el"][:k].numpy()
        row = {"i": i, "k": k, "rho": it["rho"], "drr": it["drr"], "cond": tag}
        ok = True
        for arm, tracker in (("hard", "gate"), ("soft", "soft")):
            cl = B.classic_tracks(mix, k, order, n_ctrl, tracker=tracker, spec="nbmusic")
            if cl is None:
                ok = False
                break
            az_c, el_c, _ = cl
            with torch.no_grad():
                y = sep.separate(m, torch.from_numpy(az_c).float().unsqueeze(0).to(device),
                                 torch.from_numpy(el_c).float().unsqueeze(0).to(device),
                                 m.shape[-1])
            row[arm] = B.score_arm(y, dry_t, k)
            row[arm]["deg"] = B.frame_hungarian_deg(az_ref, el_ref, az_c, el_c)
        if not ok:
            continue
        with torch.no_grad():
            y = sep.separate(m, it["az"][:k].unsqueeze(0).to(device),
                             it["el"][:k].unsqueeze(0).to(device), m.shape[-1])
        row["oracle"] = B.score_arm(y, dry_t, k)
        rows.append(row)
        d = row["soft"]["si_sdr"] - row["hard"]["si_sdr"]
        print(f"[{tag} {i:3d}] k={k} drr={row['drr']:5.1f} hard {row['hard']['si_sdr']:6.2f} "
              f"soft {row['soft']['si_sdr']:6.2f} d {d:+5.2f} | deg {row['hard']['deg']:5.1f}->{row['soft']['deg']:5.1f}",
              flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sep", default="runs/joint_allcond2/last.pt")
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--seed0", type=int, default=3 * 10 ** 7,
                    help="held-out seed range (eval_joint convention)")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--out", default="runs/synth_softhard.json")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.sep, map_location=device, weights_only=False)
    order = ck["sep_args"]["order"]
    sep = TrajectorySeparator(order=order, hidden=ck["sep_args"]["hidden"]).to(device)
    sep.load_state_dict(ck["sep"])
    sep.eval()
    rows = []
    rows += run(SceneDataset(args.n, order=order, seed0=args.seed0), sep, device, order, "mixed")
    rows += run(SceneDataset(args.n, order=order, seed0=args.seed0 + 10 ** 6,
                             drr_db=(10.0, 0.0), room=(6.0, 5.0, 3.0)), sep, device, order, "room")
    out = {"sep": args.sep, "seed0": args.seed0, "rows": rows, "summary": {}}
    for tag in ("mixed", "room", "all"):
        sub = [r for r in rows if tag == "all" or r["cond"] == tag]
        d = np.array([r["soft"]["si_sdr"] - r["hard"]["si_sdr"] for r in sub])
        a = np.array([r["soft"]["deg"] - r["hard"]["deg"] for r in sub])
        s = {"n": len(sub), "si_sdr_paired_mean": boot_mean(d), "si_sdr_paired_median": float(np.median(d)),
             "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
             "deg_paired_mean": boot_mean(a),
             "hard_arm_median": float(np.median([r["hard"]["si_sdr"] for r in sub])),
             "soft_arm_median": float(np.median([r["soft"]["si_sdr"] for r in sub])),
             "oracle_arm_median": float(np.median([r["oracle"]["si_sdr"] for r in sub]))}
        out["summary"][tag] = s
        print(tag, json.dumps(s))
    json.dump(out, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
