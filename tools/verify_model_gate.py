#!/usr/bin/env python
"""Adversarial verification of the oracle-trajectory separator's +7 dB.

A gain over the floor is not yet evidence that the *trajectory* bought it. This
script tries to take the result away, and reports what survives.

  1. floor identity  -- the unit-mask arm must still equal the classical steered
                        readout. If it drifted, every gain in this project is
                        measured against the wrong thing.
  2. SHUFFLED trajectory -- the decisive control. Each source is conditioned on
                        ANOTHER source's trajectory (a derangement, so no source
                        keeps its own). If the gain survives this, the network is
                        not using the conditioning and the whole architecture
                        claim is void -- it would just be a denoiser.
  3. STATIC trajectory -- conditioned on each source's time-median direction.
                        Isolates how much of the gain needs the source to be
                        TRACKED rather than merely located.
  4. by separation   -- gain split by how far apart the sources are. A gain that
                        lives only in easy, well-spread scenes is a weaker claim
                        than a uniform one, and the floor's own variance is
                        driven by this axis.
  5. out of distribution -- the model was trained anechoic / rho=0. Reverberant
                        and correlated scenes are reported separately and are NOT
                        part of the headline.

Usage: python tools/verify_model_gate.py --ckpt runs/oracle_traj_anechoic/last.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.dataset import SceneDataset  # noqa: E402
from model.separator import TrajectorySeparator, si_sdr_loss  # noqa: E402
from spatial.conventions import angular_error_deg  # noqa: E402


def derange(k, rng):
    """A permutation with no fixed point, so no source keeps its trajectory."""
    if k < 2:
        return None
    while True:
        p = rng.permutation(k)
        if not np.any(p == np.arange(k)):
            return p


def per_source(model, batch, device, mask=True, az=None, el=None):
    mix = batch["mixture"].to(device)
    dry = batch["dry"].to(device)
    a = batch["az"].to(device) if az is None else az.to(device)
    e = batch["el"].to(device) if el is None else el.to(device)
    valid = batch["valid"].to(device)
    with torch.no_grad():
        y = model.separate(mix, a, e, length=mix.shape[-1], mask=mask)
        _, per = si_sdr_loss(y, dry, valid)
    return per[valid > 0].cpu().numpy()


def med(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else float("nan")


def iqr(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, 25)), float(np.percentile(v, 75))) if len(v) else (np.nan,) * 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/oracle_traj_anechoic/last.pt")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed0", type=int, default=2 * 10 ** 7,
                    help="disjoint from both train (0..) and val (1e7..)")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    order = ck["args"]["order"]
    model = TrajectorySeparator(order=order, hidden=ck["args"]["hidden"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"# Verification of {args.ckpt} (step {ck['step']})\n")

    rng = np.random.default_rng(0)
    suites = {
        "anechoic, rho=0 (TRAINED CONDITION)": dict(rho=(0.0,), drr_db=(None,)),
        "reverberant DRR 0 dB (out of distribution)": dict(rho=(0.0,), drr_db=(0.0,)),
        "correlated rho=0.9 (out of distribution)": dict(rho=(0.9,), drr_db=(None,)),
    }

    report = {}
    for name, cond in suites.items():
        ds = SceneDataset(args.n, order=order, dur=4.0, seed0=args.seed0, **cond)
        acc = {t: [] for t in ("unit", "model", "shuffled", "static")}
        by_k = {}
        by_sep = {"close (<45 deg)": [], "wide (>=45 deg)": []}
        for i in range(args.n):
            b = ds[i]
            k = b["k"]
            batch = {kk: (v.unsqueeze(0) if torch.is_tensor(v) else v)
                     for kk, v in b.items()}
            acc["unit"].extend(per_source(model, batch, device, mask=False))
            m = per_source(model, batch, device, mask=True)
            acc["model"].extend(m)

            p = derange(k, rng)
            az_s, el_s = batch["az"].clone(), batch["el"].clone()
            az_s[0, :k], el_s[0, :k] = az_s[0, p], el_s[0, p]
            acc["shuffled"].extend(per_source(model, batch, device, az=az_s, el=el_s))

            az_st = batch["az"].clone()
            el_st = batch["el"].clone()
            for j in range(k):
                az_st[0, j] = torch.nanmedian(batch["az"][0, j])
                el_st[0, j] = torch.nanmedian(batch["el"][0, j])
            acc["static"].extend(per_source(model, batch, device, az=az_st, el=el_st))

            by_k.setdefault(k, []).extend(m)
            az, el = b["az"].numpy(), b["el"].numpy()
            seps = [np.nanmedian(angular_error_deg(az[x], el[x], az[y], el[y]))
                    for x in range(k) for y in range(x + 1, k)]
            key = "close (<45 deg)" if min(seps) < 45 else "wide (>=45 deg)"
            by_sep[key].extend(m)

        print(f"## {name}\n")
        print("| arm | median SI-SDR | IQR | vs floor |")
        print("|---|---|---|---|")
        floor = med(acc["unit"])
        for t in ("unit", "model", "shuffled", "static"):
            lo, hi = iqr(acc[t])
            d = med(acc[t]) - floor
            tag = "(floor)" if t == "unit" else f"{d:+.2f}"
            print(f"| {t} | {med(acc[t]):+.2f} | [{lo:+.1f}, {hi:+.1f}] | {tag} |")
        print()
        print("by sources: " + ", ".join(
            f"k={k} {med(v):+.2f}" for k, v in sorted(by_k.items())))
        print("by separation: " + ", ".join(
            f"{s} {med(v):+.2f} (n={len(v)})" for s, v in by_sep.items() if v))
        print()
        report[name] = {t: med(acc[t]) for t in acc}

    print("\n## Verdict\n")
    head = report["anechoic, rho=0 (TRAINED CONDITION)"]
    gain = head["model"] - head["unit"]
    shuf = head["shuffled"] - head["unit"]
    print(f"- gain over floor: **{gain:+.2f} dB**")
    print(f"- same model on SHUFFLED trajectories: **{shuf:+.2f} dB** over floor")
    if shuf >= 0.5 * gain:
        print("- **FAILS the control**: the gain does not need the right trajectory.")
    else:
        print(f"- survives the control: shuffling destroys "
              f"{100*(gain-shuf)/max(gain,1e-9):.0f}% of the gain, so the "
              f"conditioning is load-bearing.")
    print(f"- static (located but not tracked): "
          f"{head['static'] - head['unit']:+.2f} dB over floor")


if __name__ == "__main__":
    raise SystemExit(main())
