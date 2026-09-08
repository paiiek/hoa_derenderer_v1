#!/usr/bin/env python
"""B4 gate -- what normalisation is the real HOA in?

Nothing can be evaluated on the real recordings until this is answered: our
beamformer assumes AmbiX (ACN/SN3D), and their per-degree energies are neither
SN3D (1,1,1,1,1,1) nor N3D (1,3,5,7,9,11) but about 1/18/44/98/150/241 --
and FLAT ACROSS FREQUENCY, so it is a pure per-degree gain, not near-field
compensation (measured over four bands; see DML_RECEIVED.md).

The fit needs no angle labels, which is the point -- B2 killed those:

  1. direction per frame from the FOA intensity vector. Only degrees 0-1 are
     involved and a per-degree gain cannot rotate it, so this step is immune to
     exactly the unknown being solved for.
  2. with the direction known, every channel is predicted by the SH pattern:
        h_c(t) ~ g_c * Y_c(az(t), el(t)) * w(t)
     so g_c falls out of a least-squares fit against W. Valid because W is the
     dry stem to a correlation of ~1.0 (B3), i.e. one dominant source.
  3. report g_c grouped by degree. If the fit is a convention, g is constant
     within a degree and the ratios name it.

    python3 tools/b4_calibrate_hoa.py --n 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spatial.conventions import sh_matrix  # noqa: E402

SPLIT = "data/splits/dml_pairs.json"


def frame_directions(h, sr, hop):
    """(az, el, w_rms) per frame from the FOA intensity vector. ACN: W,Y,Z,X."""
    w, y, z, x = h[:, 0], h[:, 1], h[:, 2], h[:, 3]
    n = len(w) // hop
    az = np.empty(n); el = np.empty(n); amp = np.empty(n)
    for i in range(n):
        s = slice(i * hop, (i + 1) * hop)
        ix, iy, iz = np.mean(w[s] * x[s]), np.mean(w[s] * y[s]), np.mean(w[s] * z[s])
        amp[i] = np.sqrt(np.mean(w[s] ** 2))
        r = np.sqrt(ix * ix + iy * iy + iz * iz)
        if r < 1e-20:
            az[i] = el[i] = np.nan
            continue
        az[i] = np.arctan2(iy, ix)
        el[i] = np.arcsin(np.clip(iz / r, -1, 1))
    return az, el, amp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--hop-ms", type=float, default=20.0)
    ap.add_argument("--out", default="runs/b4_calibration.json")
    args = ap.parse_args()

    kept = json.load(open(SPLIT))["kept"][: args.n]
    rows = []
    for rec in kept:
        h, sr = sf.read(rec["hoa"], frames=int(48000 * args.seconds), always_2d=True)
        hop = int(sr * args.hop_ms / 1000)
        az, el, amp = frame_directions(h, sr, hop)
        ok = np.isfinite(az) & (amp > np.nanmax(amp) * 0.05)
        if ok.sum() < 20:
            continue
        idx = np.where(ok)[0]
        # frame-rate channel RMS
        n_ch = h.shape[1]
        rms = np.empty((len(idx), n_ch))
        for j, i in enumerate(idx):
            s = slice(i * hop, (i + 1) * hop)
            rms[j] = np.sqrt(np.mean(h[s] ** 2, axis=0))
        Y = np.stack([sh_matrix(az[i], el[i], 5) for i in idx])       # (F, 36) SN3D
        g = np.empty(n_ch)
        r2 = np.empty(n_ch)
        for c in range(n_ch):
            pred = np.abs(Y[:, c]) * rms[:, 0]                        # |Y_c| * W rms
            den = float(pred @ pred)
            g[c] = float(pred @ rms[:, c]) / den if den > 0 else np.nan
            resid = rms[:, c] - g[c] * pred
            var = float(((rms[:, c] - rms[:, c].mean()) ** 2).sum())
            r2[c] = 1.0 - float((resid ** 2).sum()) / var if var > 0 else np.nan
        # `group` is part of the key: ids repeat across groups (dialogue 5 and
        # expedition 5 both exist), and a dict keyed by id alone hands one scene
        # the other's gains (found 2026-08-31, see NUMBERS X41).
        rows.append({"group": rec["group"], "id": rec["id"], "g": g.tolist(), "r2": r2.tolist(),
                     "frames": int(len(idx))})
        by_deg = [float(np.nanmedian(g[n * n:(n + 1) ** 2])) for n in range(6)]
        sd_deg = [float(np.nanstd(g[n * n:(n + 1) ** 2])) for n in range(6)]
        r2_deg = [float(np.nanmedian(r2[n * n:(n + 1) ** 2])) for n in range(6)]
        print(f"  id{rec['id']:4d} frames {len(idx):5d}")
        print("     g by degree  " + " ".join(f"{v:7.3f}" for v in by_deg))
        print("     sd within    " + " ".join(f"{v:7.3f}" for v in sd_deg))
        print("     R^2          " + " ".join(f"{v:7.2f}" for v in r2_deg))

    if rows:
        G = np.array([r["g"] for r in rows])
        med = np.nanmedian(G, axis=0)
        print("\n| degree | median gain vs SN3D | spread within degree | vs N3D (sqrt(2n+1)) |")
        print("|---|---|---|---|")
        for n in range(6):
            block = med[n * n:(n + 1) ** 2]
            print(f"| {n} | {np.nanmedian(block):.3f} | {np.nanstd(block):.3f} | "
                  f"{np.nanmedian(block) / np.sqrt(2 * n + 1):.3f} |")
        print("\nA constant in the last column means N3D. A constant of 1.0 in the "
              "second means SN3D. Neither means the files carry a decoder-side "
              "weighting and the real-data path needs this fitted gain applied.")
    with open(args.out, "w") as fh:
        json.dump({"seconds": args.seconds, "rows": rows}, fh, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
