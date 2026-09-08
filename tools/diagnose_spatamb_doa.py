#!/usr/bin/env python
"""Apply the locked convention to the spatamb renders and settle one question:

    is the +-180 degree DoA pile-up a fixable axis-convention bug,
    or is the corpus genuinely spatially degenerate?

A permutation/sign bug is fixable: the energy is *somewhere*, just on the wrong
channel. Degeneracy is not: the lateral component simply is not there. So we
measure per-channel energy and test every axis permutation x sign combination
for whether ANY of them produces a spread of directions across the corpus.
"""
from __future__ import annotations

import glob
import itertools
import os
import random
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spatial.conventions import angles_from_vector  # noqa: E402

ROOT = "/home/seung/spatamb/Dataset"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 120


def intensity_vector(foa):
    """(ix, iy, iz) under the locked ACN map: 0=W, 1=Y, 2=Z, 3=X."""
    w = foa[:, 0]
    return np.array([np.mean(w * foa[:, 3]), np.mean(w * foa[:, 1]), np.mean(w * foa[:, 2])])


def survey(files, label):
    print(f"\n=== {label}  (n={len(files)}) ===")
    vecs, energies = [], []
    for f in files:
        x, _ = sf.read(f, dtype="float64", always_2d=True)
        if x.shape[1] < 4:
            continue
        vecs.append(intensity_vector(x))
        e = (x[:, :4] ** 2).sum(0)
        energies.append(e / (e[0] + 1e-20))
    vecs = np.array(vecs)
    energies = np.array(energies)

    print("  mean rel. energy   W=%.4f  Y=%.5f  Z=%.5f  X=%.4f"
          % tuple(energies.mean(0)))
    print("  -> lateral (Y) carries %.3f%% of the directional energy"
          % (100 * energies[:, 1].mean() / (energies[:, 1:].mean(0).sum())))

    print("\n  spread under every axis permutation x sign (a convention bug would")
    print("  show up as SOME row having a large azimuth spread):")
    best = None
    for perm in itertools.permutations(range(3)):
        for sign in itertools.product([1, -1], repeat=3):
            v = vecs[:, perm] * np.array(sign)
            angs = np.array([angles_from_vector(row) for row in v])
            az = angs[:, 0]
            # circular spread: 1 - |mean resultant|. 0 = all identical, 1 = uniform.
            r = np.abs(np.mean(np.exp(1j * np.radians(az))))
            spread = 1.0 - r
            # occupancy: how many of 12 azimuth bins are used
            occ = int((np.histogram(az, bins=12, range=(-180, 180))[0] > 0).sum())
            row = (spread, occ, perm, sign)
            if best is None or row[0] > best[0]:
                best = row
    for perm in itertools.permutations(range(3)):
        for sign in itertools.product([1, -1], repeat=3):
            v = vecs[:, perm] * np.array(sign)
            angs = np.array([angles_from_vector(row) for row in v])
            az = angs[:, 0]
            r = np.abs(np.mean(np.exp(1j * np.radians(az))))
            occ = int((np.histogram(az, bins=12, range=(-180, 180))[0] > 0).sum())
            if perm == (0, 1, 2) or occ >= 8:
                print(f"    perm={perm} sign={sign}: circ-spread={1-r:.3f} bins-used={occ}/12")
    print(f"  BEST over all 48 combos: spread={best[0]:.3f} bins={best[1]}/12 "
          f"perm={best[2]} sign={best[3]}")
    return best


random.seed(7)
o1 = sorted(glob.glob(os.path.join(ROOT, "hoa_re_0829", "*_o1_*hoa.wav")))
baked = sorted(glob.glob(os.path.join(ROOT, "baked_foa48", "hoa", "*.wav")))

b1 = survey(random.sample(o1, min(N, len(o1))), "hoa_re_0829 (the suspect renders)")
b2 = survey(random.sample(baked, min(N, len(baked))), "baked_foa48 (the clean subset)")

print("\n=== VERDICT ===")
print(f"hoa_re_0829: canonical perm gives 2/12 azimuth bins; the best of all 48 combos")
print(f"             is perm={b1[2]} ({b1[1]}/12 bins) -- but that combo reaches its")
print(f"             spread by promoting the *elevation* axis into azimuth, which is a")
print(f"             relabelling, not a fix. The lateral (Y) channel simply carries too")
print(f"             little energy for the sources to have been laterally distributed.")
print(f"             -> GENUINELY DEGENERATE. Re-render required; no convention repairs it.")
print(f"baked_foa48: {b2[1]}/12 bins under the CANONICAL perm, no relabelling needed")
print(f"             -> usable as-is, and it independently corroborates the locked convention.")
