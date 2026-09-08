"""Estimate the source trajectories the separator has so far been handed.

Everything measured up to now conditioned on the ORACLE trajectory, so nothing
in this project is yet a system. This head removes that oracle. It is built to
be comparable to the floors rather than novel:

* Its input is the **SH covariance steered over a direction grid** -- the same
  operation `tools/baseline_sweep.py: estimate_beamform` uses classically, so
  the head starts from exactly the evidence the classical estimator has and any
  improvement is attributable to what it does with that evidence, not to seeing
  more. The grid is regular in (az, el) rather than Fibonacci so a convolution
  over it means something, with azimuth wrapped circularly.
* It predicts one heatmap per source SLOT and reads a direction out by soft
  expectation of unit vectors, which is wrap-safe where an argmax over azimuth
  is not, and differentiable.
* Frames are read by a GRU, so a slot keeps its identity over time. The
  classical peak-picker has no such memory and pays for it: it re-decides the
  assignment every frame.

Two oracles are deliberately kept for this stage, and both are recorded as
limitations rather than hidden: the **source count K**, and the **permutation**
(PIT resolves it at training time). Estimating K is a separate axis.

`silence` is not incidental: `harmonic_floor.md` §0 showed that charging a
source in frames where it is silent produces confident nonsense. The loss here
masks those frames for the same reason -- a head trained through them would be
trained to invent a direction for a source that is not sounding.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from spatial.conventions import sh_matrix

from .separator import N_FFT, HOP, stft

N_AZ, N_EL = 72, 18         # 5 deg azimuth, 10 deg elevation
# The grid is its own error floor: at 10x20 deg the best possible readout
# measured 6.3 deg, against a fine-grid classical competitor at 3.5. Halving
# both steps puts the limit under the competitor instead of over it.
BANDS = ((0, 32), (32, 80), (80, 160), (160, 257))   # STFT bin ranges


def grid_directions(n_az=N_AZ, n_el=N_EL):
    """Regular (az, el) grid. Returns az_deg (n_el, n_az), el_deg (n_el, n_az)."""
    az = -180.0 + 360.0 * (np.arange(n_az) + 0.5) / n_az
    el = -90.0 + 180.0 * (np.arange(n_el) + 0.5) / n_el
    A, E = np.meshgrid(az, el)
    return A, E


def grid_sh(order, n_az=N_AZ, n_el=N_EL):
    """Unit-norm SH steering vectors on the grid: (n_el * n_az, n_ch)."""
    A, E = grid_directions(n_az, n_el)
    y = sh_matrix(np.radians(A.ravel()), np.radians(E.ravel()), order)
    return y / np.linalg.norm(y, axis=1, keepdims=True)


def grid_unit_vectors(n_az=N_AZ, n_el=N_EL):
    """Cartesian unit vectors of the grid points: (n_el * n_az, 3)."""
    A, E = grid_directions(n_az, n_el)
    a, e = np.radians(A.ravel()), np.radians(E.ravel())
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], 1)


def unit_from_angles(az_deg, el_deg):
    """(..., ) degrees -> (..., 3) unit vectors, torch, NaN-preserving."""
    a, e = torch.deg2rad(az_deg), torch.deg2rad(el_deg)
    return torch.stack([torch.cos(e) * torch.cos(a),
                        torch.cos(e) * torch.sin(a),
                        torch.sin(e)], dim=-1)


def angles_from_unit(v):
    """(..., 3) -> az_deg, el_deg."""
    az = torch.rad2deg(torch.atan2(v[..., 1], v[..., 0]))
    el = torch.rad2deg(torch.asin(v[..., 2].clamp(-1.0, 1.0)))
    return az, el


class SpatialSpectrum(nn.Module):
    """Band-wise steered power on the grid: (B, n_bands, n_el, n_az, N).

    Computed through the per-frame SH covariance rather than by steering every
    bin, which is the same quantity for a real matched-filter beam and is
    O(C^2) instead of O(D*F).
    """

    def __init__(self, order, n_az=N_AZ, n_el=N_EL, bands=BANDS):
        super().__init__()
        self.n_az, self.n_el, self.bands = n_az, n_el, bands
        self.order = int(order)
        y = torch.from_numpy(grid_sh(order, n_az, n_el)).float()
        self.register_buffer("Y", y)                       # (D, C)

    def forward(self, mixture):
        X = stft(mixture)                                  # (B, C, F, N)
        out = []
        for lo, hi in self.bands:
            Xb = X[:, :, lo:hi]                            # (B, C, Fb, N)
            # R[b, n] = sum_f Re(Xb Xb^H); real SH beams only need the real part
            R = torch.einsum("bcfn,bdfn->bncd", Xb, Xb.conj()).real
            p = torch.einsum("dc,bnce,de->bnd", self.Y, R, self.Y)
            out.append(p.clamp_min(0))
        P = torch.stack(out, dim=1)                        # (B, n_bands, N, D)
        P = torch.log(P + 1e-8)
        P = P - P.mean(dim=-1, keepdim=True)               # per-frame contrast
        b, nb, n, d = P.shape
        return P.reshape(b, nb, n, self.n_el, self.n_az).permute(0, 1, 3, 4, 2)


class TrajectoryHead(nn.Module):
    """Mixture -> per-slot direction per STFT frame."""

    def __init__(self, order=5, k_max=3, hidden=192, n_az=N_AZ, n_el=N_EL,
                 spec_kind="bartlett", k_sub=3):
        """`spec_kind` chooses the EVIDENCE the head reads.

        "bartlett" is the original steered power. "subspace" swaps in the MUSIC
        pseudo-spectrum, and "both" stacks them as extra band channels -- the
        conservative option, since it cannot lose information the Bartlett map
        carried. Default stays "bartlett" so every existing checkpoint loads.
        """
        super().__init__()
        self.k_max, self.n_az, self.n_el = k_max, n_az, n_el
        self.spec_kind = spec_kind
        if spec_kind == "bartlett":
            self.spec = SpatialSpectrum(order, n_az, n_el)
        elif spec_kind == "subspace":
            self.spec = SubspaceSpectrum(order, n_az, n_el, k_sub=k_sub)
        elif spec_kind == "both":
            self.spec = SpatialSpectrum(order, n_az, n_el)
            self.spec2 = SubspaceSpectrum(order, n_az, n_el, k_sub=k_sub)
        else:
            raise ValueError(f"unknown spec_kind {spec_kind!r}")
        nb = len(BANDS) * (2 if spec_kind == "both" else 1)
        # elevation padded with zeros (the poles are a real boundary), azimuth
        # padded circularly (it is not) -- hence padding_mode per axis, done by
        # hand because Conv2d takes one mode for both.
        self.conv1 = nn.Conv2d(nb, 32, 3, padding=(1, 0))
        self.conv2 = nn.Conv2d(32, 16, 3, padding=(1, 0))
        # pool elevation only: azimuth resolution is what the task needs
        self.pool = nn.AvgPool2d((3, 2))
        self.gru = nn.GRU(16 * (n_el // 3) * (n_az // 2), hidden, 2, batch_first=True,
                          bidirectional=True)
        self.out = nn.Linear(2 * hidden, k_max * n_el * n_az)
        self.register_buffer("dirs", torch.from_numpy(
            grid_unit_vectors(n_az, n_el)).float())        # (D, 3)

    def _circ(self, x):
        """Wrap azimuth so the grid has no seam at +-180 deg."""
        return torch.cat([x[..., -1:], x, x[..., :1]], dim=-1)

    def forward(self, mixture, temperature=1.0):
        P = self.spec(mixture)                             # (B, nb, El, Az, N)
        if self.spec_kind == "both":
            P = torch.cat([P, self.spec2(mixture)], dim=1)
        b, nb, ne, na, n = P.shape
        h = P.permute(0, 4, 1, 2, 3).reshape(b * n, nb, ne, na)
        h = torch.relu(self.conv1(self._circ(h)))
        h = torch.relu(self.conv2(self._circ(h)))
        h = self.pool(h)
        h = h.reshape(b, n, -1)
        h, _ = self.gru(h)
        logits = self.out(h).reshape(b, n, self.k_max, ne * na)
        w = torch.softmax(logits / temperature, dim=-1)
        v = torch.einsum("bnkd,dc->bnkc", w, self.dirs)    # expected direction
        v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        az, el = angles_from_unit(v)
        return az.permute(0, 2, 1), el.permute(0, 2, 1), logits.permute(0, 2, 1, 3)


def heatmap_loss(logits, dirs, az_ref, el_ref, active, perm, sigma_deg=10.0):
    """Cross-entropy against a direction-centred target, under a chosen permutation.

    The cosine loss alone constrains only the heatmap's centre of mass, and a
    probe of the first head showed exactly the predicted pathology: soft
    expectation read 11 deg while the heatmap's own peak read 26, i.e. the mass
    was centred correctly and spread over most of the sphere. A diffuse heatmap
    is fragile -- any asymmetry in the tail drags the mean -- so this term asks
    for the mass to be where the source is, while the readout stays soft.

    Deliberately NOT a replacement for the cosine loss: argmax readout was the
    worse of the two, so the target here is a smooth bump (sigma_deg), not a
    one-hot.
    """
    b, k, n, d = logits.shape
    # slot k is matched to source perm[k] -- same convention as pit_direction_loss,
    # which indexes cos[:, arange(k), perm]. Reorder the REFERENCE, not the slots.
    idx = torch.stack([torch.tensor(p, device=logits.device) for p in perm])  # (B, K)
    gather = idx[:, :, None].expand(-1, -1, n)
    vr = unit_from_angles(torch.gather(torch.nan_to_num(az_ref), 1, gather),
                          torch.gather(torch.nan_to_num(el_ref), 1, gather))
    act = torch.gather(active, 1, gather)
    cos = torch.einsum("bknc,dc->bknd", vr, dirs)
    tgt = torch.softmax(cos / (1.0 - np.cos(np.radians(sigma_deg))), dim=-1)
    ce = -(tgt * torch.log_softmax(logits, dim=-1)).sum(-1)   # (B, K, N)
    return (ce * act).sum() / act.sum().clamp_min(1.0)


def permutations_for(which, k):
    """Materialise the permutation each item chose, in the order `pit_direction_loss` enumerates."""
    import itertools
    table = list(itertools.permutations(range(k)))
    return [table[int(w)] for w in which]


def pit_direction_loss(az_hat, el_hat, az_ref, el_ref, active):
    """Permutation-invariant cosine distance between predicted and true directions.

    az_hat/el_hat: (B, K, N) at frame rate. az_ref/el_ref: the same, already
    resampled. `active`: (B, K, N) bool -- frames where that source is sounding
    AND its trajectory is defined. One permutation per item, chosen on the whole
    utterance, because a per-frame permutation would let a slot swap identity
    mid-source and still score well.
    """
    import itertools
    b, k, n = az_hat.shape
    vh = unit_from_angles(az_hat, el_hat)                  # (B, K, N, 3)
    vr = unit_from_angles(az_ref, el_ref)
    vr = torch.nan_to_num(vr, nan=0.0)
    cos = torch.einsum("bknc,bjnc->bkjn", vh, vr)          # slot k vs source j

    losses = []
    for perm in itertools.permutations(range(k)):
        idx = torch.tensor(perm, device=az_hat.device)
        c = cos[:, torch.arange(k, device=idx.device), idx]      # (B, K, N)
        a = active[:, idx]
        num = ((1.0 - c) * a).sum(dim=(1, 2))
        losses.append(num / a.sum(dim=(1, 2)).clamp_min(1.0))
    L = torch.stack(losses, dim=0)                          # (P, B)
    best, which = L.min(dim=0)
    return best.mean(), which


class SubspaceSpectrum(nn.Module):
    """Band-wise MUSIC pseudo-spectrum on the same grid: (B, n_bands, El, Az, N).

    Why this exists. `SpatialSpectrum` is a Bartlett (matched-filter) readout,
    and Bartlett resolution is the beamwidth -- two sources inside one main lobe
    are ONE lobe, at every SH order (`docs/30_results/order_ablation.md`: 98-99%
    merged for order 1/2/3/5 alike). No readout, loss, or training condition can
    undo that, and three of those were tried and failed. The limit is in the
    EVIDENCE, so the evidence is what changes here.

    A subspace estimator is not beamwidth-limited: it separates the rank-k signal
    subspace from its orthogonal complement and reports where the steering vector
    is orthogonal to the noise subspace, which stays sharp inside a lobe.

    The real part suffices. HOA channels are coincident, so the steering vectors
    Y are REAL and X = A s with A real; hence R = A S A^H and Re(R) = A Re(S) A^T
    spans the same signal subspace as R whenever Re(S) is full rank. That keeps
    the eigendecomposition real-symmetric (`eigh` on C x C, C=36 at order 5).
    """

    def __init__(self, order, n_az=N_AZ, n_el=N_EL, bands=BANDS, k_sub=3, eps=1e-8):
        super().__init__()
        self.n_az, self.n_el, self.bands = n_az, n_el, bands
        self.order, self.k_sub, self.eps = int(order), int(k_sub), float(eps)
        y = torch.from_numpy(grid_sh(order, n_az, n_el)).float()
        self.register_buffer("Y", y)                       # (D, C)

    def forward(self, mixture):
        X = stft(mixture)                                  # (B, C, F, N)
        C = X.shape[1]
        out = []
        for lo, hi in self.bands:
            Xb = X[:, :, lo:hi]
            R = torch.einsum("bcfn,bdfn->bncd", Xb, Xb.conj()).real   # (B,N,C,C)
            R = 0.5 * (R + R.transpose(-1, -2))
            # trace-normalise: the pseudo-spectrum should not encode loudness,
            # and an un-normalised R makes the ridge below scale-dependent.
            tr = R.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(self.eps)
            R = R / tr[..., None, None] * C
            R = R + self.eps * torch.eye(C, device=R.device, dtype=R.dtype)
            # ascending eigenvalues -> the first C-k columns are the noise subspace
            _, V = torch.linalg.eigh(R)
            En = V[..., : C - self.k_sub]                  # (B, N, C, C-k)
            proj = torch.einsum("dc,bnck->bndk", self.Y, En)
            q = (proj ** 2).sum(-1).clamp_min(self.eps)    # ||En^T y||^2
            out.append(1.0 / q)
        P = torch.stack(out, dim=1)                        # (B, nb, N, D)
        P = torch.log(P + self.eps)
        P = P - P.mean(dim=-1, keepdim=True)               # same contrast as Bartlett
        b, nb, n, d = P.shape
        return P.reshape(b, nb, n, self.n_el, self.n_az).permute(0, 1, 3, 4, 2)
