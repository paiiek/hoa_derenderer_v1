#!/usr/bin/env python3
"""X48: what the association step COSTS, per window and per frame.

The paper's claim over textbook JPDA is cost, not accuracy (H_pda_jpda_result.md:
soft - true JPDA = -0.13 dB [-0.74, +0.44] held out, a point-estimate tie whose
equality is not established). That claim was never measured. This does it.

TUNING SPLIT ONLY, and TIMING ONLY: no SI-SDR, no separator, no angular score,
nothing that could be read as a held-out result. The peaks are the same
narrowband-MUSIC streams every Table 2 arm consumes, drawn by the same loop as
`tools/nov_pdajpda_tune.py` (n=160, seed 0, session mixing, k in {2,3}), cached
once to an npz, and then each linker is timed on that one set of peaks.

    python3 tools/time_association.py --stage peaks --out runs/time_peaks.npz
    OMP_NUM_THREADS=1 python3 tools/time_association.py --stage time \
        --peaks runs/time_peaks.npz --out runs/time_association.json

Arms and their frozen parameters (docs/40_novelty/H_pda_jpda_prereg.md):
  hard20     link_frames_gated(gate_deg=20)
  soft       _link_soft(gate_deg=20, cauchy)          -- the shipped arm, c=20
  truepda    link_frames_pda(mode=pda,  q=0.03, r=5,  P_G=0.99,  lam=1e-3, pD=0.99)
  truejpda   link_frames_pda(mode=jpda, q=1,    r=10, P_G=0.999, lam=1e-4, pD=0.9)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ARMS = {
    "truepda": dict(mode="pda", q=0.03, r_deg=5.0, p_gate=0.99,
                    clutter=1e-3, p_D=0.99),
    "truejpda": dict(mode="jpda", q=1.0, r_deg=10.0, p_gate=0.999,
                     clutter=1e-4, p_D=0.9),
}


def stage_peaks(args):
    import b4_real_eval as B
    from spatial.doa import narrowband_music_peaks

    kept = {r["id"]: r for r in json.load(open(B.SPLIT))["kept"]
            if r["group"] == "dialogue"}
    calib = {r["id"]: r for r in B.calib_rows()
             if float(np.nanmedian(r["r2"])) >= 0.95}
    usable = sorted(set(kept) & set(calib))
    side = set(json.load(open("data/splits/dml_scene_split.json"))[args.side])
    usable = [i for i in usable if i in side]
    session = json.load(open("data/splits/dml_session_index.json"))
    rng = np.random.default_rng(args.seed)
    az_all, el_all, ks, tries = [], [], [], 0
    while len(az_all) < args.n and tries < args.n * 12:
        tries += 1
        k = int(rng.choice(args.k))
        got = B.draw_session(session, usable, k, B.DUR, rng)
        if got is None:
            continue
        ids, offs_list, _t = got
        parts = [B.load_scene(kept[int(i)], calib[int(i)]["g"], B.DUR, float(o))
                 for i, o in zip(ids, offs_list)]
        if any(p is None for p in parts):
            continue
        rms = [float(np.sqrt(np.mean(p["hoa"][:, 0] ** 2))) for p in parts]
        if min(rms) < 1e-6:
            continue
        mix = sum(p["hoa"] for p in parts)
        dry = np.stack([p["dry"][: len(mix)] for p in parts])
        if not np.isfinite(dry).all() or not np.isfinite(mix).all():
            continue
        Gr = dry @ dry.T
        if not np.isfinite(Gr).all() or np.linalg.cond(Gr) > 1e8:
            continue
        t, az, el = narrowband_music_peaks(mix, B.SR, args.order, k,
                                           k_sub=3, cone_deg=30.0)
        if len(t) == 0:
            continue
        az_all.append(az.astype(np.float64))
        el_all.append(el.astype(np.float64))
        ks.append(k)
        print(f"[{len(az_all):3d}/{args.n}] k={k} frames={len(t)}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, k=np.array(ks),
             **{f"az{i}": a for i, a in enumerate(az_all)},
             **{f"el{i}": e for i, e in enumerate(el_all)})
    print("wrote", args.out, len(az_all), "windows")


def count_events(like, p_D):
    """Number of feasible joint events JPDA enumerates for one frame.

    Same recursion as `spatial.tracking._pda_joint_marginals`: each track takes
    at most one validated measurement, each measurement at most one track, and
    the all-unassigned event counts too.
    """
    k, m = like.shape
    n = 0

    def rec(i, used):
        nonlocal n
        if i == k:
            n += 1
            return
        rec(i + 1, used)
        for j in range(m):
            if j in used or like[i, j] <= 0.0:
                continue
            rec(i + 1, used | {j})

    rec(0, frozenset())
    return n


def jpda_event_counts(az, el, p):
    """Replay the JPDA gate on one window and count events per frame."""
    from spatial.tracking import (_PDA_P0_ACC, _PDA_P0_VEL, _pda_gate_g2,
                                  _pda_matrices, _wrap180)
    n_fr, k = az.shape
    F, Q, H, R = _pda_matrices(p["q"], p["r_deg"], 1.0)
    g2 = _pda_gate_g2(p["p_gate"])
    lam = max(float(p["clutter"]), 1e-12)
    counts = []
    x = None
    for f in range(n_fr):
        finite = [j for j in range(k)
                  if np.isfinite(az[f, j]) and np.isfinite(el[f, j])]
        if not finite:
            if x is not None:
                x = x @ F.T
                P[:] = np.einsum("ab,ibc,dc->iad", F, P, F) + Q
            continue
        if x is None:
            x = np.zeros((k, 4))
            for i in range(k):
                j = i if (np.isfinite(az[f, i]) and np.isfinite(el[f, i])) else finite[0]
                x[i, 0], x[i, 1] = az[f, j], el[f, j]
            P = np.stack([np.diag([p["r_deg"] ** 2, p["r_deg"] ** 2,
                                   _PDA_P0_VEL, _PDA_P0_VEL]) for _ in range(k)])
            P += _PDA_P0_ACC * np.eye(4)
            continue
        xp = x @ F.T
        Pp = np.einsum("ab,ibc,dc->iad", F, P, F) + Q
        z = np.array([[az[f, j], el[f, j]] for j in finite])
        m = len(finite)
        like = np.zeros((k, m))
        Sinv = np.zeros((k, 2, 2))
        K = np.zeros((k, 4, 2))
        S = np.zeros((k, 2, 2))
        nu = np.zeros((k, m, 2))
        for i in range(k):
            S[i] = H @ Pp[i] @ H.T + R
            Sinv[i] = np.linalg.inv(S[i])
            K[i] = Pp[i] @ H.T @ Sinv[i]
            det = max(float(np.linalg.det(S[i])), 1e-30)
            for jj in range(m):
                nu[i, jj] = (_wrap180(z[jj, 0] - xp[i, 0]), z[jj, 1] - xp[i, 1])
                d2 = float(nu[i, jj] @ Sinv[i] @ nu[i, jj])
                if d2 <= g2:
                    like[i, jj] = (p["p_D"] * np.exp(-0.5 * d2)
                                   / (2.0 * np.pi * np.sqrt(det)) / lam)
        counts.append(count_events(like, p["p_D"]))
        # advance the filter exactly as link_frames_pda does, so the gates the
        # counter sees are the gates the timed run sees
        from spatial.tracking import _pda_joint_marginals
        beta = _pda_joint_marginals(like, p["p_D"])
        xn, Pn = xp.copy(), Pp.copy()
        for i in range(k):
            b0 = float(beta[i, m])
            nu_c = (beta[i, :m, None] * nu[i]).sum(0)
            xn[i] = xp[i] + K[i] @ nu_c
            Pc = Pp[i] - K[i] @ S[i] @ K[i].T
            spread = np.zeros((2, 2))
            for jj in range(m):
                spread += beta[i, jj] * np.outer(nu[i, jj], nu[i, jj])
            spread -= np.outer(nu_c, nu_c)
            Pn[i] = b0 * Pp[i] + (1.0 - b0) * Pc + K[i] @ spread @ K[i].T
            Pn[i] = 0.5 * (Pn[i] + Pn[i].T)
        xn[:, 0] = _wrap180(xn[:, 0])
        xn[:, 1] = np.clip(xn[:, 1], -90.0, 90.0)
        x, P = xn, Pn
    return counts


def stage_time(args):
    from spatial.tracking import _link_soft, link_frames_gated, link_frames_pda

    d = np.load(args.peaks)
    ks = d["k"]
    wins = [(d[f"az{i}"], d[f"el{i}"], int(ks[i])) for i in range(len(ks))]
    n_frames = [w[0].shape[0] for w in wins]
    print(f"{len(wins)} windows, frames {min(n_frames)}-{max(n_frames)} "
          f"(mean {np.mean(n_frames):.1f})", flush=True)

    def runner(arm):
        if arm == "hard20":
            return lambda a, e: link_frames_gated(a, e, gate_deg=20.0)
        if arm == "soft":
            return lambda a, e: _link_soft(a, e, 20.0, "cauchy")
        p = ARMS[arm]
        return lambda a, e: link_frames_pda(a, e, **p)

    arms = ["hard20", "soft", "truepda", "truejpda"]
    per_window = {a: np.zeros((args.repeats, len(wins))) for a in arms}
    for rep in range(args.repeats):
        for a in arms:
            fn = runner(a)
            for i, (az, el, _k) in enumerate(wins):
                t0 = time.perf_counter()
                fn(az.copy(), el.copy())
                per_window[a][rep, i] = time.perf_counter() - t0
            print(f"rep {rep} {a:9s} median "
                  f"{np.median(per_window[a][rep]) * 1e3:8.3f} ms", flush=True)

    out = {"n_windows": len(wins), "repeats": args.repeats, "seed": args.seed,
           "side": args.side, "split_note": "TUNING SPLIT ONLY; timing only",
           "threads": {v: os.environ.get(v) for v in
                       ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                        "OPENBLAS_NUM_THREADS")},
           "frames": {"mean": float(np.mean(n_frames)),
                      "min": int(min(n_frames)), "max": int(max(n_frames))},
           "arms": {}}
    for a in arms:
        # median over repeats per window, then the distribution over windows
        w = np.median(per_window[a], axis=0) * 1e3          # ms per window
        pf = w / np.array(n_frames) * 1e3                   # us per frame
        out["arms"][a] = {
            "ms_per_window_median": float(np.median(w)),
            "ms_per_window_iqr": [float(np.percentile(w, 25)),
                                  float(np.percentile(w, 75))],
            "ms_per_window_mean": float(w.mean()),
            "us_per_frame_median": float(np.median(pf)),
            "us_per_frame_iqr": [float(np.percentile(pf, 25)),
                                 float(np.percentile(pf, 75))],
            "by_k": {str(kk): float(np.median(w[ks == kk]))
                     for kk in sorted(set(int(x) for x in ks))},
        }

    # ---- joint events enumerated by JPDA, per frame
    ev_all, ev_by_k = [], {}
    for (az, el, k) in wins:
        c = jpda_event_counts(az, el, ARMS["truejpda"])
        ev_all += c
        ev_by_k.setdefault(str(k), []).extend(c)
    out["jpda_events_per_frame"] = {
        "mean": float(np.mean(ev_all)), "max": int(np.max(ev_all)),
        "median": float(np.median(ev_all)),
        "by_k": {kk: {"mean": float(np.mean(v)), "max": int(np.max(v))}
                 for kk, v in sorted(ev_by_k.items())},
    }
    # ---- secondary: machinery per linker (state carried between frames)
    out["machinery"] = {
        "hard20": {"state": "k track positions (2k floats)", "params": 1},
        "soft": {"state": "k track positions (2k floats)", "params": 1},
        "truepda": {"state": "k Kalman means x (4) + covariances P (4x4)",
                    "params": 5},
        "truejpda": {"state": "k Kalman means x (4) + covariances P (4x4) "
                              "+ joint-event table", "params": 5},
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "arms"}, indent=1))
    for a in arms:
        r = out["arms"][a]
        print(f"{a:9s} {r['ms_per_window_median']:8.3f} ms/window "
              f"[{r['ms_per_window_iqr'][0]:.3f}, {r['ms_per_window_iqr'][1]:.3f}]"
              f"  {r['us_per_frame_median']:7.2f} us/frame  by k {r['by_k']}")
    print("wrote", args.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="time", choices=["peaks", "time"])
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--k", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--side", default="val")
    ap.add_argument("--order", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--peaks", default="runs/time_peaks.npz")
    ap.add_argument("--out", default="runs/time_association.json")
    args = ap.parse_args()
    assert args.side != "test", "test is closed"
    if args.stage == "peaks":
        stage_peaks(args)
    else:
        stage_time(args)


if __name__ == "__main__":
    main()
