#!/usr/bin/env python3
"""
H1a feasibility study: k-WTA versus the PV divisive operator.

Decision log D-15, open question Q-08 (HALO thesis). Standalone, no HALO import.

Model (decisions D-12, D-13):
  * N_COLS columns, each with frozen random binary proximal connections to N_IN
    inputs (connection probability P_CONN). Learning and boosting are off.
  * Drive  d_i = sum_j W_ij x_j  (identical vector in both arms).
  * k-WTA: the K units with the highest d_i are active (K = 2 % of 2048 = 41).
  * PV:    r_i = d_i / (eps + lambda * mean_j d_j),  active if r_i > theta.
           lambda = 1. eps is given relative to the mean drive at the reference
           input (eps_rel = eps / dbar_ref). theta is calibrated per (eps, seed)
           so that the mean PV assembly at the reference input (binary, 8 %
           density) is K, the same operating point as k-WTA.
Input shapes (each swept from weak to strong):
  density    : fresh binary patterns, density 0.5 % to 40 % (magnitude AND
               shape of the drive change together; the earlier prototype)
  gain       : fixed binary 8 % patterns multiplied by a gain g (magnitude
               only, the "contrast" manipulation)
  lognormal  : fixed graded lognormal input rates (mean 0.08) times g
  background : fixed binary 8 % pattern plus a uniform background rate b on
               every other input (non-specific drive, lower contrast)
Usage:  python h1a_feasibility.py --out results_h1a --seeds 5
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

N_COLS, N_IN, P_CONN = 2048, 1024, 0.25
K = 41
REF_DENSITY = 0.08
EPS_REL = (0.0, 0.1, 0.3, 1.0, 3.0, 10.0)
THETA_MULT = (0.8, 0.9, 1.0, 1.1, 1.2)
N_PATTERNS, N_CAL, N_LEVELS = 20, 50, 14
SHAPES = ("density", "gain", "lognormal", "background")
LEVELS = {
    "density": np.geomspace(0.005, 0.40, N_LEVELS),
    "gain": np.geomspace(0.03, 5.0, N_LEVELS),
    "lognormal": np.geomspace(0.03, 5.0, N_LEVELS),
    "background": np.concatenate([[0.0], np.geomspace(0.002, 0.5, N_LEVELS - 1)]),
}


def make_connections(rng, p_conn=None):
    p = P_CONN if p_conn is None else p_conn
    return (rng.random((N_COLS, N_IN)) < p).astype(np.float32)


def binary_patterns(rng, n, density):
    X = np.zeros((n, N_IN), np.float32)
    w = max(1, int(round(density * N_IN)))
    for r in range(n):
        X[r, rng.choice(N_IN, w, replace=False)] = 1.0
    return X


def make_input(shape, level, rng, base_bin, base_ln):
    if shape == "density":
        return binary_patterns(rng, N_PATTERNS, level)
    if shape == "gain":
        return base_bin * level
    if shape == "lognormal":
        return base_ln * level
    if shape == "background":
        return base_bin + level * (1.0 - base_bin)
    raise ValueError(shape)


def pv_response(D, eps):
    dbar = D.mean(axis=1, keepdims=True)
    return D / np.maximum(eps + dbar, 1e-12)


def calibrate_theta(D_cal, eps, k=K, iters=80):
    """theta such that the mean PV assembly over the calibration set is k."""
    R = pv_response(D_cal, eps)
    lo, hi = 0.0, float(R.max())
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if (R > mid).sum(1).mean() > k:
            lo = mid
        else:
            hi = mid
    s_lo, s_hi = (R > lo).sum(1).mean(), (R > hi).sum(1).mean()
    return (lo, s_lo) if abs(s_lo - k) < abs(s_hi - k) else (hi, s_hi)


def run_sweep(seeds=range(5), eps_rel=EPS_REL, theta_mult=THETA_MULT, p_conn=None):
    rows, cal_rows, violations = [], [], 0
    for seed in seeds:
        rng = np.random.default_rng(seed)
        W = make_connections(rng, p_conn)
        D_cal = binary_patterns(rng, N_CAL, REF_DENSITY) @ W.T
        dbar_ref = float(D_cal.mean())
        theta = {}
        for e in eps_rel:
            th, s = calibrate_theta(D_cal, e * dbar_ref)
            theta[e] = th
            cal_rows.append(dict(seed=seed, eps_rel=e, eps=e * dbar_ref,
                                 dbar_ref=dbar_ref, theta=th, ref_size=s))
        base_bin = binary_patterns(rng, N_PATTERNS, REF_DENSITY)
        base_ln = rng.lognormal(0.0, 1.0, (N_PATTERNS, N_IN)).astype(np.float32)
        base_ln *= REF_DENSITY / base_ln.mean(axis=1, keepdims=True)
        for shape in SHAPES:
            for level in LEVELS[shape]:
                D = make_input(shape, level, rng, base_bin, base_ln) @ W.T
                rel = float(D.mean() / dbar_ref)
                for e in eps_rel:
                    R = pv_response(D, e * dbar_ref)
                    for m in theta_mult:
                        act = R > theta[e] * m
                        sizes = act.sum(1)
                        if m == 1.0:  # PV set must be the top-m units by drive
                            lo_act = np.where(act, D, np.inf).min(1)
                            hi_ina = np.where(~act, D, -np.inf).max(1)
                            violations += int((lo_act < hi_ina).sum())
                        rows.append(dict(seed=seed, shape=shape, level=float(level),
                                         rel_drive=rel, eps_rel=e, theta_mult=m,
                                         size_mean=float(sizes.mean()),
                                         size_sd=float(sizes.std()),
                                         frac_empty=float((sizes == 0).mean()),
                                         kwta_size=K))
    return pd.DataFrame(rows), pd.DataFrame(cal_rows), violations


def curves(df, theta_mult=1.0):
    d = df[np.isclose(df.theta_mult, theta_mult)]
    return (d.groupby(["shape", "eps_rel", "level"])
             .agg(rel_drive=("rel_drive", "mean"), size=("size_mean", "mean"),
                  size_sd_seeds=("size_mean", "std"),
                  frac_empty=("frac_empty", "mean"))
             .reset_index())


def summarise(df):
    out = []
    for (shape, e), c in curves(df).groupby(["shape", "eps_rel"]):
        c = c.sort_values("rel_drive")
        x, y = np.log(c.rel_drive.values), c["size"].values
        sel = (c.rel_drive.values >= 0.5) & (c.rel_drive.values <= 2.0) & (y > 0)
        slope = np.polyfit(x[sel], np.log(y[sel]), 1)[0] if sel.sum() >= 2 else np.nan
        at = lambda r: float(np.interp(np.log(r), x, y))
        win = c[(c.rel_drive >= 0.25) & (c.rel_drive <= 4.0)]
        weak = c[(c.rel_drive < 1) & (c.frac_empty >= 0.5)]
        strong = c[(c.rel_drive > 1) & (c.frac_empty >= 0.5)]
        out.append(dict(
            shape=shape, eps_rel=e, slope_loglog_at_ref=slope,
            size_at_0p25x=at(0.25), size_at_1x=at(1.0), size_at_4x=at(4.0),
            size_min_0p25_4x=float(win["size"].min()),
            size_max_0p25_4x=float(win["size"].max()),
            empty_up_to_weak_drive=float(weak.rel_drive.max()) if len(weak) else np.nan,
            empty_from_strong_drive=float(strong.rel_drive.min()) if len(strong) else np.nan,
            gate_size_varies=bool(win["size"].max() > 1.5 * max(win["size"].min(), 1e-9)
                                  or len(weak) or len(strong)),
            gate_empty_reachable=bool(len(weak) or len(strong))))
    return pd.DataFrame(out)


FINE_EPS = tuple(np.round(np.geomspace(0.03, 3.0, 15), 4)) + (0.0,)


def run_fine(seeds=range(5), p_conns=(0.1, 0.25, 0.5)):
    """Summary metrics on a fine eps grid for several connection probabilities."""
    parts = []
    for pc in p_conns:
        d, _, v = run_sweep(seeds, eps_rel=FINE_EPS, theta_mult=(1.0,), p_conn=pc)
        assert v == 0
        sm = summarise(d); sm["p_conn"] = pc; parts.append(sm)
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_h1a")
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df, cal, viol = run_sweep(range(a.seeds))
    df.to_csv(out / "h1a_sweep.csv", index=False)
    cal.to_csv(out / "h1a_calibration.csv", index=False)
    summarise(df).to_csv(out / "h1a_summary.csv", index=False)
    print("top-m nesting violations:", viol)
    fine = run_fine(range(a.seeds))
    fine.to_csv(out / "h1a_fine_eps_pconn.csv", index=False)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import h1a_figures
        h1a_figures.save_all(df, out, fine)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
