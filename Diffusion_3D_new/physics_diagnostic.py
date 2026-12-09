"""Do predicted 3D cubes obey the physics that a physics-informed loss would enforce?

Uses whole-map cubes saved by spatial_eval_starforge.py (maps_*.npz: truth, per-pixel model mean/one draw, spatial
model mean/one draw; 64 x 64 sightlines x 64 cells) and the observed emission of the same maps.

1. Emission consistency (optically thin forward model). For band b:
       I_b = C_b * sum_k rho_k * B_nu_b(T_k)
   C_b (opacity x cell length, per band) is fitted on the TRUE cubes. Reported: rms of log10 I_model - log10 I_obs
   for the truth (how good the thin model is), and for each model's posterior mean and single draw.
   The sum ignores the order of the cells, so this can only test the "what is along the sightline" part.

2. Shielding (external heating). For every cell the dust column to the box edge along the 6 axis directions is
   computed from the density cube. A regression T = f(sorted 6 log-columns, local log rho, min log-column) is fitted
   on the TRUE cubes of half of the maps and scored on the true cubes of the other half (how tightly real clouds
   follow the relation; also vs local density alone). The same f is then applied to the predicted cubes on the
   held-out maps: if predicted temperatures violate f much more than the truth does, a shielding loss could help
   (it ties WHERE the dense gas is to the temperatures the emission demands).

Usage: python physics_diagnostic.py EVAL_DIR [-o OUT]   (EVAL_DIR e.g. .../I_F_energy_score/eval_val16)
"""
import argparse
import glob
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

H_PL, K_B, C_L = 6.62607015e-27, 1.380649e-16, 2.99792458e10
N = 64


def log_planck(lam_um, T):
    """ln B_nu(T) (cgs, up to a constant per band), stable for huge h nu / kT."""
    nu = C_L / (lam_um * 1e-4)
    x = H_PL * nu / (K_B * np.maximum(T, 1.0))
    return 3 * np.log(nu) - np.where(x > 30, x, np.log(np.expm1(np.minimum(x, 30))))


def log10_thin_emission(cube, lams):
    """cube (..., 128) [log10 rho, T]; returns (..., n_bands) log10 sum_k rho_k B_nu(T_k) (no C_b)."""
    lr, T = cube[..., :N] * np.log(10), cube[..., N:]
    out = []
    for lam in lams:
        a = lr + log_planck(lam, T)
        m = a.max(-1, keepdims=True)
        out.append((m[..., 0] + np.log(np.exp(a - m).sum(-1))) / np.log(10))
    return np.stack(out, -1)


def shielding_features(cube):
    """cube (64 rows, 64 cols, 128). Features per cell: sorted log10 columns to the 6 box faces, local log10 rho,
    min log10 column. Returns (64*64*64, 8) and the temperatures (64*64*64,)."""
    lr, T = cube[..., :N], cube[..., N:]
    rho = 10.0 ** lr
    cols = []
    for ax in range(3):
        c = np.cumsum(rho, ax) - 0.5 * rho                        # towards the low-index face, incl. half the cell
        cr = np.flip(np.cumsum(np.flip(rho, ax), ax), ax) - 0.5 * rho
        cols += [c, cr]
    lc = np.log10(np.stack(cols, -1) + 1e-40)                     # (64, 64, 64, 6)
    f = np.concatenate([np.sort(lc, -1), lr[..., None], lc.min(-1, keepdims=True)], -1)
    return f.reshape(-1, 8), T.reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_dir")
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(a.eval_dir.rstrip("/")), "physics_diagnostic")
    os.makedirs(out, exist_ok=True)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from common import load_config
    from spatial_data import load_starforge_maps
    import pandas as pd
    cfg = load_config(os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "base.py"))
    bands = pd.read_csv("/home/ilion/0/sjafaritabar/STARFORGE/wavelength_telescope_mapping.csv")
    lams = bands.wavelength_um.values
    assert [f"{b}_I_log" for b in bands.column_name] == list(cfg.y_col_names)
    summ = np.load(os.path.join(a.eval_dir, "spatial", "eval", "posterior_summary.npz"))
    split, map_ids = str(summ["split"]), summ["maps"]
    _, ym, _ = load_starforge_maps(cfg.starforge_root, split, cfg.x_col_names, cfg.y_col_names, cfg.data_temp_dir)
    files = sorted(glob.glob(os.path.join(a.eval_dir, "maps_*.npz")), key=lambda f: int(f.split("_")[-1][:-4]))
    recs = [dict(np.load(f)) for f in files]
    keys = [("truth", "truth"), ("per-pixel mean", "slos_mean"), ("per-pixel one draw", "slos_draw"),
            ("spatial mean", "spatial_mean"), ("spatial one draw", "spatial_draw")]
    keys = [k for k in keys if k[1] in recs[0]]
    L = [f"{len(recs)} {split} maps, whole 64x64x64 cubes\n", "1. Emission consistency (optically thin forward model, "
         "C_b fitted on the true cubes); rms of log10 I_model - log10 I_obs [dex]"]
    yobs = np.stack([np.asarray(ym[m], dtype=np.float64) for m in map_ids])             # (maps, 64, 64, 38)
    emis = {k: np.stack([log10_thin_emission(r[key], lams) for r in recs]) for k, key in keys}
    logC = np.median((yobs - emis["truth"]).reshape(-1, len(lams)), 0)
    groups = [("mid-IR (3.4-25 um)", lams < 30), ("far-IR / submm (>= 53 um)", lams >= 30)]
    hdr = f"   {'cube':22s}" + "".join(f"{g:>28s}" for g, _ in groups) + "   worst band"
    L.append(hdr)
    for k, _ in keys:
        r = (emis[k] + logC - yobs).reshape(-1, len(lams))
        rms_b = np.sqrt((r ** 2).mean(0))
        L.append(f"   {k:22s}" + "".join(f"{np.sqrt((r[:, g] ** 2).mean()):28.4f}" for _, g in groups)
                 + f"   {bands.column_name[np.argmax(rms_b)]} {rms_b.max():.3f}")
    L.append("   (truth row = accuracy of the thin model itself; a model row close to it = its cubes already reproduce "
             "the emission)\n")

    L.append("2. Shielding: T = f(columns to the 6 box faces, local density), fitted on true cubes of maps 0-7")
    fit_maps, test_maps = range(0, len(recs) // 2), range(len(recs) // 2, len(recs))
    Xf, yf = zip(*[shielding_features(recs[i]["truth"]) for i in fit_maps])
    Xf, yf = np.concatenate(Xf), np.concatenate(yf)
    rng = np.random.default_rng(0)
    sub = rng.choice(len(yf), min(len(yf), 600_000), replace=False)
    f_full = HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(Xf[sub], yf[sub])
    f_loc = HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(Xf[sub][:, [6]], yf[sub])
    Xt, yt = zip(*[shielding_features(recs[i]["truth"]) for i in test_maps])
    Xt, yt = np.concatenate(Xt), np.concatenate(yt)
    var = yt.var()
    for nm, f, cols in [("local density only", f_loc, [6]), ("shielding + local density", f_full, slice(None))]:
        res = f.predict(Xt[:, cols]) - yt
        L.append(f"   true cubes of maps 8-15, {nm:26s}: rms residual {np.sqrt((res ** 2).mean()):.3f} K, "
                 f"R^2 {1 - res.var() / var:.3f}")
    L.append("   same relation applied to each cube on maps 8-15 (rms of T_cube - f(density of that cube)) [K]:")
    for k, key in keys:
        X, y = zip(*[shielding_features(recs[i][key]) for i in test_maps])
        res = f_full.predict(np.concatenate(X)) - np.concatenate(y)
        L.append(f"   {k:22s} {np.sqrt((res ** 2).mean()):.3f}")
    L.append("   (a model row much larger than the truth row = its temperatures do not fit where its dense gas is)")
    txt = "\n".join(L) + "\n"
    print(txt)
    open(os.path.join(out, "summary.txt"), "w").write(txt)
    print(os.path.join(out, "summary.txt"))


if __name__ == "__main__":
    main()
