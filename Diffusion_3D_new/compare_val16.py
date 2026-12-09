"""Compare spatial models sampled on the same 16 validation maps (spatial_eval_starforge.py --split val -n 16
--no-slos, out-name eval_val16). Test maps are not touched.

Per model, density and temperature:
  RMSE of the posterior mean; raw 68% coverage; mean |calibration error| over all levels; median 68% half-width;
  s needed for 68% coverage on these maps (an indicator of overconfidence, fitted in-sample);
  column density and mass-weighted T computed from the raw samples (median over samples) vs truth;
  texture of single samples: for every map and depth layer the radially averaged 2D power spectrum of one posterior
  draw and of the posterior mean vs the true layer, reported as mean |log10(P_model / P_true)| over wavenumbers
  (0 = same spatial texture as the truth; a too-smooth map has too little power at high wavenumber).
Plus the paired change of RMSE relative to the first model with a bootstrap over maps.

Usage: python compare_val16.py NAME=RUN_DIR [NAME=RUN_DIR ...] [-o OUT]
"""
import argparse
import glob
import os

import numpy as np

import recalibration_check as R

N = 64
QTY = [("density", slice(0, N), "dex"), ("temperature", slice(N, 2 * N), "K")]


def radial_ps(img):
    """Radially averaged power spectrum of (..., 64, 64) images, mean removed; returns (..., n_k)."""
    f = np.fft.fftshift(np.fft.fft2(img - img.mean((-2, -1), keepdims=True)), axes=(-2, -1))
    p = np.abs(f) ** 2
    ny, nx = img.shape[-2:]
    yy, xx = np.indices((ny, nx))
    r = np.hypot(yy - ny // 2, xx - nx // 2).astype(int)
    kmax = min(ny, nx) // 2
    out = np.stack([p[..., r == k].mean(-1) for k in range(1, kmax)], -1)
    return out


def texture(run, key, sl):
    """(mean |log10 P_model/P_true| over all wavenumbers, signed mean log10 ratio over the smallest scales
    (upper half of wavenumbers): > 0 = too much small-scale structure (noisy), < 0 = too smooth)."""
    errs, small = [], []
    for f in sorted(glob.glob(os.path.join(run, "maps_*.npz"))):
        z = np.load(f)
        t = np.transpose(z["truth"][:, :, sl], (2, 0, 1))
        m = np.transpose(z[key][:, :, sl], (2, 0, 1))
        lr = np.log10(radial_ps(m) / radial_ps(t))
        errs.append(np.abs(lr).mean())
        small.append(lr[..., lr.shape[-1] // 2:].mean())
    return float(np.mean(errs)), float(np.mean(small))


def integrated(x):
    rho = 10.0 ** x[..., :N]
    return np.log10(rho.sum(-1)), (rho * x[..., N:]).sum(-1) / rho.sum(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="NAME=DIR, DIR = <run>/eval_val16")
    ap.add_argument("-o", "--out", default="output/spatial_allbands/compare_val16")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = [r.split("=", 1) for r in a.runs]
    L, means, ref = [], {}, None
    for name, d in runs:
        z = np.load(os.path.join(d, "spatial", "eval", "posterior_summary.npz"))
        S, t, maps = z["samples"].astype(np.float64), z["x_true"], z["test_index"] // 4096
        if ref is None:
            ref = (t, maps)
        assert np.array_equal(t, ref[0]), f"{name}: different validation pixels"
        means[name] = S.mean(1)
        L.append(f"== {name}")
        for q, sl, unit in QTY:
            p = R.prep(S[:, :, sl], t[:, sl])
            cov = R.coverage(p, 1.0)
            s = R.fit_s(p, slice(None))
            L.append(f"  {q:11s} RMSE {np.sqrt((p['r'] ** 2).mean()):.4f} {unit:3s} | 68% cov {cov[R.I68]:.3f} | "
                     f"calib err {np.mean(np.abs(cov - R.LEVELS)):.3f} | 68% half-width "
                     f"{np.median(p['hi'][R.I68] - p['lo'][R.I68]) / 2:.3f} | s needed {s:.2f} | texture |dlogP| (small-scale "
                     "signed): one draw {:.3f} ({:+.2f}), mean {:.3f} ({:+.2f})".format(
                         *texture(d, 'spatial_draw', sl), *texture(d, 'spatial_mean', sl)))
        ct, tt = integrated(t)
        cs, ts = integrated(S)
        L.append(f"  from samples: column RMSE {np.sqrt(np.mean((np.median(cs, 1) - ct) ** 2)):.4f} dex | "
                 f"mass-weighted T RMSE {np.sqrt(np.mean((np.median(ts, 1) - tt) ** 2)):.4f} K")
    t, maps = ref
    um = np.unique(maps)
    rng = np.random.default_rng(0)
    base = runs[0][0]
    L.append(f"\nRMSE change vs {base} (bootstrap over {len(um)} validation maps)")
    for name, _ in runs[1:]:
        for q, sl in [("overall", slice(None))] + [(q, sl) for q, sl, _ in QTY]:
            e0 = np.array([((means[base][maps == u][:, sl] - t[maps == u][:, sl]) ** 2).mean() for u in um])
            e1 = np.array([((means[name][maps == u][:, sl] - t[maps == u][:, sl]) ** 2).mean() for u in um])
            f = lambda i: np.sqrt(e1[i].mean() / e0[i].mean()) - 1
            bs = [f(rng.integers(0, len(um), len(um))) for _ in range(5000)]
            L.append(f"  {name:22s} {q:11s} {100 * f(np.arange(len(um))):+.1f}% "
                     f"[{100 * np.percentile(bs, 2.5):+.1f}, {100 * np.percentile(bs, 97.5):+.1f}]  "
                     f"maps better {(e1 < e0).sum()}/{len(um)}")
    txt = "\n".join(L) + "\n"
    print(txt)
    open(os.path.join(a.out, "summary.txt"), "w").write(txt)


if __name__ == "__main__":
    main()
