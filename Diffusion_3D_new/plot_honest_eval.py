"""Figures for the honest evaluation of a spatial model (spatial_eval_starforge.py outputs, see honest_eval.py).

  posterior_hist.png         posterior samples vs truth (colour = number of samples per bin) for the per-pixel model,
                             the spatial model as sampled, and the spatial model after recalibration with the s fitted
                             on the validation maps; density and temperature
  cube_<map>_<quantity>.png  64 depth layers of a whole fresh test map: truth | per-pixel posterior mean |
                             spatial posterior mean, one shared colour scale per figure (two maps: the one with the median
                             improvement and the one with the smallest improvement of the spatial model)

Usage: python plot_honest_eval.py --val VAL_DIR --test TEST_DIR [-o OUT] [--name-spatial NAME]
"""
import argparse
import glob
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

import recalibration_check as R

N = 64
QTY = [(r"log$_{10}\,\rho_{\rm dust}$ [g cm$^{-3}$]", "dex", slice(0, N), "density", "viridis"),
       (r"$T_{\rm dust}$ [K]", "K", slice(N, 2 * N), "temperature", "inferno")]


def load(d, model):
    z = np.load(os.path.join(d, model, "eval", "posterior_summary.npz"))
    return z["samples"].astype(np.float64), z["x_true"]


def posterior_hist(val, test, name_sp, out):
    rows = []
    Sp, t = load(test, "slos")
    rows.append(("per-pixel model", Sp))
    Ss, _ = load(test, "spatial")
    rows.append((f"{name_sp}, as sampled", Ss))
    Sv, tv = load(val, "spatial")
    Sr = Ss.copy()
    svals = []
    for _, _, sl, _, _ in QTY:
        s = R.fit_s(R.prep(Sv[:, :, sl], tv[:, sl]), slice(None))
        m = Ss[:, :, sl].mean(1, keepdims=True)
        Sr[:, :, sl] = m + s * (Ss[:, :, sl] - m)
        svals.append(s)
    rows.append((f"{name_sp}, recalibrated (s = {svals[0]:.2f} / {svals[1]:.2f}, fitted on validation maps)", Sr))
    nb = 100
    lims = [list(np.percentile(t[:, sl], [0.1, 99.9])) for _, _, sl, _, _ in QTY]
    fig, axes = plt.subplots(3, 2, figsize=(11.5, 16))
    fig.subplots_adjust(left=0.08, right=0.95, top=0.93, bottom=0.04, hspace=0.32, wspace=0.28)
    for q, (lab, unit, sl, _, _) in enumerate(QTY):
        e = np.linspace(*lims[q], nb + 1)
        H = [np.histogram2d(np.broadcast_to(t[:, None, sl], S[:, :, sl].shape).ravel(), S[:, :, sl].ravel(),
                            bins=[e, e])[0] for _, S in rows]
        vmax = max(h.max() for h in H)
        c = 0.5 * (e[1:] + e[:-1])
        for i, ((rn, S), h) in enumerate(zip(rows, H)):
            ax = axes[i, q]
            im = ax.pcolormesh(e, e, np.where(h > 0, h, np.nan).T, norm=LogNorm(vmin=1, vmax=vmax), cmap="viridis",
                               shading="flat")
            tt = np.broadcast_to(t[:, None, sl], S[:, :, sl].shape).ravel()
            ss = S[:, :, sl].ravel()
            idx = np.digitize(tt, e) - 1
            pct = np.full((nb, 3), np.nan)
            for b in range(nb):
                mb = idx == b
                if mb.sum() > 2000:
                    pct[b] = np.percentile(ss[mb], [16, 50, 84])
            ax.plot(c, pct[:, 1], "w-", lw=1.5, label="median of samples")
            ax.plot(c, pct[:, 0], "w:", lw=1.2, label="16-84% of samples")
            ax.plot(c, pct[:, 2], "w:", lw=1.2)
            ax.plot(lims[q], lims[q], "r--", lw=1, label="1:1")
            ax.set_xlim(lims[q]); ax.set_ylim(lims[q]); ax.set_aspect("equal")
            lo, hi = np.quantile(S[:, :, sl], [0.16, 0.84], axis=1)
            cov = ((t[:, sl] >= lo) & (t[:, sl] <= hi)).mean()
            hw = np.median(hi - lo) / 2
            rmse = np.sqrt(np.mean((S[:, :, sl].mean(1) - t[:, sl]) ** 2))
            ax.set_title(f"{rn}\nRMSE {rmse:.3f} {unit} | 68% coverage {cov:.3f} | 68% half-width {hw:.3f} {unit}",
                         fontsize=9)
            ax.set_xlabel(f"true {lab}")
            ax.set_ylabel(f"posterior samples {lab}")
            if i == 0 and q == 0:
                ax.legend(loc="upper left", fontsize=8.5, facecolor="0.3", labelcolor="w")
            fig.colorbar(im, ax=ax, shrink=0.85, label="number of posterior samples")
    fig.suptitle(f"Posterior samples vs truth on {len(np.unique(np.load(os.path.join(test, 'slos', 'eval', 'posterior_summary.npz'))['test_index'] // 4096))} "
                 f"fresh test maps ({len(t)} sightlines x {N} cells, {S.shape[1]} samples each), noise-free, all 38 bands\n"
                 "colour = number of posterior samples per bin", fontsize=11)
    path = os.path.join(out, "posterior_hist.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(path, flush=True)


def layer_figure(cols, label, cmap, title, out, layers=None):
    """cols: list of (name, cube (64 cells, 64, 64)), first = truth. One row per depth cell in `layers` (default all);
    the colour range and the whole-cube RMSE always use all cells."""
    true = cols[0][1]
    lo, hi = np.percentile(np.concatenate([c.ravel() for _, c in cols]), [0.5, 99.5])
    nc = len(cols)
    layers = list(range(true.shape[0])) if layers is None else list(layers)
    nr = len(layers)
    H = 2.45 * nr + 2.6
    fig, axes = plt.subplots(nr, nc, figsize=(2.75 * nc + 0.6, H), squeeze=False)
    fig.subplots_adjust(left=0.08, right=0.98, top=1 - 2.6 / H, bottom=0.25 / H, wspace=0.04, hspace=0.12)
    for row, k in enumerate(layers):
        for j, (nm, c) in enumerate(cols):
            im = axes[row, j].imshow(c[k], origin="lower", cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
            axes[row, j].set_xticks([]); axes[row, j].set_yticks([])
            if j > 0:
                axes[row, j].set_title(f"RMSE {np.sqrt(np.mean((c[k] - true[k]) ** 2)):.3f}", fontsize=7, pad=2)
        axes[row, 0].set_ylabel(f"cell {k}", fontsize=9)
    k0 = layers[0]
    for j, (nm, c) in enumerate(cols):
        extra = "" if j == 0 else f"\nwhole cube RMSE {np.sqrt(np.mean((c - true) ** 2)):.3f}"
        axes[0, j].set_title(f"{nm}{extra}" + ("" if j == 0 else
                             f"\nRMSE {np.sqrt(np.mean((c[k0] - true[k0]) ** 2)):.3f}"), fontsize=8, pad=4)
    cax = fig.add_axes([0.15, 1 - 1.5 / H, 0.72, 0.22 / H])
    fig.colorbar(im, cax=cax, orientation="horizontal", label=label)
    width = int((2.75 * nc + 0.6) * 13)            # ~characters per line at 8.5 pt
    title = "\n".join(textwrap.fill(line, width) for line in title.split("\n"))
    fig.text(0.5, 1 - 0.08 / H, title, ha="center", va="top", fontsize=8.5)
    fig.savefig(out, dpi=70)
    plt.close(fig)
    print(out, flush=True)


def cubes(test, name_sp, out):
    files = sorted(glob.glob(os.path.join(test, "maps_*.npz")), key=lambda f: int(f.split("_")[-1][:-4]))
    recs = [dict(np.load(f)) for f in files]
    gain = np.array([np.sqrt(np.mean((r["spatial_mean"] - r["truth"]) ** 2) / np.mean((r["slos_mean"] - r["truth"]) ** 2))
                     - 1 for r in recs])
    order = np.argsort(gain)
    picks = [("median improvement", order[len(order) // 2]), ("smallest improvement", order[-1])]
    for why, i in picks:
        r = recs[i]
        for lab, unit, sl, qn, cmap in QTY:
            cube = lambda a: np.transpose(a[:, :, sl], (2, 0, 1))      # (64 rows, 64 cols, cells) -> (cells, rows, cols)
            cols = [("ground truth", cube(r["truth"])), ("per-pixel model\n(posterior mean)", cube(r["slos_mean"])),
                    (f"{name_sp}\n(posterior mean)", cube(r["spatial_mean"]))]
            title = (f"fresh test map {i} (box {r['box_id']}, view {r['view']}), {qn}: whole-map change of the spatial "
                     f"model vs per-pixel {100 * gain[i]:+.1f}% ({why} of the {len(recs)} maps)\n"
                     "cell 0 = nearest the observer; noise-free, all 38 bands")
            layer_figure(cols, lab, cmap, title, os.path.join(out, f"cube_map{i}_{qn}.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--name-spatial", default="spatial model")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    posterior_hist(a.val, a.test, a.name_spatial, a.out)
    cubes(a.test, a.name_spatial, a.out)


if __name__ == "__main__":
    main()
