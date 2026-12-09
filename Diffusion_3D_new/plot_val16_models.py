"""Figures comparing several spatial models sampled on the same maps (eval_val16 / eval_test* runs), with the
per-pixel model as reference if available (taken from a run that sampled it on the same maps, pixels and noise: --ref).
Without --ref the per-pixel model is left out and the map picks use the last model's change vs the first model.
--label names the map set in titles (validation / test).

  posterior_hist.png                   posterior samples vs truth (colour = number of samples), one row per model
  point_estimates_<model>.png          via plot_point_estimates.py (median / mean / MAP vs truth)
  cube_map<i>_<quantity>_mean.png      64 depth layers: truth | per-pixel | each model, posterior means
                                       (map with the median and the map with the smallest improvement of the first
                                       spatial model over the per-pixel model)
  cube_map<i>_<quantity>_draw.png      the same for ONE posterior sample (shows single-sample texture), median map

Usage: python plot_val16_models.py [--ref DIR_WITH_SLOS] [--label test] NAME=EVAL_DIR [NAME=EVAL_DIR ...] -o OUT
"""
import argparse
import glob
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from plot_honest_eval import QTY, layer_figure


def posterior_hist(rows, t, out, title):
    nb = 100
    lims = [list(np.percentile(t[:, sl], [0.1, 99.9])) for _, _, sl, _, _ in QTY]
    fig, axes = plt.subplots(len(rows), 2, figsize=(11.5, 5.2 * len(rows)))
    fig.subplots_adjust(left=0.08, right=0.95, top=1 - 1.3 / (5.2 * len(rows)), bottom=0.04, hspace=0.35, wspace=0.28)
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
            ax.set_title(f"{rn}\nRMSE {np.sqrt(np.mean((S[:, :, sl].mean(1) - t[:, sl]) ** 2)):.3f} {unit} | "
                         f"68% coverage {cov:.3f} | 68% half-width {np.median(hi - lo) / 2:.3f} {unit}", fontsize=9)
            ax.set_xlabel(f"true {lab}")
            ax.set_ylabel(f"posterior samples {lab}")
            if i == 0 and q == 0:
                ax.legend(loc="upper left", fontsize=8.5, facecolor="0.3", labelcolor="w")
            fig.colorbar(im, ax=ax, shrink=0.85, label="number of posterior samples")
    fig.suptitle(title, fontsize=11)
    path = os.path.join(out, "posterior_hist.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(path, flush=True)


def map_files(d):
    return sorted(glob.glob(os.path.join(d, "maps_*.npz")), key=lambda f: int(f.split("_")[-1][:-4]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=None, help="eval dir that also holds the per-pixel model (slos)")
    ap.add_argument("--label", default="validation", help="map set name for titles")
    ap.add_argument("models", nargs="+", help="NAME=EVAL_DIR")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--layers", default=None,
                    help="comma-separated depth cells for the cube figures (default all 64)")
    ap.add_argument("--suffix", default="_sel", help="file-name suffix of the cube figures when --layers is given")
    ap.add_argument("--cubes-only", action="store_true", help="skip the posterior histogram and point-estimate figures")
    ap.add_argument("--no-ref-column", action="store_true",
                    help="cube figures without the per-pixel column (--ref still picks the maps)")
    a = ap.parse_args()
    layers = None if a.layers is None else [int(v) for v in a.layers.split(",")]
    suffix = "" if layers is None else a.suffix
    os.makedirs(a.out, exist_ok=True)
    models = [m.split("=", 1) for m in a.models]
    if a.ref:
        ref = np.load(os.path.join(a.ref, "slos", "eval", "posterior_summary.npz"))
        rows = [("per-pixel model", ref["samples"].astype(np.float64))]
    else:
        ref = np.load(os.path.join(models[0][1], "spatial", "eval", "posterior_summary.npz"))
        rows = []
    t = ref["x_true"]
    for nm, d in models:
        z = np.load(os.path.join(d, "spatial", "eval", "posterior_summary.npz"))
        assert np.array_equal(z["x_true"], t), f"{nm}: different maps/pixels"
        rows.append((nm, z["samples"].astype(np.float64)))
    if not a.cubes_only:
        posterior_hist(rows, t, a.out, f"Posterior samples vs truth on {len(np.unique(ref['test_index'] // 4096))} "
                       f"{a.label} maps ({len(t)} sightlines x 64 cells, 128 samples each), as sampled (no recalibration)"
                       "\ncolour = number of posterior samples per bin")

        # point estimates (existing script), one figure per model
        links = os.path.join(a.out, "runs")
        os.makedirs(links, exist_ok=True)
        targets = ([("per-pixel", os.path.join(a.ref, "slos"))] if a.ref else []) + [(nm, os.path.join(d, "spatial")) for nm, d in models]
        paths = []
        for nm, d in targets:
            p = os.path.join(links, nm)
            if os.path.islink(p):
                os.remove(p)
            os.symlink(os.path.realpath(d), p)
            paths.append(p)
        subprocess.run([sys.executable, "plot_point_estimates.py", *paths, "-o", a.out], check=True)

    # cubes
    mod_maps = {nm: [dict(np.load(f)) for f in map_files(d)] for nm, d in models}
    if a.ref:
        ref_maps = [dict(np.load(f)) for f in map_files(a.ref)]
        first, base, bkey, bname = models[0][0], ref_maps, "slos_mean", "per-pixel"
    else:
        ref_maps = mod_maps[models[0][0]]
        first, base, bkey, bname = models[-1][0], ref_maps, "spatial_mean", models[0][0]
    gain = np.array([np.sqrt(np.mean((m["spatial_mean"] - m["truth"]) ** 2) / np.mean((r[bkey] - r["truth"]) ** 2))
                     - 1 for m, r in zip(mod_maps[first], base)])
    order = np.argsort(gain)
    picks = [("median improvement", order[len(order) // 2], True), ("smallest improvement", order[-1], False)]
    for why, i, with_draw in picks:
        r = ref_maps[i]
        for lab, unit, sl, qn, cmap in QTY:
            cube = lambda arr: np.transpose(arr[:, :, sl], (2, 0, 1))
            for kind, key_ref, key_sp in [("mean", "slos_mean", "spatial_mean"), ("draw", "slos_draw", "spatial_draw")]:
                if kind == "draw" and not with_draw:
                    continue
                cols = [("ground truth", cube(r["truth"]))]
                if a.ref and not a.no_ref_column:
                    cols.append((f"per-pixel\n({'posterior mean' if kind == 'mean' else 'one sample'})", cube(r[key_ref])))
                cols += [(f"{nm}\n({'posterior mean' if kind == 'mean' else 'one sample'})", cube(mod_maps[nm][i][key_sp]))
                         for nm, _ in models]
                title = (f"{a.label} map {i} (box {r['box_id']}, view {r['view']}), {qn}, "
                         f"{'posterior means' if kind == 'mean' else 'one posterior sample each'}: {first} vs {bname} "
                         f"{100 * gain[i]:+.1f}% ({why} of the {len(gain)} maps)\ncell 0 = nearest the observer; "
                         "noise-free, all 38 bands")
                layer_figure(cols, lab, cmap, title, os.path.join(a.out, f"cube_map{i}_{qn}_{kind}{suffix}.png"),
                             layers=layers)


if __name__ == "__main__":
    main()
