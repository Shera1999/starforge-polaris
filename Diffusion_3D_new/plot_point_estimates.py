"""Point estimate vs truth for each run: posterior median, mean and MAP; density and temperature.

Reads <run>/eval/posterior_summary.npz (test_edm.py). All 64 cells of every test sightline are pooled.
Usage: python plot_point_estimates.py RUN_DIR [RUN_DIR ...] [-o OUT_DIR]
Writes OUT_DIR/point_estimates_<run>.png (default OUT_DIR: output/eval_comparison).
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

ESTIMATES = [("x_p50", "posterior median"), ("x_mean", "posterior mean"), ("x_map", "MAP (KDE peak)")]
QUANTITIES = [(r"log$_{10}\,\rho_{\rm dust}$ [g cm$^{-3}$]", "dex", 3), (r"$T_{\rm dust}$ [K]", "K", 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("-o", "--out", default="output/eval_comparison")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for run in a.runs:
        d = np.load(os.path.join(run, "eval", "posterior_summary.npz"))
        name = os.path.basename(os.path.normpath(run)).replace("starforge_slos_edm_", "")
        n = d["x_true"].shape[1] // 2
        fig, axes = plt.subplots(2, 3, figsize=(15, 9.4), constrained_layout=True)
        for row, ((qlab, unit, nd), sl) in enumerate(zip(QUANTITIES, (slice(0, n), slice(n, 2 * n)))):
            t = d["x_true"][:, sl].ravel()
            lims = list(np.percentile(t, [0.1, 99.9]))
            pad = 0.03 * (lims[1] - lims[0])
            lims = [lims[0] - pad, lims[1] + pad]
            for col, (key, elab) in enumerate(ESTIMATES):
                ax = axes[row, col]
                p = d[key][:, sl].ravel()
                m = ax.hist2d(t, p, bins=110, range=[lims, lims], norm=LogNorm(), cmap="viridis")[3]
                ax.plot(lims, lims, "w--", lw=1)
                err = p - t
                ax.set_title(f"{elab}: RMSE {np.sqrt(np.mean(err ** 2)):.{nd}f} {unit}, "
                             f"bias {np.mean(err):+.{nd}f} {unit}", fontsize=10)
                ax.set_xlabel(f"true {qlab}")
                ax.set_ylabel(f"{elab} {qlab}")
                ax.set_aspect("equal")
            fig.colorbar(m, ax=axes[row, :], label="cells", shrink=0.9)
        fig.suptitle(f"{name}: point estimate vs truth ({len(d['x_true'])} test sightlines x {n} cells)")
        out = os.path.join(a.out, f"point_estimates_{name}.png")
        fig.savefig(out, dpi=120)
        plt.close(fig)
        print(out)


if __name__ == "__main__":
    main()
