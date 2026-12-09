"""B-field point estimates vs truth (the B analogue of plot_point_estimates.py).

One figure per model: rows = orientation psi_B [deg], sin^2 gamma_B, log10|B|; columns = posterior mean, posterior
median, MAP (KDE peak), as written by evaluate.py. psi is taken from the (cos 2psi, sin 2psi) estimate, so the
"posterior mean" psi is the circular mean of the draws; its error is the headless angle difference (0..90 deg).
All 64 cells of the 160 comparison sightlines of each val16 map are pooled.
Usage: python tools/bfield_point_estimates.py NAME=EVAL_DIR [...] -o OUT_DIR  -> OUT_DIR/point_estimates_<NAME>.png
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

N = 64
C, S, G, B = (slice(i * N, (i + 1) * N) for i in range(4))
ESTIMATES = [("x_mean", "posterior mean"), ("x_p50", "posterior median"), ("x_map", "MAP (KDE peak)")]


def psi_deg(c, s):
    return 0.5 * np.degrees(np.arctan2(s, c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="NAME=EVAL_DIR")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for nm, d in (m.split("=", 1) for m in a.models):
        z = np.load(os.path.join(d, "spatial", "eval", "posterior_summary.npz"))
        t = z["x_true"].astype(np.float64)
        fig, axes = plt.subplots(3, 3, figsize=(15, 14), constrained_layout=True)
        rows = [(r"$\psi_B$ [deg]", "deg", 1, lambda x: psi_deg(x[:, C], x[:, S]), True),
                (r"$\sin^2\gamma_B$", "", 3, lambda x: x[:, G], False),
                (r"log$_{10}|B|$ [$\mu$G]", "dex", 3, lambda x: x[:, B], False)]
        for r, (lab, unit, nd, get, angle) in enumerate(rows):
            tt = get(t).ravel()
            lims = [-90.0, 90.0] if angle else list(np.percentile(tt, [0.1, 99.9]))
            if not angle:
                pad = 0.03 * (lims[1] - lims[0])
                lims = [lims[0] - pad, lims[1] + pad]
            for c, (key, elab) in enumerate(ESTIMATES):
                ax = axes[r, c]
                p = get(z[key].astype(np.float64)).ravel()
                h = ax.hist2d(tt, p, bins=110, range=[lims, lims], norm=LogNorm(), cmap="viridis")[3]
                ax.plot(lims, lims, "w--", lw=1)
                if angle:
                    e = np.abs((p - tt + 90.0) % 180.0 - 90.0)
                    txt = f"{elab}: median err {np.median(e):.1f} deg, mean {e.mean():.1f} deg"
                else:
                    e = p - tt
                    txt = f"{elab}: RMSE {np.sqrt(np.mean(e ** 2)):.{nd}f} {unit}, bias {e.mean():+.{nd}f} {unit}"
                ax.set_title(txt, fontsize=10)
                ax.set_xlabel(f"true {lab}")
                ax.set_ylabel(f"{elab} {lab}")
                ax.set_aspect("equal")
            fig.colorbar(h, ax=axes[r, :], label="cells", shrink=0.9)
        fig.suptitle(f"{nm}: B-field point estimate vs truth ({len(t)} val16 sightlines x {N} cells; "
                     r"$\psi$ wraps at $\pm 90^\circ$)")
        out = os.path.join(a.out, f"point_estimates_{nm}.png")
        fig.savefig(out, dpi=110)
        plt.close(fig)
        print(out, flush=True)


if __name__ == "__main__":
    main()
