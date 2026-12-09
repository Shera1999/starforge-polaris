"""Prior histograms (counts of cells) of the B-field targets, per split of the STARFORGE + POLARIS dataset v1:
orientation psi_B [deg] (from cos 2psi, sin 2psi), cos 2psi_B, sin 2psi_B, sin^2 gamma_B, log10|B| [muG].
All 64 cells of every sightline. Top row linear, bottom row log y; once as counts, once normalised per split.
Writes output/bfield/priors/bfield_priors_{counts,density}.png/.pdf and counts.npz. Run from the repository root (low priority)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.getcwd())
from common import load_config
from data import load_starforge_split

OUT = "output/bfield/priors"
N = 64
QTY = [("psi", r"$\psi_B$ [deg]", np.linspace(-90, 90, 181)),
       ("cos2psi", r"$\cos 2\psi_B$", np.linspace(-1, 1, 201)),
       ("sin2psi", r"$\sin 2\psi_B$", np.linspace(-1, 1, 201)),
       ("sin2gamma", r"$\sin^2\gamma_B$", np.linspace(0, 1, 201)),
       ("logB", r"log$_{10}|B|$ [$\mu$G]", np.linspace(-1, 4, 501))]
SPLITS = [("train", "#1b5e9e"), ("val", "#d95f02"), ("test", "#1b9e77")]


def compute(cfg):
    counts = {}
    for split, _ in SPLITS:
        x, _ = load_starforge_split(cfg.starforge_root, split, cfg.x_col_names, cfg.y_col_names, cfg.data_temp_dir)
        h = {q: np.zeros(len(b) - 1) for q, _, b in QTY}
        ext = {q: [np.inf, -np.inf] for q, _, _ in QTY}
        for s in range(0, x.shape[0], 1 << 20):
            xb = np.asarray(x[s:s + (1 << 20)], dtype=np.float64)
            c, si, g, lb = (xb[:, i * N:(i + 1) * N].ravel() for i in range(4))
            vals = {"psi": 0.5 * np.degrees(np.arctan2(si, c)), "cos2psi": c, "sin2psi": si, "sin2gamma": g, "logB": lb}
            for q, _, b in QTY:
                h[q] += np.histogram(vals[q], bins=b)[0]
                ext[q] = [min(ext[q][0], vals[q].min()), max(ext[q][1], vals[q].max())]
        for q, _, _ in QTY:
            counts[f"{split}_{q}"] = h[q]
            counts[f"{split}_{q}_range"] = np.array(ext[q])
        counts[f"{split}_n_cells"] = np.array(x.shape[0] * N)
        print(f"{split}: {x.shape[0]} sightlines", flush=True)
    return counts


def main():
    cfg = load_config("configs/bfield/bbase.py")
    os.makedirs(OUT, exist_ok=True)
    cache = os.path.join(OUT, "counts.npz")
    counts = dict(np.load(cache)) if os.path.exists(cache) else compute(cfg)
    np.savez(cache, **counts)
    for kind in ("counts", "density"):
        plot(counts, kind)
    for split, _ in SPLITS:
        print(split, {q: np.round(counts[f'{split}_{q}_range'], 3).tolist() for q, _, _ in QTY})


def plot(counts, kind):
    """kind "counts": cells per bin; "density": each split normalised to unit integral."""
    fig, axes = plt.subplots(2, len(QTY), figsize=(4.2 * len(QTY), 7.5), constrained_layout=True)
    for j, (q, lab, b) in enumerate(QTY):
        for split, col in SPLITS:
            h = counts[f"{split}_{q}"]
            nz = np.nonzero(h)[0]
            if kind == "density":
                h = h / (h.sum() * np.diff(b))
            for r in range(2):
                axes[r, j].step(b[:-1], h, where="post", color=col, lw=1.2,
                                label=f"{split} ({int(counts[f'{split}_n_cells']):.2e} cells)")
            if q == "logB" and len(nz):
                lo, hi = b[max(nz[0] - 5, 0)], b[min(nz[-1] + 6, len(b) - 1)]
                for r in range(2):
                    axes[r, j].set_xlim(lo, hi)
        if q == "logB":
            t = counts["train_logB"]; c = np.cumsum(t) / t.sum()
            p = [b[np.searchsorted(c, v)] for v in (0.01, 0.5, 0.99)]
            axes[0, j].set_title(f"train 1/50/99%: {p[0]:.2f} / {p[1]:.2f} / {p[2]:.2f}", fontsize=9)
        axes[1, j].set_yscale("log")
        axes[1, j].set_xlabel(lab)
        ylab = "cells per bin" if kind == "counts" else "probability density"
        axes[0, j].set_ylabel(ylab); axes[1, j].set_ylabel(ylab + " (log)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("B-field prior: per-cell target distributions of the STARFORGE + POLARIS dataset v1 "
                 "(all 64 cells of every sightline), "
                 + ("number of cells per bin" if kind == "counts" else "normalised per split (unit integral)"))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"bfield_priors_{kind}.{ext}"), dpi=110)
    plt.close(fig)
    print(os.path.join(OUT, f"bfield_priors_{kind}.png"))


if __name__ == "__main__":
    main()
