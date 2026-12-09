"""Result figures for the free-form-flow thesis chapter (docs/thesis/fff.tex). Architecture diagram is TikZ in fff.tex.

Reads only saved outputs (no GPU, no training):
  fff3d/output/*/losses.csv, fff3d/output/bfield/*/losses.csv          training curves
  fff3d/output/compare_val16_round2/summary.txt                         sampling-temperature sweep
  fff3d/output/*/eval_val16, Diffusion_3D_new/output/stage4_fastema/eval_val16      density / temperature (val16)
  fff3d/output/bfield/*/eval_val16, Diffusion_3D_new/output/bfield/stage4_fastema/eval_val16   B field (val16)

Usage (from fff3d):  python docs/thesis/make_figures.py   -> docs/thesis/figures/*.pdf
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: E402
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FFF = os.path.dirname(os.path.dirname(HERE))
D3 = "/home/ilion/0/sjafaritabar/STARFORGE/Diffusion_3D_new"
sys.path.insert(0, D3)
import bfield_plots as BP                              # noqa: E402  (Diffusion_3D_new)

OUT = os.path.join(FFF, "output")
FIG = os.path.join(HERE, "figures")
N = 64
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 7.5})

# model names used in all legends
DIFF = ("residual diffusion (4c)", "#1b5e9e")
MODELS = {   # name: (eval dir, colour)
    "residual diffusion (4c)": (os.path.join(D3, "output/stage4_fastema/eval_val16"), "#1b5e9e"),
    "direct FFF (F2)": (os.path.join(OUT, "F2_full/eval_val16"), "#999999"),
    "residual FFF (F3)": (os.path.join(OUT, "F3_residual/eval_val16"), "#d95f02"),
    "residual FFF + ES (F4)": (os.path.join(OUT, "F4_finetune/eval_val16"), "#1b9e77"),
    "F4 + 3D decoder block": (os.path.join(OUT, "X_dec3d/eval_val16"), "#7570b3"),
}
B_MODELS = {
    "residual diffusion (4c)": (os.path.join(D3, "output/bfield/stage4_fastema/eval_val16"), "#1b5e9e"),
    "residual FFF (F3)": (os.path.join(OUT, "bfield/F3_residual/eval_val16"), "#d95f02"),
    "residual FFF + ES (F4)": (os.path.join(OUT, "bfield/F4_finetune/eval_val16"), "#1b9e77"),
    "F4 + 3D decoder block": (os.path.join(OUT, "bfield/X_dec3d/eval_val16"), "#7570b3"),
}


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight")
    plt.close(fig)
    print(os.path.join(FIG, name), flush=True)


def csv(path):
    return np.genfromtxt(path, delimiter=",", names=True)


# ---------------------------------------------------------------------------------------------------------------------
def training_curves():
    """Validation energy score and RMSE of the 8-draw mean per epoch, chained over consecutive runs."""
    groups = [
        ("density / temperature: direct FFF", [("F1 (per sightline)", "F1_full"), ("F2 from F1", "F2_full")]),
        ("density / temperature: residual FFF", [("F3", "F3_residual"), ("F4", "F4_finetune"),
                                                 ("F4 + 3D decoder", "X_dec3d")]),
        ("magnetic field: residual FFF", [("F3", "bfield/F3_residual"), ("F4", "bfield/F4_finetune"),
                                          ("F4 + 3D decoder", "bfield/X_dec3d")]),
    ]
    cols = ["#1b5e9e", "#d95f02", "#7570b3"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.4), constrained_layout=True)
    for j, (title, runs) in enumerate(groups):
        off = 0
        for (lab, run), c in zip(runs, cols):
            d = csv(os.path.join(OUT, run, "losses.csv"))
            ep = d["epoch"] + 1 + off
            axes[0, j].plot(ep, d["val_es"], color=c, label=lab)
            axes[1, j].plot(ep, d["val_rmse"], color=c, label=lab)
            if off:
                for r in range(2):
                    axes[r, j].axvline(off + 0.5, color="0.8", lw=0.8)
            off = ep[-1]
        axes[0, j].set_title(title)
        axes[0, j].set_ylabel("val energy score")
        axes[1, j].set_ylabel("val RMSE of 8-draw mean")
        axes[1, j].set_xlabel("epoch (consecutive runs)")
        axes[0, j].legend()
    save(fig, "training_curves.pdf")


# ---------------------------------------------------------------------------------------------------------------------
def calibration_dens_T():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), constrained_layout=True)
    for name, (d, c) in MODELS.items():
        z = np.load(os.path.join(d, "spatial", "eval", "posterior_summary.npz"))
        conf, cov = z["confidences"], z["coverage"]
        for j, sl in enumerate((slice(0, N), slice(N, 2 * N))):
            axes[j].plot(conf, cov[:, sl].mean(1), color=c, label=name,
                         ls="--" if "diffusion" in name else "-")
    for j, q in enumerate(("density", "temperature")):
        axes[j].plot([0, 1], [0, 1], color="0.6", lw=0.8)
        axes[j].set_title(q)
        axes[j].set_xlabel("nominal credibility")
        axes[j].set_ylabel("empirical coverage")
        axes[j].set_aspect("equal")
    axes[0].legend(loc="upper left")
    save(fig, "calibration_dens_T.pdf")


# ---------------------------------------------------------------------------------------------------------------------
def parse_summary(path):
    """compare_val16 summary.txt -> {model: {"density": {...}, "temperature": {...}, "col": x, "tmw": x}}"""
    out, cur = {}, None
    for line in open(path):
        m = re.match(r"== (\S+)", line)
        if m:
            cur = out.setdefault(m.group(1), {})
            continue
        if cur is None:
            continue
        m = re.match(r"\s+(density|temperature)\s+RMSE ([\d.]+).*68% cov ([\d.]+).*calib err ([\d.]+).*"
                     r"half-width ([\d.]+).*one draw ([\d.]+).*mean ([\d.]+)", line)
        if m:
            cur[m.group(1)] = dict(zip(["rmse", "cov", "calib", "hw", "tex_draw", "tex_mean"],
                                       map(float, m.groups()[1:])))
        m = re.match(r"\s+from samples: column RMSE ([\d.]+) dex \| mass-weighted T RMSE ([\d.]+)", line)
        if m:
            cur["col"], cur["tmw"] = map(float, m.groups())
        if line.startswith("RMSE change"):
            cur = None
    return out


def temperature_sweep():
    s = parse_summary(os.path.join(OUT, "compare_val16_round2", "summary.txt"))
    T = [0.5, 0.7, 0.85, 1.0]
    keys = ["F4_T0.5", "F4_T0.7", "F4_T0.85", "F4"]
    d4 = s["diff_4c"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), constrained_layout=True)
    for q, c in (("density", "#1b5e9e"), ("temperature", "#d95f02")):
        axes[0].plot(T, [s[k][q]["cov"] for k in keys], "o-", color=c, label=f"FFF F4, {q}")
        axes[0].axhline(d4[q]["cov"], color=c, ls=":", lw=1, label=f"diffusion 4c, {q}")
        axes[1].plot(T, [s[k][q]["tex_draw"] for k in keys], "o-", color=c, label=f"FFF F4, {q}")
        axes[1].axhline(d4[q]["tex_draw"], color=c, ls=":", lw=1, label=f"diffusion 4c, {q}")
        axes[2].plot(T, [s[k][q]["rmse"] / s["F4"][q]["rmse"] - 1 for k in keys], "o-", color=c, label=q)
    axes[0].axhline(0.68, color="0.5", lw=0.8)
    axes[0].set_ylabel("68% coverage")
    axes[1].set_ylabel(r"texture error of one draw $\langle|\Delta\log_{10}P|\rangle$")
    axes[2].set_ylabel("RMSE of posterior mean vs $T=1$")
    axes[2].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=1))
    for ax in axes:
        ax.set_xlabel("sampling temperature $T$")
    axes[0].legend(fontsize=6.5)
    axes[2].legend()
    save(fig, "temperature_sweep.pdf")


# ---------------------------------------------------------------------------------------------------------------------
def slices(map_k=14, cell=32):
    """One depth layer of one val16 map: truth, stage-2 mean, a single draw of each model and a posterior mean."""
    panels = [("truth", os.path.join(D3, "output/stage4_fastema/eval_val16"), "truth"),
              (r"stage-2 mean $\mu$", os.path.join(D3, "output/stage4_fastema/eval_val16"), "mu"),
              ("residual diffusion (4c)\none draw", os.path.join(D3, "output/stage4_fastema/eval_val16"),
               "spatial_draw"),
              ("residual FFF + ES (F4)\none draw", os.path.join(OUT, "F4_finetune/eval_val16"), "spatial_draw"),
              ("F4 + 3D decoder block\none draw", os.path.join(OUT, "X_dec3d/eval_val16"), "spatial_draw"),
              ("direct FFF (F2)\none draw", os.path.join(OUT, "F2_full/eval_val16"), "spatial_draw"),
              ("residual FFF + ES (F4)\nposterior mean", os.path.join(OUT, "F4_finetune/eval_val16"),
               "spatial_mean")]
    fig, axes = plt.subplots(2, len(panels), figsize=(1.75 * len(panels) + 0.8, 4.4), constrained_layout=True)
    for r, (q, off, lab, cmap) in enumerate((("density", 0, r"log$_{10}\,n$", "viridis"),
                                              ("temperature", N, r"$T$ [K]", "inferno"))):
        imgs = [np.load(os.path.join(d, f"maps_{map_k}.npz"))[key][..., off + cell] for _, d, key in panels]
        lo, hi = np.percentile(imgs[0], [1, 99])
        for j, ((title, _, _), im) in enumerate(zip(panels, imgs)):
            h = axes[r, j].imshow(im, origin="lower", cmap=cmap, vmin=lo, vmax=hi)
            axes[r, j].set_xticks([]); axes[r, j].set_yticks([])
            if r == 0:
                axes[r, j].set_title(title, fontsize=7.5)
        axes[r, 0].set_ylabel(q)
        fig.colorbar(h, ax=axes[r, :], shrink=0.9, label=lab)
    save(fig, "slices.pdf")


# ---------------------------------------------------------------------------------------------------------------------
def calibration_bfield():
    levels = np.linspace(0.05, 0.95, 19)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), constrained_layout=True)
    for name, (d, c) in B_MODELS.items():
        r = BP.load(d)
        ls = "--" if "diffusion" in name else "-"
        axes[0].plot(levels, BP.psi_coverage_curve(r, levels), color=c, ls=ls, label=name)
        axes[1].plot(levels, BP.coverage_curve(r["samples"][..., BP.G], r["truth"][:, BP.G],
                                               levels), color=c, ls=ls)
        axes[2].plot(levels, BP.coverage_curve(r["samples"][..., BP.B], r["truth"][:, BP.B], levels), color=c, ls=ls)
        del r
    for ax, t in zip(axes, (r"orientation $\psi_B$", r"$\sin^2\gamma_B$", r"$\log_{10}|B|$")):
        ax.plot([0, 1], [0, 1], color="0.6", lw=0.8)
        ax.set_title(t); ax.set_xlabel("nominal credibility"); ax.set_ylabel("empirical coverage")
        ax.set_aspect("equal")
    axes[0].legend(loc="upper left")
    save(fig, "calibration_bfield.pdf")


if __name__ == "__main__":
    which = sys.argv[1:] or ["training_curves", "calibration_dens_T", "temperature_sweep", "slices",
                             "calibration_bfield"]
    for w in which:
        globals()[w]()
