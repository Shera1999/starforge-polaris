"""Result figures for the thesis chapter (docs/thesis/training.tex). Architecture diagrams are TikZ in the .tex file.

Reads only saved outputs (no GPU, no training):
  output/stage*/losses.csv, output/train_stage4*.log          training curves
  output/*compare*/summary.txt                                 validation comparison (val16)
  output/stage4_fastema/eval_{val16,test16,test28}             final model, posterior samples and whole-map cubes
  Diffusion_3D/.../I_F_energy_score/eval_{val16,test16_fresh,test28_fresh}   baseline I on the same maps and pixels
  the STARFORGE + POLARIS test split (observed band maps for the data figure and the emission check)

Usage (from Diffusion_3D_new):  python docs/thesis/make_figures.py   -> docs/thesis/figures/*.pdf
"""
import glob
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
import recalibration_check as R                       # noqa: E402
from compare_val16 import radial_ps                   # noqa: E402
from physics_diagnostic import log10_thin_emission    # noqa: E402

OUT = os.path.join(ROOT, "output")
FIG = os.path.join(HERE, "figures")
I_DIR = "/home/ilion/0/sjafaritabar/STARFORGE/Diffusion_3D/output/spatial_allbands/I_F_energy_score"
NEW = os.path.join(OUT, "stage4_fastema")
N = 64
TEST_NEW = [os.path.join(NEW, "eval_test16"), os.path.join(NEW, "eval_test28")]
TEST_I = [os.path.join(I_DIR, "eval_test16_fresh"), os.path.join(I_DIR, "eval_test28_fresh")]
VAL_NEW, VAL_I = os.path.join(NEW, "eval_val16"), os.path.join(I_DIR, "eval_val16")

C_I, C_NEW, C_TRUE, C_MU = "#d95f02", "#1b5e9e", "black", "#7570b3"
# names used in legends: the final staged model and the baseline (both are our own models)
L_NEW, L_I = "residual diffusion", "direct diffusion (I)"
TW = 6.3                                                # text width [in]
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                     "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "figure.dpi": 150,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "axes.spines.top": False,
                     "axes.spines.right": False, "mathtext.fontset": "cm"})
QTY = [("density", slice(0, N), r"$\log_{10}\rho_\mathrm{d}$", "dex"), ("temperature", slice(N, 2 * N), r"$T_\mathrm{d}$", "K")]


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    if os.environ.get("FIG_PREVIEW"):                   # PNG copies for a quick look (no PDF viewer on the server)
        fig.savefig(os.path.join(os.environ["FIG_PREVIEW"], name.replace(".pdf", ".png")), dpi=110)
    plt.close(fig)
    print("  ", name, flush=True)


def load_summary(dirs):
    S, t, m, idx = [], [], [], []
    for k, d in enumerate(dirs):
        z = np.load(os.path.join(d, "spatial", "eval", "posterior_summary.npz"))
        S.append(z["samples"].astype(np.float64)); t.append(z["x_true"])
        m.append(k * 10000 + z["test_index"] // 4096); idx.append(z["test_index"])
    return np.concatenate(S), np.concatenate(t), np.concatenate(m), np.concatenate(idx)


def map_files(d):
    return sorted(glob.glob(os.path.join(d, "maps_*.npz")), key=lambda f: int(f.split("_")[-1][:-4]))


def totals(x):
    rho = 10.0 ** x[..., :N]
    return np.log10(rho.sum(-1)), (rho * x[..., N:]).sum(-1) / rho.sum(-1)


# ---------------------------------------------------------------------------------------------------------------------
def fig_training():
    s1 = np.genfromtxt(os.path.join(OUT, "stage1_slos/losses.csv"), delimiter=",", names=True)
    s2 = np.genfromtxt(os.path.join(OUT, "stage2_regression/losses.csv"), delimiter=",", names=True)
    s3 = np.genfromtxt(os.path.join(OUT, "stage3_residual/losses.csv"), delimiter=",", names=True)
    col, mt, seg = [], [], []
    for k, name in enumerate(["stage4_finetune", "stage4_long", "stage4_fastema"]):
        for line in open(os.path.join(OUT, f"train_{name}.log")):
            m = re.search(r"val totals \(median of samples\) column ([\d.]+) dex, mass-T ([\d.]+)", line)
            if m:
                col.append(float(m.group(1))); mt.append(float(m.group(2))); seg.append(k)
    seg = np.array(seg)
    fig, ax = plt.subplots(2, 2, figsize=(TW, 4.4))
    a = ax[0, 0]
    a.plot(s1["epoch"], s1["train_loss"], c="0.5", label="training batches")
    a.plot(s1["epoch"], s1["val_loss"], c=C_NEW, label="validation (EMA weights)")
    b = np.argmin(s1["val_loss"])
    a.plot(s1["epoch"][b], s1["val_loss"][b], "k*", ms=8, label=f"best, epoch {int(s1['epoch'][b])}")
    a.set_ylim(0.15, 0.45); a.set_xlabel("epoch (2048 steps)"); a.set_ylabel("EDM loss")
    a.set_title("(a) stage 1: per-sightline diffusion model"); a.legend(frameon=False)
    a = ax[0, 1]
    a.plot(s2["epoch"], s2["val_density_rmse"], c=C_NEW, label=r"density [dex]")
    a.plot(s2["epoch"], s2["val_T_rmse"], c=C_I, label=r"temperature [K]")
    a.set_xlabel("epoch (256 steps)"); a.set_ylabel("validation RMSE")
    a.set_title(r"(b) stage 2: regression mean $\mu(\mathbf{y})$"); a.legend(frameon=False)
    a = ax[1, 0]
    a.plot(s3["epoch"], s3["train_loss"], c="0.5", label="training patches")
    a.plot(s3["epoch"], s3["val_loss"], c=C_NEW, label="validation maps (EMA)")
    a.set_yscale("log"); a.set_ylim(0.2, 2.5)
    a.set_yticks([0.2, 0.3, 0.5, 1, 2]); a.set_yticklabels(["0.2", "0.3", "0.5", "1", "2"]); a.minorticks_off()
    a.set_xlabel("epoch (256 steps)"); a.set_ylabel("EDM loss on the residual")
    a.set_title("(c) stage 3: residual diffusion model"); a.legend(frameon=False)
    a = ax[1, 1]
    e = np.arange(len(col))
    a.plot(e, col, "o-", c=C_NEW, ms=2.5, label="column [dex]")
    a.plot(e, mt, "s-", c=C_I, ms=2.5, label="mass-weighted $T$ [K]")
    for k, lab in enumerate(["4a", "4b", "4c"]):
        s = e[seg == k]
        a.axvspan(s[0] - 0.5, s[-1] + 0.5, color="0.9" if k % 2 == 0 else "white", zorder=0)
        a.text(s.mean(), 0.125, lab, ha="center", fontsize=8)
    a.set_ylim(0, 0.135); a.set_xlabel("fine-tuning epoch (64 steps)"); a.set_ylabel("RMSE of sample-median totals")
    a.set_title("(d) stage 4: totals on a validation map"); a.legend(frameon=False, loc="upper right",
                                                                     bbox_to_anchor=(1.0, 0.9))
    fig.tight_layout()
    save(fig, "training_curves.pdf")


# ---------------------------------------------------------------------------------------------------------------------
def parse_compare(path):
    txt = open(path).read()
    res = {}
    for block in re.split(r"\n== ", "\n" + txt.split("\nRMSE change")[0])[1:]:
        name = block.split("\n")[0].strip()
        d = {}
        for q in ("density", "temperature"):
            m = re.search(q + r"\s+RMSE ([\d.]+).*?68% cov ([\d.]+) \| calib err ([\d.]+) \| 68% half-width ([\d.]+) \| "
                          r"s needed ([\d.]+) \| texture.*?one draw ([\d.]+)", block)
            d[q] = dict(rmse=float(m.group(1)), cov=float(m.group(2)), cal=float(m.group(3)), hw=float(m.group(4)),
                        s=float(m.group(5)), tex=float(m.group(6)))
        m = re.search(r"column RMSE ([\d.]+) dex \| mass-weighted T RMSE ([\d.]+)", block)
        d["col"], d["mt"] = float(m.group(1)), float(m.group(2))
        res[name] = d
    for m in re.finditer(r"\n\s+(\S+)\s+overall\s+([+-][\d.]+)% \[([+-][\d.]+), ([+-][\d.]+)\]", txt):
        res[m.group(1)]["gain"] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
    return res


def fig_val16():
    a = parse_compare(os.path.join(OUT, "compare_val16_all/summary.txt"))
    a.update(parse_compare(os.path.join(OUT, "compare_val16_fastema/summary.txt")))
    order = [("I", "direct diffusion (I)"), ("old_ResES3D_tot", "ResES3D_tot (development)"),
             ("new_stage3", "stage 3"), ("new_stage4", "stage 4a"), ("new_stage4_long", "stage 4b"),
             ("new_stage4_fastema", "stage 4c (final)")]
    y = np.arange(len(order))[::-1]
    fig, ax = plt.subplots(2, 2, figsize=(TW, 4.3), sharey=True)
    for i, (k, _) in enumerate(order):
        c = C_I if k == "I" else ("0.55" if k.startswith("old") else C_NEW)
        g = a[k].get("gain", (0, 0, 0))
        ax[0, 0].errorbar(g[0], y[i], xerr=[[g[0] - g[1]], [g[2] - g[0]]], fmt="o", c=c, ms=4, capsize=2)
        for j, (key, mk) in enumerate([("density", "o"), ("temperature", "s")]):
            kw = dict(c=c, ms=4.5, mfc=c if j == 0 else "white", ls="none", marker=mk)
            ax[1, 0].plot(a[k][key]["tex"], y[i], **kw)
            ax[1, 1].plot(a[k][key]["cov"], y[i], **kw)
        ax[0, 1].plot(a[k]["col"], y[i], c=c, ms=4.5, marker="o", ls="none")
        ax[0, 1].plot(a[k]["mt"], y[i], c=c, ms=4.5, marker="s", mfc="white", ls="none")
    ax[0, 0].set_yticks(y); ax[0, 0].set_yticklabels([l for _, l in order])
    ax[0, 0].axvline(0, c="0.7", lw=0.8)
    ax[0, 0].set_title("(a) RMSE change vs I [%]")
    ax[0, 1].set_title("(b) RMSE of the sightline totals")
    ax[1, 0].set_title("(c) texture error of one draw")
    ax[1, 1].set_title("(d) raw 68% coverage"); ax[1, 1].axvline(0.68, c="0.6", lw=0.8, ls="--")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], marker="o", c="0.3", ls="none"), Line2D([], [], marker="s", mfc="white", c="0.3", ls="none")],
               ["filled: density; in (b) column [dex]", "open: temperature; in (b) mass-weighted $T$ [K]"],
               frameon=False, loc="lower center", ncol=2)
    for x in ax.ravel():
        x.grid(axis="x", alpha=0.3)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "val16_progression.pdf")


# ---------------------------------------------------------------------------------------------------------------------
def fig_posterior_hist(SI, SN, t):
    fig, ax = plt.subplots(2, 2, figsize=(TW, 5.0))
    for j, (q, sl, lab, unit) in enumerate(QTY):
        tt = np.repeat(t[:, None, sl], SI.shape[1], 1).ravel()
        lo, hi = np.percentile(t[:, sl], [0.2, 99.8])
        bins = np.linspace(lo, hi, 90)
        for i, (nm, S, c) in enumerate([(L_I, SI, C_I), (L_NEW, SN, C_NEW)]):
            a = ax[i, j]
            h, _, _ = np.histogram2d(tt, S[:, :, sl].ravel(), bins=[bins, bins])
            a.pcolormesh(bins, bins, h.T, norm=LogNorm(vmin=1), cmap="viridis", rasterized=True)
            ctr = 0.5 * (bins[1:] + bins[:-1])
            which = np.digitize(t[:, sl].ravel(), bins) - 1
            ss = S[:, :, sl].transpose(0, 2, 1).reshape(-1, S.shape[1])
            q50 = [np.median(ss[which == b]) if (which == b).sum() > 50 else np.nan for b in range(len(ctr))]
            q16 = [np.percentile(ss[which == b], 16) if (which == b).sum() > 50 else np.nan for b in range(len(ctr))]
            q84 = [np.percentile(ss[which == b], 84) if (which == b).sum() > 50 else np.nan for b in range(len(ctr))]
            a.plot(ctr, q50, c="w", lw=1.2); a.plot(ctr, q16, c="w", lw=0.8, ls=":"); a.plot(ctr, q84, c="w", lw=0.8, ls=":")
            a.plot([lo, hi], [lo, hi], c="r", lw=0.8, ls="--")
            a.set_xlim(lo, hi); a.set_ylim(lo, hi); a.set_aspect("equal")
            a.set_xlabel(f"true {lab} [{unit}]"); a.set_ylabel(f"posterior samples {lab}")
            r = np.sqrt(((S[:, :, sl].mean(1) - t[:, sl]) ** 2).mean())
            a.set_title(f"{nm}: RMSE of the mean {r:.3f} {unit}", color=c)
    fig.tight_layout()
    save(fig, "posterior_vs_truth_test.pdf")


def fig_calibration(SI, SN, t, SIv, SNv, tv):
    fig, ax = plt.subplots(1, 2, figsize=(TW, 2.8))
    for j, (q, sl, lab, unit) in enumerate(QTY):
        a = ax[j]
        for nm, S, Sv, c in [(L_I, SI, SIv, C_I), (L_NEW, SN, SNv, C_NEW)]:
            s = R.fit_s(R.prep(Sv[:, :, sl], tv[:, sl]), slice(None))
            p = R.prep(S[:, :, sl], t[:, sl])
            a.plot(R.LEVELS, R.coverage(p, 1.0), "--", c=c, lw=1, label=f"{nm}, raw")
            a.plot(R.LEVELS, R.coverage(p, s), "-", c=c, lw=1.5, label=f"{nm}, widened by $s$ = {s:.2f}")
        a.plot([0, 1], [0, 1], c="0.6", lw=0.8)
        a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_aspect("equal")
        a.set_xlabel("nominal credibility of the central interval"); a.set_ylabel("empirical coverage on test maps")
        a.set_title(q)
        a.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    save(fig, "calibration_test.pdf")


def fig_depth(SI, SN, t, SIv, SNv, tv):
    fig, ax = plt.subplots(2, 2, figsize=(TW, 4.0), sharex=True)
    k = np.arange(N)
    for j, (q, sl, lab, unit) in enumerate(QTY):
        for nm, S, Sv, c in [(L_I, SI, SIv, C_I), (L_NEW, SN, SNv, C_NEW)]:
            m = S[:, :, sl].mean(1)
            ax[0, j].plot(k, np.sqrt(((m - t[:, sl]) ** 2).mean(0)), c=c, label=nm)
            s = R.fit_s(R.prep(Sv[:, :, sl], tv[:, sl]), slice(None))
            lo = np.quantile(S[:, :, sl], 0.16, axis=1); hi = np.quantile(S[:, :, sl], 0.84, axis=1)
            r = (t[:, sl] - m) / s
            cov = ((r >= lo - m) & (r <= hi - m)).mean(0)
            ax[1, j].plot(k, cov, c=c, label=nm)
        ax[0, j].set_ylabel(f"RMSE of the mean [{unit}]"); ax[0, j].set_title(q)
        ax[1, j].axhline(0.68, c="0.6", ls="--", lw=0.8)
        ax[1, j].set_ylim(0.4, 0.9); ax[1, j].set_ylabel("68% coverage (widened)")
        ax[0, j].legend(frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.text(0.5, 0.005, "cell along the sightline (0 = nearest the observer)", ha="center", fontsize=9)
    save(fig, "depth_dependence_test.pdf")


def fig_totals(SI, SN, t):
    ct, tt = totals(t)
    fig, ax = plt.subplots(1, 2, figsize=(TW, 2.9))
    for j, (true, lab, unit) in enumerate([(ct, r"column $\log_{10}\sum_k\rho_k$", "dex"),
                                           (tt, r"mass-weighted $T$", "K")]):
        a = ax[j]
        lo, hi = np.percentile(true, [0.5, 99.5])
        for nm, S, c, mk in [(L_NEW, SN, C_NEW, "s"), (L_I, SI, C_I, "o")]:
            cs, ts = totals(S)
            p = np.median(cs if j == 0 else ts, 1)
            r = np.sqrt(((p - true) ** 2).mean())
            a.scatter(true, p - true, s=1.5, c=c, alpha=0.25, marker=mk, rasterized=True, lw=0)
            a.plot([], [], mk, c=c, label=f"{nm}: RMSE {r:.4f} {unit}")
        a.axhline(0, c="0.4", lw=0.8)
        a.set_xlim(lo, hi); a.set_xlabel(f"true {lab} [{unit}]"); a.set_ylabel(f"median of samples $-$ truth [{unit}]")
        a.legend(frameon=False, markerscale=1.5)
    fig.tight_layout()
    save(fig, "totals_test.pdf")


# ---------------------------------------------------------------------------------------------------------------------
def pick_map():
    """test16 map with the median improvement of the final model over I (whole-map RMSE of the mean)."""
    g = []
    for fi, fn in zip(map_files(TEST_I[0]), map_files(TEST_NEW[0])):
        zi, zn = np.load(fi), np.load(fn)
        g.append(np.sqrt(((zn["spatial_mean"] - zn["truth"]) ** 2).mean() / ((zi["spatial_mean"] - zi["truth"]) ** 2).mean()))
    g = np.array(g)
    return int(np.argsort(g)[len(g) // 2]), g


def fig_cube_slices(mi):
    zi = np.load(map_files(TEST_I[0])[mi]); zn = np.load(map_files(TEST_NEW[0])[mi])
    layers = [6, 22, 38, 54]
    cols = [("truth", zn["truth"]), ("stage-2\nmean $\\mu$", zn["mu"]), ("residual diff.\nposterior mean", zn["spatial_mean"]),
            ("residual diff.\none draw", zn["spatial_draw"]), ("direct diff. (I)\nposterior mean", zi["spatial_mean"]),
            ("direct diff. (I)\none draw", zi["spatial_draw"])]
    for q, sl, lab, unit in QTY:
        fig, ax = plt.subplots(len(layers), len(cols), figsize=(TW, TW * len(layers) / len(cols) + 0.5))
        tr = zn["truth"][:, :, sl]
        vmin, vmax = np.percentile(tr, [1, 99.5])
        cmap = "viridis" if q == "density" else "inferno"
        for r, k in enumerate(layers):
            for c, (nm, cube) in enumerate(cols):
                a = ax[r, c]
                im = a.imshow(cube[:, :, sl][:, :, k], origin="lower", vmin=vmin, vmax=vmax, cmap=cmap)
                a.set_xticks([]); a.set_yticks([])
                if r == 0:
                    a.set_title(nm, fontsize=8)
                if c == 0:
                    a.set_ylabel(f"cell {k}", fontsize=8)
        fig.subplots_adjust(wspace=0.03, hspace=0.03, right=0.9)
        cax = fig.add_axes([0.915, 0.15, 0.015, 0.7])
        fig.colorbar(im, cax=cax, label=f"{lab} [{unit}]" if q == "temperature" else
                     r"$\log_{10}\rho_\mathrm{d}$ [g cm$^{-3}$]")
        save(fig, f"cube_slices_{q}.pdf")


def fig_power(mi_list=None):
    fig, ax = plt.subplots(1, 2, figsize=(TW, 2.7), sharey=True)
    k = np.arange(1, N // 2)
    for j, (q, sl, lab, unit) in enumerate(QTY):
        acc = {}
        for name, dirs in [("I", TEST_I), ("new", TEST_NEW)]:
            for key in ("spatial_mean", "spatial_draw"):
                rs = []
                for d in dirs:
                    for f in map_files(d):
                        z = np.load(f)
                        tr = np.transpose(z["truth"][:, :, sl], (2, 0, 1)); m = np.transpose(z[key][:, :, sl], (2, 0, 1))
                        rs.append(np.log10(radial_ps(m) / radial_ps(tr)).mean(0))
                acc[(name, key)] = np.array(rs)
        for (name, key), v in acc.items():
            c = C_I if name == "I" else C_NEW
            lab_ = (L_I if name == "I" else L_NEW) + (": one draw" if key == "spatial_draw" else ": posterior mean")
            ax[j].plot(k, 10 ** v.mean(0), c=c, ls="-" if key == "spatial_draw" else "--", label=lab_)
        ax[j].axhline(1, c="0.5", lw=0.8)
        ax[j].set_xscale("log"); ax[j].set_yscale("log")
        ax[j].set_xlabel("wavenumber [cycles per map]"); ax[j].set_title(q)
    ax[0].set_ylabel(r"$P_\mathrm{model}(k)/P_\mathrm{true}(k)$")
    ax[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "power_spectra_test.pdf")


def fig_profiles(SI, SN, t, idx):
    rng = np.random.default_rng(3)
    ct, _ = totals(t)
    picks = [int(np.argsort(ct)[int(f * len(ct))]) for f in (0.15, 0.6, 0.97)]
    fig, ax = plt.subplots(2, 3, figsize=(TW, 3.9), sharex=True)
    k = np.arange(N)
    for c, p in enumerate(picks):
        for r, (q, sl, lab, unit) in enumerate(QTY):
            a = ax[r, c]
            for nm, S, col in [(L_I, SI, C_I), (L_NEW, SN, C_NEW)]:
                lo, med, hi = np.percentile(S[p, :, sl], [16, 50, 84], axis=0)
                a.fill_between(k, lo, hi, color=col, alpha=0.25, lw=0)
                a.plot(k, med, c=col, lw=1, label=f"{nm}: median, 68%")
            a.plot(k, t[p, sl], c=C_TRUE, lw=1.2, label="truth")
            if c == 0:
                a.set_ylabel(f"{lab} [{unit}]" if q == "temperature" else r"$\log_{10}\rho_\mathrm{d}$ [g cm$^{-3}$]")
            if r == 0:
                a.set_title(f"column {ct[p]:.2f} (percentile {[15, 60, 97][c]})", fontsize=8)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.text(0.5, 0.005, "cell along the sightline (0 = nearest the observer)", ha="center", fontsize=9)
    save(fig, "example_profiles_test.pdf")


def fig_data_example(mi):
    from common import load_config
    from spatial_data import load_starforge_maps
    import pandas as pd
    cfg = load_config(os.path.join(ROOT, "configs", "base.py"))
    zsel = np.load(os.path.join(TEST_NEW[0], "spatial", "eval", "posterior_summary.npz"))
    m = int(zsel["maps"][mi])
    xm, ym, meta = load_starforge_maps(cfg.starforge_root, "test", cfg.x_col_names, cfg.y_col_names, cfg.data_temp_dir)
    bands = pd.read_csv(cfg.band_table)
    lam = bands.wavelength_um.values
    y = np.asarray(ym[m], dtype=np.float64); x = np.asarray(xm[m], dtype=np.float64)
    show = [12.0, 70.0, 250.0, 849.0]
    ct, tt = totals(x)
    fig, ax = plt.subplots(2, 4, figsize=(TW, 3.5))
    for i, l in enumerate(show):
        b = int(np.argmin(np.abs(lam - l)))
        a = ax[0, i]
        im = a.imshow(y[:, :, b], origin="lower", cmap="magma")
        a.set_title(f"{lam[b]:g} $\\mu$m", fontsize=8); a.set_xticks([]); a.set_yticks([])
        fig.colorbar(im, ax=a, fraction=0.046, pad=0.02).ax.tick_params(labelsize=6)
    ax[0, 0].set_ylabel(r"$\log_{10} I_\nu$ [MJy sr$^{-1}$]", fontsize=8)
    panels = [(ct, r"column $\log_{10}\sum_k\rho_k$", "viridis"), (tt, r"mass-weighted $T$ [K]", "inferno"),
              (x[:, :, 32], r"$\log_{10}\rho_\mathrm{d}$, cell 32", "viridis"), (x[:, :, N + 32], r"$T_\mathrm{d}$, cell 32 [K]", "inferno")]
    for i, (img, t_, cm) in enumerate(panels):
        a = ax[1, i]
        im = a.imshow(img, origin="lower", cmap=cm)
        a.set_title(t_, fontsize=8); a.set_xticks([]); a.set_yticks([])
        fig.colorbar(im, ax=a, fraction=0.046, pad=0.02).ax.tick_params(labelsize=6)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    save(fig, "data_example.pdf")
    print(f"     data example: test map {m}, box {meta['box_id'][m]}, view {meta['view'][m]}")

    # SED of three sightlines (data figure, right part)
    fig, a = plt.subplots(figsize=(TW * 0.55, 2.4))
    yy = y.reshape(-1, y.shape[-1]); c2 = ct.ravel()
    for f, c in zip((0.1, 0.5, 0.95), ("#a6cee3", "#1f78b4", "#08306b")):
        p = int(np.argsort(c2)[int(f * len(c2))])
        a.plot(lam, yy[p], "o-", ms=2.5, c=c, label=f"column percentile {int(100 * f)}")
    a.axvspan(3, 30, color="0.92", zorder=0)
    a.text(9, np.percentile(yy[:, lam < 30], 50), "mid-IR:\nunrealistically\nfaint", fontsize=7, ha="center")
    a.set_xscale("log"); a.set_xlabel(r"wavelength [$\mu$m]"); a.set_ylabel(r"$\log_{10} I_\nu$ [MJy sr$^{-1}$]")
    a.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "sed_examples.pdf")
    return ym, cfg, lam


def fig_emission(ym_test, lam):
    """per-band rms of log10 I_thin(cube) + log C_b - log10 I_obs on the 44 test maps (C_b fitted on the true cubes)."""
    res = {}
    for name, dirs in [("I", TEST_I), ("new", TEST_NEW)]:
        e = {"truth": [], "draw": [], "mean": []}
        obs = []
        for d in dirs:
            maps = np.load(os.path.join(d, "spatial", "eval", "posterior_summary.npz"))["maps"]
            for f, m in zip(map_files(d), maps):
                z = np.load(f)
                obs.append(np.asarray(ym_test[m], dtype=np.float64))
                e["truth"].append(log10_thin_emission(z["truth"], lam))
                e["draw"].append(log10_thin_emission(z["spatial_draw"], lam))
                e["mean"].append(log10_thin_emission(z["spatial_mean"], lam))
        obs = np.stack(obs)
        e = {k: np.stack(v) for k, v in e.items()}
        logC = np.median((obs - e["truth"]).reshape(-1, len(lam)), 0)
        res[name] = {k: np.sqrt(((v + logC - obs) ** 2).reshape(-1, len(lam)).mean(0)) for k, v in e.items()}
    fig, a = plt.subplots(figsize=(TW, 2.6))
    a.plot(lam, res["new"]["truth"], "k-", lw=1.2, label="true cubes (accuracy of the thin model)")
    a.plot(lam, res["I"]["draw"], "o-", c=C_I, ms=2.5, lw=1, label=f"{L_I}: one draw")
    a.plot(lam, res["new"]["draw"], "s-", c=C_NEW, ms=2.5, lw=1, label=f"{L_NEW}: one draw")
    a.plot(lam, res["new"]["mean"], "--", c=C_NEW, lw=1, label=f"{L_NEW}: posterior mean")
    a.axvspan(3, 30, color="0.92", zorder=0)
    a.text(8, 0.9 * a.get_ylim()[1], "mid-IR: scattering not modelled", fontsize=7, ha="center", va="top")
    a.set_xscale("log"); a.set_xlabel(r"wavelength [$\mu$m]"); a.set_ylabel("rms of $\\Delta\\log_{10} I_\\nu$ [dex]")
    a.legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    save(fig, "emission_consistency_test.pdf")


def main():
    os.makedirs(FIG, exist_ok=True)
    fig_training()
    fig_val16()
    SI, t, maps, idx = load_summary(TEST_I)
    SN, t2, _, _ = load_summary(TEST_NEW)
    assert np.array_equal(t, t2)
    SIv, tv, _, _ = load_summary([VAL_I])
    SNv, tv2, _, _ = load_summary([VAL_NEW])
    assert np.array_equal(tv, tv2)
    fig_posterior_hist(SI, SN, t)
    fig_calibration(SI, SN, t, SIv, SNv, tv)
    fig_depth(SI, SN, t, SIv, SNv, tv)
    fig_totals(SI, SN, t)
    fig_profiles(SI, SN, t, idx)
    mi, g = pick_map()
    print(f"     cube figure: test16 map {mi}, final / I RMSE ratio {g[mi]:.3f}")
    fig_cube_slices(mi)
    fig_power()
    ym, cfg, lam = fig_data_example(mi)
    fig_emission(ym, lam)


if __name__ == "__main__":
    main()
