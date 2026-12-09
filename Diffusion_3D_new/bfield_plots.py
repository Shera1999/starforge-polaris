"""Comparison table and figures for magnetic-field models evaluated on the 16 comparison val maps (evaluate.py with
--config configs/bfield/bbase.py). Targets per cell: cos2psi, sin2psi (plane-of-sky orientation), sin2gamma
(= B_pos^2/B^2), log10|B| [uG].

Point estimate of the orientation: psi = 0.5 atan2(<sin2psi>, <cos2psi>) of the posterior mean (circular mean of the
draws' 2psi); orientation error = smallest angle between estimated and true psi (0-90 deg). Coverage uses the draws
directly for sin2gamma and log|B|, and for psi the fraction of cells whose true psi lies within the central 68% of the
draws' angular deviations from the circular mean.

Writes <out>/summary.txt and figures:
  posterior_vs_truth.png   2D histograms of all draws vs truth (sin2gamma, log|B|) + orientation-error histograms
  depth.png                errors vs cell along the sightline
  calibration.png          coverage vs nominal level (sin2gamma, log|B|, psi)
  profiles.png             three sightlines: psi, sin2gamma, log|B| draws vs truth
  maps_<quantity>.png      four depth layers of one map: truth, stage-2 mean, posterior mean, one draw
  los_mean.png             line-of-sight mean of every quantity: median of the draws vs truth

Usage: python bfield_plots.py NAME=output/bfield/stage4_fastema/eval_val16 [NAME=DIR ...] -o output/bfield/plots
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

N = 64
C, S, G, B = (slice(i * N, (i + 1) * N) for i in range(4))
COLORS = ["#1b5e9e", "#d95f02", "#1b9e77", "#7570b3", "#e7298a", "#666666"]


def psi_deg(c, s):
    return 0.5 * np.degrees(np.arctan2(s, c))


def ang_err(a, b):
    """smallest difference of two orientations (deg, headless): 0..90"""
    d = np.abs((a - b + 90.0) % 180.0 - 90.0)
    return d


def load(d):
    z = np.load(os.path.join(d, "spatial", "eval", "posterior_summary.npz"))
    maps = sorted(glob.glob(os.path.join(d, "maps_*.npz")), key=lambda p: int(p.split("_")[-1][:-4]))
    return {"samples": z["samples"].astype(np.float64), "truth": z["x_true"].astype(np.float64),
            "mean": z["x_mean"].astype(np.float64), "maps": maps}


def metrics(r):
    s, t, m = r["samples"], r["truth"], r["mean"]            # (P, S, 256), (P, 256), (P, 256)
    out = {}
    pm, pt = psi_deg(m[:, C], m[:, S]), psi_deg(t[:, C], t[:, S])
    e = ang_err(pm, pt)
    out["psi median err [deg]"] = np.median(e)
    out["psi mean err [deg]"] = e.mean()
    # angular coverage: |true - circular mean| within the 68% quantile of the draws' |draw - circular mean|
    ps = psi_deg(s[..., C], s[..., S])
    dev = ang_err(ps, pm[:, None])
    out["psi 68% coverage"] = (e <= np.quantile(dev, 0.68, axis=1)).mean()
    out["psi 68% half-width [deg]"] = np.median(np.quantile(dev, 0.68, axis=1))
    for name, sl in (("sin2gamma", G), ("log|B|", B)):
        out[f"{name} RMSE"] = np.sqrt(((m[:, sl] - t[:, sl]) ** 2).mean())
        lo, hi = np.quantile(s[..., sl], [0.16, 0.84], axis=1)
        out[f"{name} 68% coverage"] = ((t[:, sl] >= lo) & (t[:, sl] <= hi)).mean()
        out[f"{name} 68% half-width"] = np.median((hi - lo) / 2)
    for name, sl in (("cos2psi", C), ("sin2psi", S)):
        out[f"{name} RMSE"] = np.sqrt(((m[:, sl] - t[:, sl]) ** 2).mean())
    # line-of-sight means
    lm_s = np.stack([s[..., q].mean(-1) for q in (C, S, G, B)], -1)          # (P, S, 4)
    lm_t = np.stack([t[:, q].mean(-1) for q in (C, S, G, B)], -1)
    med = np.median(lm_s, 1)
    out["LOS-mean psi err [deg]"] = np.median(ang_err(psi_deg(med[:, 0], med[:, 1]), psi_deg(lm_t[:, 0], lm_t[:, 1])))
    out["LOS-mean sin2gamma RMSE"] = np.sqrt(((med[:, 2] - lm_t[:, 2]) ** 2).mean())
    out["LOS-mean log|B| RMSE"] = np.sqrt(((med[:, 3] - lm_t[:, 3]) ** 2).mean())
    r["_lm"] = (med, lm_t)
    return out


def coverage_curve(samples, truth, levels):
    cov = []
    for p in levels:
        lo, hi = np.quantile(samples, [(1 - p) / 2, (1 + p) / 2], axis=1)
        cov.append(((truth >= lo) & (truth <= hi)).mean())
    return np.array(cov)


def psi_coverage_curve(r, levels):
    s, t, m = r["samples"], r["truth"], r["mean"]
    pm, pt = psi_deg(m[:, C], m[:, S]), psi_deg(t[:, C], t[:, S])
    e = ang_err(pm, pt)
    dev = ang_err(psi_deg(s[..., C], s[..., S]), pm[:, None])
    return np.array([(e <= np.quantile(dev, p, axis=1)).mean() for p in levels])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="NAME=EVAL_DIR")
    ap.add_argument("-o", "--out", default="output/bfield/plots")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    names = [r.split("=")[0] for r in a.runs]
    runs = {n: load(r.split("=", 1)[1]) for n, r in zip(names, a.runs)}
    res = {n: metrics(r) for n, r in runs.items()}

    keys = list(res[names[0]].keys())
    w = max(len(k) for k in keys) + 2
    lines = ["Magnetic-field models on the 16 comparison val maps (160 px per map; posterior mean over all draws)",
             " " * w + "".join(f"{n:>16s}" for n in names)]
    lines += [f"{k:<{w}s}" + "".join(f"{res[n][k]:16.4f}" for n in names) for k in keys]
    txt = "\n".join(lines) + "\n"
    print(txt)
    open(os.path.join(a.out, "summary.txt"), "w").write(txt)
    last = names[-1]
    r = runs[last]
    t, s, m = r["truth"], r["samples"], r["mean"]

    # ---- posterior vs truth -------------------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for j, (name, sl, lab) in enumerate((("sin2gamma", G, r"$\sin^2\gamma_B$"), ("log|B|", B, r"$\log_{10}|B|$ [$\mu$G]"))):
        tt = np.repeat(t[:, None, sl], s.shape[1], 1).ravel()
        lo, hi = np.percentile(t[:, sl], [0.2, 99.8])
        bins = np.linspace(lo, hi, 80)
        h, _, _ = np.histogram2d(tt, s[:, :, sl].ravel(), bins=[bins, bins])
        ax[j].pcolormesh(bins, bins, h.T, norm=LogNorm(vmin=1), cmap="viridis", rasterized=True)
        ax[j].plot([lo, hi], [lo, hi], "r--", lw=0.8)
        ax[j].set_xlabel(f"true {lab}"); ax[j].set_ylabel(f"posterior samples {lab}")
        ax[j].set_title(f"{last}: RMSE of the mean {res[last][name + ' RMSE']:.3f}", fontsize=9)
    for k, n in enumerate(names):
        rr = runs[n]
        e = ang_err(psi_deg(rr["mean"][:, C], rr["mean"][:, S]), psi_deg(rr["truth"][:, C], rr["truth"][:, S]))
        ax[2].hist(e.ravel(), bins=np.linspace(0, 90, 46), histtype="step", color=COLORS[k % 6], density=True,
                   label=f"{n} (median {np.median(e):.1f}$^\\circ$)")
    ax[2].set_yscale("log"); ax[2].set_xlabel(r"orientation error of the posterior mean [deg]")
    ax[2].set_ylabel("density"); ax[2].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "posterior_vs_truth.png"), dpi=110); plt.close(fig)

    # ---- depth dependence ---------------------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), sharex=True)
    k_ = np.arange(N)
    for k, n in enumerate(names):
        rr = runs[n]
        e = ang_err(psi_deg(rr["mean"][:, C], rr["mean"][:, S]), psi_deg(rr["truth"][:, C], rr["truth"][:, S]))
        ax[0].plot(k_, np.median(e, 0), c=COLORS[k % 6], label=n)
        ax[1].plot(k_, np.sqrt(((rr["mean"][:, G] - rr["truth"][:, G]) ** 2).mean(0)), c=COLORS[k % 6])
        ax[2].plot(k_, np.sqrt(((rr["mean"][:, B] - rr["truth"][:, B]) ** 2).mean(0)), c=COLORS[k % 6])
    for x_, yl in zip(ax, ["median orientation error [deg]", r"RMSE $\sin^2\gamma_B$", r"RMSE $\log_{10}|B|$ [dex]"]):
        x_.set_ylabel(yl); x_.set_xlabel("cell along the sightline (0 = nearest the observer)")
    ax[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "depth.png"), dpi=110); plt.close(fig)

    # ---- calibration --------------------------------------------------------------------------------------------
    levels = np.linspace(0.05, 0.95, 19)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    for k, n in enumerate(names):
        rr = runs[n]
        ax[0].plot(levels, psi_coverage_curve(rr, levels), c=COLORS[k % 6], label=n)
        ax[1].plot(levels, coverage_curve(rr["samples"][..., G], rr["truth"][:, G], levels), c=COLORS[k % 6])
        ax[2].plot(levels, coverage_curve(rr["samples"][..., B], rr["truth"][:, B], levels), c=COLORS[k % 6])
    for x_, ttl in zip(ax, ["orientation", r"$\sin^2\gamma_B$", r"$\log_{10}|B|$"]):
        x_.plot([0, 1], [0, 1], c="0.6", lw=0.8); x_.set_title(ttl)
        x_.set_xlabel("nominal credibility"); x_.set_ylabel("empirical coverage")
    ax[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "calibration.png"), dpi=110); plt.close(fig)

    # ---- example sightlines (last model) ------------------------------------------------------------------------
    lm_t = r["_lm"][1]
    picks = [int(np.argsort(lm_t[:, 3])[int(f * len(lm_t))]) for f in (0.15, 0.6, 0.97)]
    fig, ax = plt.subplots(3, 3, figsize=(12, 8), sharex=True)
    for c_, p in enumerate(picks):
        ps = psi_deg(s[p][:, C], s[p][:, S]); pt = psi_deg(t[p, C], t[p, S]); pm = psi_deg(m[p, C], m[p, S])
        dev = (ps - pm[None] + 90) % 180 - 90                               # unwrap around the circular mean
        lo, med, hi = np.percentile(dev, [16, 50, 84], 0)
        ax[0, c_].fill_between(k_, pm + lo, pm + hi, color=COLORS[0], alpha=0.3, lw=0)
        ax[0, c_].plot(k_, pm, c=COLORS[0], lw=1); ax[0, c_].plot(k_, pm + ((pt - pm + 90) % 180 - 90), "k", lw=1.1)
        for rw, sl in ((1, G), (2, B)):
            lo, med, hi = np.percentile(s[p][:, sl], [16, 50, 84], 0)
            ax[rw, c_].fill_between(k_, lo, hi, color=COLORS[0], alpha=0.3, lw=0)
            ax[rw, c_].plot(k_, med, c=COLORS[0], lw=1); ax[rw, c_].plot(k_, t[p, sl], "k", lw=1.1)
        ax[0, c_].set_title(f"LOS-mean log|B| {lm_t[p, 3]:.2f}", fontsize=9)
    for rw, yl in enumerate([r"$\psi_B$ [deg]", r"$\sin^2\gamma_B$", r"$\log_{10}|B|$ [$\mu$G]"]):
        ax[rw, 0].set_ylabel(yl)
    for c_ in range(3):
        ax[2, c_].set_xlabel("cell along the sightline")
    fig.suptitle(f"{last}: median and 16-84% of the draws (blue), truth (black)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "profiles.png"), dpi=110); plt.close(fig)

    # ---- maps (last model, first map) -------------------------------------------------------------------------------
    if r["maps"]:
        z = np.load(r["maps"][0])
        layers = [6, 22, 38, 54]
        for qn, f, cmap, lab in (("psi", lambda c: psi_deg(c[..., C], c[..., S]), "twilight", r"$\psi_B$ [deg]"),
                                 ("sin2gamma", lambda c: c[..., G], "magma", r"$\sin^2\gamma_B$"),
                                 ("logB", lambda c: c[..., B], "viridis", r"$\log_{10}|B|$")):
            cols = [("truth", z["truth"]), ("stage-2 mean", z["mu"]), ("posterior mean", z["spatial_mean"]),
                    ("one draw", z["spatial_draw"])]
            fig, ax = plt.subplots(len(layers), len(cols), figsize=(9, 9))
            vals = [f(c) for _, c in cols]
            vmin, vmax = ((-90, 90) if qn == "psi" else np.percentile(vals[0], [1, 99]))
            for i, L in enumerate(layers):
                for j, (cn, _) in enumerate(cols):
                    im = ax[i, j].imshow(vals[j][:, :, L], cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
                    ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
                    if i == 0:
                        ax[i, j].set_title(cn, fontsize=9)
                ax[i, 0].set_ylabel(f"cell {L}")
            fig.colorbar(im, ax=ax, shrink=0.6, label=lab)
            fig.savefig(os.path.join(a.out, f"maps_{qn}.png"), dpi=110); plt.close(fig)

    # ---- line-of-sight means ----------------------------------------------------------------------------------------
    med, lm_t = r["_lm"]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    pmed, ptru = psi_deg(med[:, 0], med[:, 1]), psi_deg(lm_t[:, 0], lm_t[:, 1])
    ax[0].scatter(ptru, ptru + ((pmed - ptru + 90) % 180 - 90), s=2, alpha=0.4)
    ax[0].set_xlabel(r"true LOS-mean $\psi_B$ [deg]"); ax[0].set_ylabel("median of draws [deg]")
    for j, (q, lab) in enumerate(((2, r"$\sin^2\gamma_B$"), (3, r"$\log_{10}|B|$"))):
        ax[j + 1].scatter(lm_t[:, q], med[:, q], s=2, alpha=0.4)
        lo, hi = lm_t[:, q].min(), lm_t[:, q].max()
        ax[j + 1].plot([lo, hi], [lo, hi], "r--", lw=0.8)
        ax[j + 1].set_xlabel(f"true LOS-mean {lab}"); ax[j + 1].set_ylabel("median of draws")
    fig.suptitle(f"{last}: line-of-sight means", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "los_mean.png"), dpi=110); plt.close(fig)
    print("figures in", a.out)


if __name__ == "__main__":
    main()
