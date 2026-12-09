"""Histograms of the observations (log10 I per band) of the current STARFORGE + POLARIS dataset v1 (all splits, 38 bands,
MJy/sr, noise-free, unconvolved) vs the old dust3d ISRF dataset (31 bands, 3D_data_DensTemp_DATA_16082022_ISRF; the
unconvolved "_raw" maps, read from the cINN_SCOOP .npy cache = the same rows as the CSV).

Old units: POLARIS detector maps in Jy/px (FITS CUNIT4), pixel 1.92875e14 m = 0.00625 pc at 3.703e18 m (120 pc), the
same for every cloud: Omega_px = (0.00298431635795279 deg)^2 = 2.713e-9 sr, so log10 I[MJy/sr] = log10 F[Jy/px]
- log10(Omega_px) - 6 = log10 F + 2.567. Bands are matched by wavelength; the old 350 um SPIRE 2 and ALMA 10 columns are
the same detector file (only SPIRE 2 is used); 8 current bands (IRAS, AKARI, Planck) have no old counterpart.

Writes output/prior_comparison/obs_counts.npz, obs_histograms_counts.png (log counts) and obs_histograms_density.png
(normalised: probability density per unit log10 I). Run from the repository root (low priority)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from common import load_config
from data import load_starforge_split

OUT = "output/prior_comparison"
OLD = ("/home/ilion/0/sjafaritabar/projects/cINN_SCOOP/data/temp_dust3d_isrf_slos_raw/"
       "3D_data_DensTemp_DATA_16082022_ISRF_unravelled_observations.npy")
OLD_WAVE = [3.4, 3.6, 4.5, 4.6, 5.8, 8.0, 8.28, 12.0, 12.13, 14.65, 21.34, 22.0, 24.0, 53.0, 63.0, 70.0, 89.0, 100.0,
            154.0, 160.0, 214.0, 250.0, 350.0, 350.0, 460.0, 500.0, 690.0, 870.0, 945.0, 1100.0, 1300.0]
OLD_NAME = ["wise_1", "irac_1", "irac_2", "wise_2", "irac_3", "irac_4", "msx_1", "wise_3", "msx_2", "msx_3", "msx_4",
            "wise_4", "mips", "sofia_A", "sofia_B", "pacs_1", "sofia_C", "pacs_2", "sofia_D", "pacs_3", "sofia_E",
            "spire_1", "spire_2", "alma_10_c43_8", "alma_9_c43_8", "spire_3", "alma_8_c43_8", "laboca",
            "alma_7_c43_8", "bolocam", "alma_6_c43_8"]
OMEGA = np.radians(0.00298431635795279) ** 2
OLD_OFFSET = -np.log10(OMEGA) - 6.0
NB = 160

cfg = load_config("configs/base.py")
bands = pd.read_csv(cfg.band_table)
wave = bands.wavelength_um.to_numpy()
old_col = [next((i for i, w in enumerate(OLD_WAVE) if abs(w - wl) < 1e-3 * wl and OLD_NAME[i] != "alma_10_c43_8"), None)
           for wl in wave]
cache = os.path.join(OUT, "obs_counts.npz")
if os.path.exists(cache):
    z = np.load(cache)
    edges, cur, old = z["edges"], z["cur"], z["old"]
    n_cur, n_old = int(z["n_cur"]), int(z["n_old"])
else:
    ys = [load_starforge_split(cfg.starforge_root, s, cfg.x_col_names, cfg.y_col_names, cfg.data_temp_dir)[1]
          for s in ("train", "val", "test")]
    a = np.load(OLD, mmap_mode="r")
    sub_c = np.concatenate([y[::50] for y in ys]).astype(np.float64)
    sub_o = np.asarray(a[::25], dtype=np.float64) + OLD_OFFSET
    edges = np.zeros((len(wave), NB + 1))
    for b in range(len(wave)):
        v = [sub_c[:, b]] + ([sub_o[:, old_col[b]]] if old_col[b] is not None else [])
        lo = min(np.percentile(x, 0.01) for x in v); hi = max(np.percentile(x, 99.99) for x in v)
        pad = 0.05 * (hi - lo)
        edges[b] = np.linspace(lo - pad, hi + pad, NB + 1)
    cur = np.zeros((len(wave), NB)); old = np.zeros((len(wave), NB))
    for y in ys:
        for s in range(0, len(y), 1 << 20):
            c = np.asarray(y[s:s + (1 << 20)], dtype=np.float64)
            for b in range(len(wave)):
                cur[b] += np.histogram(c[:, b], edges[b])[0]
    for s in range(0, len(a), 1 << 20):
        c = np.asarray(a[s:s + (1 << 20)], dtype=np.float64) + OLD_OFFSET
        for b in range(len(wave)):
            if old_col[b] is not None:
                old[b] += np.histogram(c[:, old_col[b]], edges[b])[0]
    n_cur, n_old = sum(len(y) for y in ys), len(a)
    os.makedirs(OUT, exist_ok=True)
    np.savez(cache, edges=edges, cur=cur, old=old, n_cur=n_cur, n_old=n_old, wave=wave)

for kind in ("counts", "density"):
    fig, ax = plt.subplots(7, 6, figsize=(20, 20))
    for b, a_ in enumerate(ax.flat):
        if b >= len(wave):
            a_.axis("off"); continue
        e = edges[b]; w = e[1] - e[0]
        for h, col, n in ((cur[b], "#1b5e9e", n_cur), (old[b], "#d95f02", n_old)):
            if h.sum() == 0:
                continue
            v = h if kind == "counts" else h / (h.sum() * w)
            a_.step(e, np.append(v, v[-1]), where="post", color=col, lw=1.1)
        if kind == "counts":
            a_.set_yscale("log")
        nm = bands.column_name[b].split("_or_")[0]
        a_.set_title(f"{wave[b]:g} um  {nm}" + ("" if old_col[b] is not None else "  (current only)"), fontsize=8.5)
        a_.tick_params(labelsize=7)
        if b % 6 == 0:
            a_.set_ylabel("number of sightlines" if kind == "counts" else "probability density", fontsize=8)
        if b >= 32:
            a_.set_xlabel(r"$\log_{10} I_\nu$ [MJy sr$^{-1}$]", fontsize=8)
    ax.flat[-3].plot([], [], color="#1b5e9e", label=f"current STARFORGE+POLARIS ({n_cur / 1e6:.1f} M sightlines)")
    ax.flat[-3].plot([], [], color="#d95f02", label=f"old dust3d ISRF ({n_old / 1e6:.1f} M sightlines; Jy/px -> MJy/sr)")
    ax.flat[-3].legend(loc="center", fontsize=11, frameon=False)
    fig.suptitle("Observations per band, " + ("number of sightlines (log scale)" if kind == "counts" else
                 "normalised histograms (probability density)") + "; noise-free, unconvolved", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(os.path.join(OUT, f"obs_histograms_{kind}.png"), dpi=90)
    fig.savefig(os.path.join(OUT, f"obs_histograms_{kind}.pdf"))
    plt.close(fig)
print("written", OUT)
