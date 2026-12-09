"""Prior (training-set) histograms, in counts, of the per-cell gas number density and dust temperature:
current STARFORGE + POLARIS dataset v1 (all splits, 64 cells per sightline) vs the old dust3d ISRF dataset
(3D_data_DensTemp_DATA_16082022_ISRF_unravelled.csv, 32 cells per sightline; read from its cINN_SCOOP .npy cache, same rows).

Units: n [cm^-3] gas particles. Current: n = 100 rho_dust / (2.33 m_u) (dataset manifest; dust-to-gas 0.01).
Old: log_dens_z = log10 of the POLARIS gas number density [m^-3] (input_midplane_3d plane 0) -> -6 for cm^-3.
Temperature: current temp_polaris [K]; old log_temp_z = log10 T [K].
Writes output/prior_comparison/prior_histograms.png and counts.npz. Run from the repository root (low priority)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.getcwd())
from common import load_config
from data import load_starforge_split

OUT = "output/prior_comparison"
OLD = ("/home/ilion/0/sjafaritabar/projects/cINN_SCOOP/data/temp_dust3d_isrf_slos_raw/"
       "3D_data_DensTemp_DATA_16082022_ISRF_unravelled_parameters.npy")
M_U = 1.66053906660e-24
LOG_N_FROM_RHO_DUST = 2.0 - np.log10(2.33 * M_U)
n_bins = np.linspace(-2, 10, 241)            # log10 n [cm^-3]
t_bins = np.linspace(0, 400, 801)            # T [K] (linear)
lt_bins = np.linspace(0.5, 3.5, 301)         # log10 T

def _compute():
  cfg = load_config("configs/base.py")
  cur = {k: np.zeros(len(b) - 1) for k, b in (("n", n_bins), ("t", t_bins), ("lt", lt_bins))}
  n_sl_cur = 0
  for split in ("train", "val", "test"):
      x, _ = load_starforge_split(cfg.starforge_root, split, cfg.x_col_names, cfg.y_col_names, cfg.data_temp_dir)
      n_sl_cur += len(x)
      for s in range(0, len(x), 1 << 20):
          c = np.asarray(x[s:s + (1 << 20)], dtype=np.float64)
          cur["n"] += np.histogram(c[:, :64] + LOG_N_FROM_RHO_DUST, n_bins)[0]
          cur["t"] += np.histogram(c[:, 64:], t_bins)[0]
          cur["lt"] += np.histogram(np.log10(c[:, 64:]), lt_bins)[0]
      print(split, len(x), flush=True)
      del x

  old = {k: np.zeros_like(v) for k, v in cur.items()}
  a = np.load(OLD, mmap_mode="r")
  for s in range(0, len(a), 1 << 20):
      c = np.asarray(a[s:s + (1 << 20)], dtype=np.float64)
      old["n"] += np.histogram(c[:, :32] - 6.0, n_bins)[0]
      old["t"] += np.histogram(10 ** c[:, 32:], t_bins)[0]
      old["lt"] += np.histogram(c[:, 32:], lt_bins)[0]
  n_sl_old = len(a)
  print("old", n_sl_old, flush=True)
  os.makedirs(OUT, exist_ok=True)
  np.savez(os.path.join(OUT, "counts.npz"), n_bins=n_bins, t_bins=t_bins, lt_bins=lt_bins,
           **{f"cur_{k}": v for k, v in cur.items()}, **{f"old_{k}": v for k, v in old.items()},
           n_sightlines_cur=n_sl_cur, n_sightlines_old=n_sl_old)
  return cur, old, n_sl_cur, n_sl_old


if os.path.exists(os.path.join(OUT, "counts.npz")):
    z = np.load(os.path.join(OUT, "counts.npz"))
    cur = {k: z[f"cur_{k}"] for k in ("n", "t", "lt")}; old = {k: z[f"old_{k}"] for k in ("n", "t", "lt")}
    n_sl_cur, n_sl_old = int(z["n_sightlines_cur"]), int(z["n_sightlines_old"])
else:
    cur, old, n_sl_cur, n_sl_old = _compute()


def stats(h, b):
    c = 0.5 * (b[1:] + b[:-1]); cdf = np.cumsum(h) / h.sum()
    q = [c[np.searchsorted(cdf, p)] for p in (0.01, 0.5, 0.99)]
    return q


lab_c = f"current STARFORGE+POLARIS ({n_sl_cur / 1e6:.1f} M sightlines x 64 cells)"
lab_o = f"old dust3d ISRF ({n_sl_old / 1e6:.1f} M sightlines x 32 cells)"
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
for row, ylog in enumerate((False, True)):
    for j, (k, b, xl) in enumerate((("n", n_bins, r"$\log_{10} n$ [cm$^{-3}$]"), ("t", t_bins, r"$T_\mathrm{d}$ [K]"),
                                    ("lt", lt_bins, r"$\log_{10} T_\mathrm{d}$ [K]"))):
        a_ = ax[row, j]
        a_.step(b, np.append(cur[k], cur[k][-1]), where="post", color="#1b5e9e", lw=1.2, label=lab_c)
        a_.step(b, np.append(old[k], old[k][-1]), where="post", color="#d95f02", lw=1.2, label=lab_o)
        if ylog:
            a_.set_yscale("log")
        a_.set_xlabel(xl); a_.set_ylabel("number of cells" + (" (log)" if ylog else ""))
        a_.set_xlim(*{"n": (-2, 8), "t": (5, 30), "lt": (0.75, 2.0)}[k])
        if row == 0:
            qc, qo = stats(cur[k], b), stats(old[k], b)
            a_.set_title(f"1/50/99%: current {qc[0]:.2f} / {qc[1]:.2f} / {qc[2]:.2f}\n"
                         f"old {qo[0]:.2f} / {qo[1]:.2f} / {qo[2]:.2f}", fontsize=8)
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.955))
fig.suptitle("Prior distributions of the per-cell targets (counts, all cells of all sightlines; T panel cut at 30 K, "
             "full range in log T)", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(os.path.join(OUT, "prior_histograms.png"), dpi=120)
fig.savefig(os.path.join(OUT, "prior_histograms.pdf"))
plt.close(fig)

# normalised version: probability density (per unit of the x axis), so the two datasets' shapes compare directly
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for j, (k, b, xl) in enumerate((("n", n_bins, r"$\log_{10} n$ [cm$^{-3}$]"), ("t", t_bins, r"$T_\mathrm{d}$ [K]"),
                                ("lt", lt_bins, r"$\log_{10} T_\mathrm{d}$ [K]"))):
    w = b[1] - b[0]
    for h, col, lab in ((cur[k], "#1b5e9e", lab_c), (old[k], "#d95f02", lab_o)):
        v = h / (h.sum() * w)
        ax[j].step(b, np.append(v, v[-1]), where="post", color=col, lw=1.2, label=lab)
    ax[j].set_xlabel(xl); ax[j].set_ylabel("probability density")
    ax[j].set_xlim(*{"n": (-2, 8), "t": (5, 30), "lt": (0.75, 2.0)}[k])
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.93))
fig.suptitle("Prior distributions of the per-cell targets, normalised (probability density)", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.86))
fig.savefig(os.path.join(OUT, "prior_histograms_density.png"), dpi=120)
fig.savefig(os.path.join(OUT, "prior_histograms_density.pdf"))
print("written", OUT)
