"""Shared settings of the Diffusion_3D_new pipeline (STARFORGE + POLARIS, density + temperature, all 38 bands).

Pipeline (each stage starts from the previous one; run_pipeline.sh runs them all):
  stage 1  SLoS        per-sightline conditional EDM diffusion model (residual MLP, FiLM), random init
  stage 2  regression  mu(y): stage-1 network + 2D spatial layers + whole-map context + 3D depth block, run
                       deterministically (zero input, fixed sigma_r), all weights trained with MSE
  stage 3  residual    EDM diffusion of r = (x - mu) / r_std: stage-2 network conditioned on [y, mu] + noise-aware
                       3D depth block
  stage 4  fine-tune   stage 3 + energy score on samples (profiles) + energy score on line-of-sight totals
The stage configs import this file and only add their own settings."""
import os as _os

import pandas as _pd

ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
OUT = _os.path.join(ROOT, "output") + "/"

# ---- data -------------------------------------------------------------------------------------------------------
starforge_root = "/scratch/sjafaritabar/starforge_polaris_dataset_v1"
data_temp_dir = "/scratch/sjafaritabar/ml_cache/edm_starforge_v1/"
band_table = "/home/ilion/0/sjafaritabar/STARFORGE/wavelength_telescope_mapping.csv"
N_CELLS = 64
x_col_names = [f"dens_dust_{k:02d}_log" for k in range(N_CELLS)] + [f"temp_polaris_{k:02d}" for k in range(N_CELLS)]
y_col_names = [f"{b}_I_log" for b in _pd.read_csv(band_table).column_name]          # all 38 bands, 3.4 um - 1.38 mm
x_dim, y_dim = len(x_col_names), len(y_col_names)
y_noise_log10_std = 0.0                       # noise-free observations
# the 16 validation maps (and 160 pixels each) all comparisons are made on; model selection uses 64 other val maps
# from families not among these 16
reference_selection = ROOT + "/reference/val16_selection.npz"
compare_summary = reference_selection
n_val_maps = 64

# ---- network (stage 1 backbone; later stages add layers to it) ------------------------------------------------------
sigma_data = 1.0
denoiser_settings = dict(x_dim=x_dim, y_dim=y_dim, y_embed_dim=256, noise_embed_dim=128, hidden=1024, n_blocks=8)
mix_after_blocks = (2, 4, 6)                  # 2D spatial layers (zero-init) after these residual blocks
mix_channels = 128
mix_kernel_size = 3
mix_dilations = (1, 2, 4)                     # multi-scale: +-14 px reach in total
global_after_block = 6                        # whole-map context block

# ---- EDM ---------------------------------------------------------------------------------------------------------
p_mean, p_std = -1.2, 1.2
sigma_min, sigma_max, rho = 0.002, 80.0, 7.0
sample_num_steps = 32

# ---- training defaults ------------------------------------------------------------------------------------------------
device = "cuda"
seed_ts_split, seed_weight_init, seed_train = 42, 1337, 666
adam_betas = (0.9, 0.999)
l2_weight_reg = 0.0
gradient_clip_norm = 1.0
verbose = True
progress_bar = False
plot_loss_curve = True


def cosine_schedule(n_epochs, warmup, eta_min):
    return {"name": "SequentialLR", "schedulers": ["LinearLR", "CosineAnnealingLR"],
            "settings": [{"start_factor": 0.1, "end_factor": 1.0, "total_iters": warmup},
                         {"T_max": n_epochs - warmup, "eta_min": eta_min}],
            "milestones": [warmup]}
