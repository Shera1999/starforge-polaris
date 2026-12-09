"""Stage 3: residual diffusion around the frozen stage-2 mean. Denoiser = stage-2 network (2D part, EMA weights)
conditioned on [y, mu] (zero-init mu inputs) + zero-init noise-aware 3D block (refine3d.Refine3DNoise). Plain EDM loss."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import *  # noqa: F401,F403

output_dir = OUT + "stage3_residual/"
mu_regression = OUT + "stage2_regression/model_regression.pt"
init_residual = None
refine3d = dict(channels=64, dilations=(1, 2, 4, 8), y_emb=16, n_freq=4, emb_dim=64)
patch_sizes = [32, 48, 64]
sightlines_per_step = 16384
ema_decay = 0.999
n_epochs = 80
n_its_per_epoch = 256
lr_init = 5e-5            # 2D network (from stage 2)
lr_refine = 2e-4          # new 3D block
lr_warmup_epochs = 2
lr_scheduler = cosine_schedule(n_epochs, lr_warmup_epochs, 1e-7)
es_weight = 0.0
emis_weight = 0.0
tot_weight = 0.0
