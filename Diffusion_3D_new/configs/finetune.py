"""Stage 4: stage 3 + energy score on 4 differentiable samples (10 Heun steps, <= 4096 pixels per step) of the
profiles x = mu + r_std r, + energy score on the samples' line-of-sight totals [log10 column, mass-weighted T]
(units 0.03 / 0.03, weight 0.2). 12 epochs x 64 steps."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from residual import *  # noqa: F401,F403

output_dir = OUT + "stage4_finetune/"
init_residual = OUT + "stage3_residual/model_residual_final.pt"
es_weight = 1.0
es_m = 4
es_steps = 10
es_max_pixels = 4096
tot_weight = 0.2
tot_scale = (0.03, 0.03)
n_epochs = 12
n_its_per_epoch = 64
lr_init = 3e-5
lr_refine = 1e-4
lr_warmup_epochs = 1
lr_scheduler = cosine_schedule(n_epochs, lr_warmup_epochs, 1e-7)
