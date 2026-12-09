"""B field, stage 4: + energy score on 4 differentiable samples + energy score on the line-of-sight MEAN of every
quantity (the B analogue of the density/temperature totals: polarization sees LOS-averaged orientation), units 0.03,
weight 0.2. 28 epochs = the 12 + 16 epochs (4a + 4b) of the density/temperature run in one schedule."""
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
totals_kind = "los_mean"
tot_scale = (0.03, 0.03, 0.03, 0.03)
n_epochs = 28
n_its_per_epoch = 64
lr_init = 3e-5
lr_refine = 1e-4
lr_warmup_epochs = 1
lr_scheduler = cosine_schedule(n_epochs, lr_warmup_epochs, 1e-7)
