"""B field F4: F3 + energy score on 4 samples of the profiles + energy score on the samples' line-of-sight means of
every quantity, with the per-quantity scales of the diffusion B stage 4c (0.4 x the stage-3 LOS-mean errors)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f3 import *  # noqa: F401,F403

output_dir = FOUT + "F4_finetune/"
init = ("fff", FOUT + "F3_residual/model_fff_final.pt")
es_weight = 1.0
es_m = 4
es_max_pixels = 8192
tot_weight = 0.2
tot_scale = (0.025, 0.024, 0.016, 0.017)
n_epochs = 24
n_its_per_epoch = 256
lr_init = 3e-5
lr_new = 1e-4
lr_warmup_epochs = 1
lr_scheduler = cosine_schedule(n_epochs, lr_warmup_epochs, 1e-7)
