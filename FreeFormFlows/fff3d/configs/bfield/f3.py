"""B field F3: FFF of the residual r = (x - mu) / r_std around the frozen B-field stage-2 mean, conditioned on [y, mu];
encoder and decoder from the stage-2 2D network (identity at start), no 3D block, plain FFF loss on 32/48/64 patches
with spin-2-aware rotations / mirrors. 8192 sightlines per step (the B target and condition are twice as wide)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fbbase import *  # noqa: F401,F403

output_dir = FOUT + "F3_residual/"
target = "residual"
init = ("regression",)
refine3d = None
patch_sizes = [32, 48, 64]
sightlines_per_step = 8192
n_epochs = 60
n_its_per_epoch = 256
lr_init = 5e-5
lr_new = 2e-4
lr_warmup_epochs = 2
lr_scheduler = cosine_schedule(n_epochs, lr_warmup_epochs, 1e-7)
