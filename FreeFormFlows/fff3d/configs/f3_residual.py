"""F3: FFF of the residual r = (x - mu) / r_std around the frozen stage-2 mean, conditioned on [y, mu]. Encoder and
decoder: the stage-2 2D network (EMA weights; zero mu input columns; zeroed output layer -> identity), no 3D block.
Plain FFF loss on random 32/48/64 patches."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fff_base import *  # noqa: F401,F403

output_dir = FOUT + "F3_residual/"
target = "residual"
init = ("regression",)
refine3d = None           # 3D block: separate experiment (3-4x the cost of the FFF step)
patch_sizes = [32, 48, 64]
sightlines_per_step = 16384
n_epochs = 60
n_its_per_epoch = 256
lr_init = 5e-5
lr_new = 2e-4
lr_warmup_epochs = 2
lr_scheduler = cosine_schedule(n_epochs, lr_warmup_epochs, 1e-7)
