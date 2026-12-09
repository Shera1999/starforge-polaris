"""F1: per-sightline FFF of x given the 38 bands. Encoder and decoder: residual MLP 1024 wide, 8 FiLM blocks
(the Diffusion_3D_new stage-1 network without noise input), identity at initialisation, random init."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fff_base import *  # noqa: F401,F403

output_dir = FOUT + "F1_slos/"
target = "x"
init = None
map_settings = dict(hidden=1024, n_blocks=8)
patch_sizes = [1]
sightlines_per_step = 4096
n_epochs = 60
n_its_per_epoch = 2048
lr_init = 2e-4
lr_warmup_epochs = 3
lr_scheduler = cosine_schedule(n_epochs, lr_warmup_epochs, 1e-6)
