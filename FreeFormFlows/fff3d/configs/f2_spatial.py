"""F2: direct spatial FFF of x (the analogue of the diffusion model I): F1's encoder and decoder + zero-init 2D
spatial layers after blocks 2/4/6 (dilations 1/2/4) and a whole-map context block after block 6 (the Diffusion_3D_new
stage-2 layout), all weights trained with the FFF loss on random 32/48/64 patches."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fff_base import *  # noqa: F401,F403

output_dir = FOUT + "F2_spatial/"
target = "x"
init = ("fff", FOUT + "F1_slos/model_fff.pt")
map_settings = dict(hidden=1024, n_blocks=8, mix_after_blocks=(2, 4, 6), mix_dilations=(1, 2, 4),
                    global_after_block=6)
patch_sizes = [32, 48, 64]
sightlines_per_step = 8192     # GPU budget: two jobs at once stay < ~32 GB
n_epochs = 60
n_its_per_epoch = 256
lr_init = 5e-5
lr_new = 2e-4
lr_warmup_epochs = 2
lr_scheduler = cosine_schedule(n_epochs, lr_warmup_epochs, 1e-7)
