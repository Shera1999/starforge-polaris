"""Stage 2: regression mu(y). Stage-1 network (EMA weights) + zero-init 2D spatial layers + whole-map context block +
zero-init 3D depth block (refine3d.Refine3D), run at zero input and sigma_r = 5; all weights trained with MSE on
random patches (32/48/64 px). New layers learn faster than the pretrained backbone."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import *  # noqa: F401,F403

output_dir = OUT + "stage2_regression/"
init_slos = OUT + "stage1_slos/model_EDM.pt"
sigma_r = 5.0
refine3d = dict(channels=64, dilations=(1, 2, 4, 8), y_emb=16, n_freq=4)
patch_sizes = [32, 48, 64]
sightlines_per_step = 16384
ema_decay = 0.999
n_epochs = 150
n_its_per_epoch = 256
lr_init = 5e-5            # pretrained stage-1 backbone
lr_new = 2e-4             # new 2D spatial layers, whole-map context, 3D block
lr_warmup_epochs = 2
lr_scheduler = cosine_schedule(n_epochs, lr_warmup_epochs, 1e-7)
