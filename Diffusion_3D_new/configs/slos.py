"""Stage 1: per-sightline (SLoS) EDM model, random init. 150 epochs x 2048 steps x 4096 sightlines."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import *  # noqa: F401,F403

output_dir = OUT + "stage1_slos/"
val_size = 32768
data_on_gpu = True
ema_decay = 0.9999
batch_size = 4096
lr_init = 2e-4
n_epochs = 150
n_its_per_epoch = 2048
lr_warmup_epochs = 5
lr_scheduler = cosine_schedule(n_epochs, lr_warmup_epochs, 1e-6)
best_model_min_delta = 1e-4
early_stopping_patience = 25
