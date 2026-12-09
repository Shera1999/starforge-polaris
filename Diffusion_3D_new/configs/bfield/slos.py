"""B field, stage 1: per-sightline EDM model, random init (settings of configs/slos.py). The 18.9 M x 370 training
set (28 GB) stays in pinned CPU memory (GPU budget) instead of on the GPU."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bbase import *  # noqa: F401,F403

output_dir = OUT + "stage1_slos/"
val_size = 32768
data_on_gpu = False
ema_decay = 0.9999
batch_size = 4096
lr_init = 2e-4
n_epochs = 150
n_its_per_epoch = 2048
lr_warmup_epochs = 5
lr_scheduler = cosine_schedule(n_epochs, lr_warmup_epochs, 1e-6)
best_model_min_delta = 1e-4
early_stopping_patience = 25
