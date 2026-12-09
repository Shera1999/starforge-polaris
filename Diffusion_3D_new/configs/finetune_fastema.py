"""Stage 4 continued again: from stage4_long's final checkpoint, same losses (totals weight 0.2), 12 epochs, with a
faster EMA (decay 0.99, ~100 steps) -- with 0.999 the EMA spans the whole ~1000-step run, which looked like the
bottleneck for the line-of-sight totals."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finetune import *  # noqa: F401,F403

output_dir = OUT + "stage4_fastema/"
init_residual = OUT + "stage4_long/model_residual_final.pt"
ema_decay = 0.99
n_epochs = 12
lr_scheduler = cosine_schedule(n_epochs, lr_warmup_epochs, 1e-7)
