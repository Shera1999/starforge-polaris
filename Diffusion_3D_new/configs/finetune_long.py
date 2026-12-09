"""Stage 4 continued: the stage-4 fine-tune (same losses, totals weight 0.2) for 16 more epochs from its final
checkpoint -- its val totals were still falling steadily when the 12-epoch schedule ended."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finetune import *  # noqa: F401,F403

output_dir = OUT + "stage4_long/"
init_residual = OUT + "stage4_finetune/model_residual_final.pt"
n_epochs = 16
lr_scheduler = cosine_schedule(n_epochs, lr_warmup_epochs, 1e-7)
