"""B field, stage 4c: stage 4's losses with a corrected line-of-sight-mean scale, from the STAGE-3 checkpoint, 12 epochs,
EMA decay 0.99.

Why: stage 4 used one scale (0.03) for all four LOS means. That over-weights the large cos2psi / sin2psi errors
(~0.06) against sin2gamma / log|B| (~0.04): over 28 epochs log|B| got worse (0.043 -> 0.047) while the others barely
moved. Here every quantity's scale is 0.4 x its stage-3 validation LOS-mean error (cos2psi 0.062, sin2psi 0.059,
sin2gamma 0.041, log|B| 0.043), the same ratio as the column-density term of the density/temperature run (0.03 vs
0.075 dex), so each quantity contributes equally. Started from stage 3 so the change is not mixed with stage 4's
drift."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finetune import *  # noqa: F401,F403

output_dir = OUT + "stage4_fastema/"
init_residual = OUT + "stage3_residual/model_residual_final.pt"
tot_scale = (0.025, 0.024, 0.016, 0.017)
ema_decay = 0.99
n_epochs = 12
lr_scheduler = cosine_schedule(n_epochs, lr_warmup_epochs, 1e-7)
