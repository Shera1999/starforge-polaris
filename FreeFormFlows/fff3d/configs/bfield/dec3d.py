"""B field: F4 + a zero-init 3D depth block in the decoder only (4 quantities), fine-tuned with the F4 loss -- the
best-calibrated density/temperature FFF (best line-of-sight totals). 2048 sightlines per step (GPU budget)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f4 import *  # noqa: F401,F403

output_dir = FOUT + "X_dec3d/"
init = ("fff", FOUT + "F4_finetune/model_fff_final.pt")
decoder_refine3d = dict(n_q=4, channels=32, dilations=(1, 2, 4, 8), y_emb=16, n_freq=4)
sightlines_per_step = 2048
es_max_pixels = 2048
