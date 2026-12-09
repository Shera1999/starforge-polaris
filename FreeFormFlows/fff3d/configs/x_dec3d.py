"""Extra: F4 + a zero-init 3D depth block (32 channels, dilations 1/2/4/8) in the decoder only, fine-tuned with the F4
loss. 2048 sightlines per step (the 3D block is 3-4x the cost of the rest; ~29 GB at 4096)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f4_finetune import *  # noqa: F401,F403

output_dir = FOUT + "X_dec3d/"
init = ("fff", FOUT + "F4_finetune/model_fff_final.pt")
decoder_refine3d = dict(channels=32, dilations=(1, 2, 4, 8), y_emb=16, n_freq=4)
sightlines_per_step = 2048     # GPU budget: ~29 GB at 4096 with the 3D block; must share the GPU
es_max_pixels = 2048
