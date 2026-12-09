"""Extra: beta sweep -- F3 with reconstruction weight beta = 1000 (F3: 100), 30 epochs x 256 steps x 8192 sightlines
(compare with F3 at the same number of sightlines seen)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f3_residual import *  # noqa: F401,F403

output_dir = FOUT + "X_beta1000/"
beta = 1000.0
sightlines_per_step = 8192
n_epochs = 30
lr_scheduler = cosine_schedule(n_epochs, lr_warmup_epochs, 1e-7)
