"""Extra: F3 with the energy scores of F4 from the first step (cheap for an FFF: a sample is one decoder call)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f3_residual import *  # noqa: F401,F403

output_dir = FOUT + "X_es_from_start/"
sightlines_per_step = 8192
es_weight, es_m, es_max_pixels = 1.0, 4, 8192
tot_weight, tot_scale = 0.2, (0.03, 0.03)
