"""Extra: energy-score-only generator (engression): the F3 decoder architecture, from the stage-2 network, trained only
with the energy score + totals energy score -- no flow likelihood, no encoder. Tests what the FFF terms contribute."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f3_residual import *  # noqa: F401,F403

output_dir = FOUT + "X_engression/"
fff_weight = 0.0
sightlines_per_step = 8192
es_weight, es_m, es_max_pixels = 1.0, 4, 8192
tot_weight, tot_scale = 0.2, (0.03, 0.03)
