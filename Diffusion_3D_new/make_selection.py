"""Turn a Diffusion_3D spatial_eval_starforge.py output (posterior_summary.npz) into a selection npz for evaluate.py
--selection, so the new models are sampled on exactly the same maps and pixels as I.

Usage: python make_selection.py <old eval dir>/spatial/eval/posterior_summary.npz reference/<name>_selection.npz
"""
import sys

import numpy as np

z = np.load(sys.argv[1])
np.savez(sys.argv[2], maps=z["maps"], test_index=z["test_index"], x_true=z["x_true"], param_range=z["param_range"],
         families=z["families"], split=z["split"])
print(f"{sys.argv[2]}: {z['split']} maps {list(z['maps'])} (families {list(z['families'])}), {len(z['test_index'])} pixels")
