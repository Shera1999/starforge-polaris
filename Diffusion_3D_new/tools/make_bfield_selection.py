"""reference/bfield_val16_selection.npz: the 16 comparison val maps and 160 pixels per map of reference/val16_selection.npz,
with x_true = the B-field targets (configs/bfield/bbase.py). param_range = range of the val split (NRMSE display only).
Run from the repository root: python tools/make_bfield_selection.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from common import load_config
from spatial_data import load_starforge_maps

cfg = load_config("configs/bfield/bbase.py")
ref = np.load("reference/val16_selection.npz")
xm, ym, meta = load_starforge_maps(cfg.starforge_root, "val", cfg.x_col_names, cfg.y_col_names, cfg.data_temp_dir)
maps, n_pix = ref["maps"], len(ref["test_index"]) // len(ref["maps"])
x_true = np.concatenate([np.asarray(xm[m], dtype=np.float64).reshape(-1, cfg.x_dim)[ref["test_index"][i * n_pix:(i + 1) * n_pix] - m * 4096]
                         for i, m in enumerate(maps)])
flat = xm.reshape(-1, cfg.x_dim)
param_range = np.asarray(flat.max(0), np.float64) - np.asarray(flat.min(0), np.float64)
np.savez(cfg.reference_selection, maps=maps, test_index=ref["test_index"], x_true=x_true, param_range=param_range,
         families=ref["families"], split=ref["split"])
print(cfg.reference_selection, x_true.shape)
