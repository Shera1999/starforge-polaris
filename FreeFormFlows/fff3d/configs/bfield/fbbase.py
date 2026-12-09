"""Magnetic-field version of the fff3d pipeline: the data, scalers, spin-2 augmentation, frozen stage-2 mean mu(y) and
the 16 comparison maps of the Diffusion_3D_new B-field run (its configs/bfield/bbase.py):
  target x (256): per cell 00..63 cos2psi_B, sin2psi_B, sin2gamma_B, log10|B| [uG]
  condition y (114): per band (all 38) log10 I, Q/I, U/I
FFF settings as configs/fff_base.py."""
import os, sys
sys.path.insert(0, "/home/ilion/0/sjafaritabar/STARFORGE/Diffusion_3D_new/configs/bfield")
from bbase import *  # noqa: F401,F403   (sets OUT = Diffusion_3D_new/output/bfield/)

D3_OUT = OUT
FOUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "output", "bfield") + "/"
mu_regression = D3_OUT + "stage2_regression/model_regression.pt"
n_sel_maps = 8
ema_decay = 0.999
beta = 100.0
es_weight, tot_weight = 0.0, 0.0
totals_kind = "los_mean"
