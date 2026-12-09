"""Magnetic-field version of the Diffusion_3D_new pipeline (same four stages and settings as the density/temperature
run, configs/*.py). Only the data differ:
  target x (256): per cell k = 00..63 (00 nearest the observer)
                  cos2psi_B_k, sin2psi_B_k   plane-of-sky field orientation (sign-free: B and -B equal)
                  sin2gamma_B_k              B_pos^2 / B_tot^2 (1 = in the sky plane, 0 = along the LOS)
                  B_tot_k_log                log10 |B| [uG]
                  only sign-free quantities: polarization is quadratic in B
  condition y (114): per band (all 38, 3.4 um - 1.38 mm) log10 I [MJy/sr], Q/I, U/I (noise-free; the 14 mid-IR bands
                  are unobservably faint and their polarization ignores scattering -> upper-bound experiment)
Spin-2 pairs (cos2psi, sin2psi) and (Q/I, U/I) are scaled with one common rms and rotated / mirrored together with the
sky: any angle per sightline in stage 1, multiples of 90 deg + mirror for whole patches in stages 2-4."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from base import *  # noqa: F401,F403

OUT = ROOT + "/output/bfield/"
K = [f"{k:02d}" for k in range(N_CELLS)]
x_col_names = ([f"cos2psi_B_{k}" for k in K] + [f"sin2psi_B_{k}" for k in K]
               + [f"sin2gamma_B_{k}" for k in K] + [f"B_tot_{k}_log" for k in K])
_bands = [c[:-len("_I_log")] for c in y_col_names]          # the 38 bands of base.py, in wavelength order
y_col_names = ([f"{b}_I_log" for b in _bands] + [f"{b}_Q/{b}_I" for b in _bands] + [f"{b}_U/{b}_I" for b in _bands])
x_dim, y_dim = len(x_col_names), len(y_col_names)
x_spin2_pairs = [(f"cos2psi_B_{k}", f"sin2psi_B_{k}") for k in K]
y_spin2_pairs = [(f"{b}_Q/{b}_I", f"{b}_U/{b}_I") for b in _bands]
spin2_rotation_augment = True
quantities = [("cos2psi", ""), ("sin2psi", ""), ("sin2gamma", ""), ("log|B|", "dex")]
denoiser_settings = dict(denoiser_settings, x_dim=x_dim, y_dim=y_dim)
reference_selection = ROOT + "/reference/bfield_val16_selection.npz"     # same 16 maps / 160 pixels as val16
compare_summary = reference_selection
