"""Shared settings of the fff3d free-form-flow pipeline. Data, scalers, the 16 comparison maps and the
model-selection maps are exactly those of Diffusion_3D_new (its configs/base.py is imported); the frozen stage-2
regression mean mu(y) and the scalers come from its stage-2 checkpoint.

Stages:
  F1  SLoS FFF          per-sightline FFF of x given y, residual-MLP encoder and decoder, random init
  F2  spatial FFF       F1 + 2D spatial layers + whole-map context in both maps, on whole patches (direct model of x)
  F3  residual FFF      FFF of r = (x - mu) / r_std given [y, mu]; both maps from the stage-2 network + 3D blocks
  F4  fine-tune         F3 + energy score on samples + energy score on line-of-sight totals"""
import os, sys
sys.path.insert(0, "/home/ilion/0/sjafaritabar/STARFORGE/Diffusion_3D_new/configs")
from base import *  # noqa: F401,F403

D3_OUT = OUT
FOUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output") + "/"
mu_regression = D3_OUT + "stage2_regression/model_regression.pt"
n_sel_maps = 8                # whole validation maps scored every epoch (model selection by energy score)
ema_decay = 0.999
beta = 100.0                  # reconstruction weight (per-dimension MSE vs per-dimension NLL)
es_weight, tot_weight = 0.0, 0.0
