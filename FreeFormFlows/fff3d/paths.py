"""Make the Diffusion_3D_new modules importable (data loading, network blocks, stage-2 regression, evaluation tools).
Import this module first in every fff3d script. fff3d deliberately has no module named like one of Diffusion_3D_new's."""
import os
import sys

FFF3D = os.path.dirname(os.path.abspath(__file__))
D3 = "/home/ilion/0/sjafaritabar/STARFORGE/Diffusion_3D_new"
if D3 not in sys.path:
    sys.path.insert(1, D3)
