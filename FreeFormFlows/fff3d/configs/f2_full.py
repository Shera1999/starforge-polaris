"""F2 from the fully trained F1 (configs/f1_full.py); otherwise identical to f2_spatial.py."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f2_spatial import *  # noqa: F401,F403

output_dir = FOUT + "F2_full/"
init = ("fff", FOUT + "F1_full/model_fff.pt")
