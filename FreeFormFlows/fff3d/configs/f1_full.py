"""F1 retrained for its full schedule (the first F1 run was stopped after ~6 of 60 epochs when the GPU was given to the
B-field run); identical settings, new output directory."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f1_slos import *  # noqa: F401,F403

output_dir = FOUT + "F1_full/"
