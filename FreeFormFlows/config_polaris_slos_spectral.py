"""Validation-selected spectral experiment starting from the epoch-14 flow."""
from config_polaris_slos_continue import *

parent_checkpoint = str(Path(output_dir) / "model_fff_best.pt")
output_dir = str(ROOT / "output" / "fff_polaris_slos_spectral01")
