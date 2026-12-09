"""Condition-sensitive profile FFF for all-band POLARIS dataset v1."""
from config_polaris_slos_profile import *

output_dir = str(ROOT / "output" / "fff_polaris_slos_crossattn_run01")
model = dict(model, cross_attention=True)

# Stable optimization: the previous 1e-4 run was noisy and selected a lucky
# validation Hutchinson draw. Validation probes are fixed across epochs here.
learning_rate = 2e-5
min_learning_rate = 5e-7
warmup_epochs = 5
validation_seed = 20261123

# Let likelihood dominate the identity-cycle shortcut, and explicitly require
# the decoder to distinguish correct SEDs from shuffled ones.
reconstruction_beta = 300.0
conditional_weight = 5.0
conditional_margin = 1.0

early_stopping_patience = 50
best_min_delta = 1e-3
