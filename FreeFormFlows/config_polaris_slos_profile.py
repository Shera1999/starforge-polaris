"""Profile-aware all-band FFF for family-split POLARIS dataset v1."""
from config_polaris_slos_improved import *

output_dir = str(ROOT / "output" / "fff_polaris_slos_profile_run01")

band_wavelengths = [
    3.4, 3.6, 4.5, 4.6, 5.8, 8.0, 8.28, 12.0, 12.13, 14.65,
    21.34, 22.0, 24.0, 25.0, 53.0, 60.0, 63.0, 65.0, 70.0, 89.0,
    90.0, 100.0, 140.0, 154.0, 160.0, 214.0, 250.0, 350.0, 460.0,
    500.0, 550.0, 690.0, 849.0, 870.0, 945.0, 1100.0, 1300.0, 1380.0,
]

model = dict(
    x_dim=x_dim,
    y_dim=y_dim,
    architecture="profile_hybrid",
    profile_length=64,
    profile_channels=128,
    condition_width=256,
    blocks=8,
    attention_heads=8,
    attention_every=4,
    band_wavelengths=band_wavelengths,
    dropout=0.0,
)

# The structured model is more parameter-efficient; use the same low-variance
# FFF objective and conservative optimizer settings as the improved baseline.
learning_rate = 1e-4
weight_decay = 1e-6
warmup_epochs = 8
hutchinson_samples = 2

# Attention/JVP memory scales with batch size; this setting leaves headroom for
# the 15 GiB family-split training tensors while keeping the GPU saturated.
batch_size = 256
steps_per_epoch = 1024
