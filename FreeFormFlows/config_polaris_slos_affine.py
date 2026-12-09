"""Family-split POLARIS conditional location-scale free-form flow."""
from config_polaris_slos_improved import *

output_dir = str(ROOT / "output" / "fff_polaris_slos_affine_run02")
model = dict(x_dim=x_dim, y_dim=y_dim, width=192, condition_width=192,
             blocks=2, residual_init=True, conditional_affine=True)
train_size, val_size = 524288, 4096
batch_size, steps_per_epoch, epochs = 256, 128, 24
learning_rate, min_learning_rate, warmup_epochs = 6e-4, 2e-5, 2
reconstruction_beta, hutchinson_samples = 100.0, 1
energy_weight = 512.0
early_stopping_patience, best_min_delta = 8, 1e-4
posterior_samples = 512
