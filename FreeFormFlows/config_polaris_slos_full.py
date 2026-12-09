"""Full shuffled passes over the family-disjoint POLARIS training set."""
from config_polaris_slos_affine import *

output_dir = str(ROOT / "output" / "fff_polaris_slos_full_run01")
train_size, val_size = None, 32768
full_pass = True
batch_size, epochs = 8192, 12
learning_rate, warmup_epochs = 0.0004, 1
early_stopping_patience, best_min_delta = 3, 0.0001
