"""Continue the epoch-12 POLARIS checkpoint for two full low-rate passes."""
from config_polaris_slos_full import *

output_dir = str(ROOT / "output" / "fff_polaris_slos_continue01")
epochs = 14
learning_rate = min_learning_rate = 2e-5
train_seed = 667
