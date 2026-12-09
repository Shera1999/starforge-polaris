from pathlib import Path
ROOT = Path(__file__).resolve().parent
data_path, cache_dir = str(ROOT / "data_cache/toy.parquet"), str(ROOT / "data_cache")
output_dir = str(ROOT / "output/toy")
x_col_names, y_col_names = [f"x{i}" for i in range(4)], [f"y{i}" for i in range(3)]
x_dim, y_dim = 4, 3
test_size, val_size, split_seed = 512, 512, 42
model = dict(x_dim=4, y_dim=3, width=64, condition_width=32, blocks=2, dropout=0.0)
device = "cuda"; weight_seed, train_seed = 1337, 666
batch_size, steps_per_epoch, epochs = 128, 16, 3
learning_rate, weight_decay, gradient_clip = 2e-4, 0.0, 1.0
warmup_epochs, min_learning_rate = 1, 1e-6
reconstruction_beta, hutchinson_samples = 100.0, 1
early_stopping_patience, best_min_delta = 5, 1e-4
eval_queries, posterior_samples, sample_batch_size = 32, 128, 128
credible_levels = (0.5, 0.68, 0.9, 0.95)

