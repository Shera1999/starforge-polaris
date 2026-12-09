"""Direct comparison to cINN_SCOOP and diffusion_3D STARFORGE SLOS runs."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
data_path = "/home/ilion/0/sjafaritabar/STARFORGE/M2e5_R30_Res585/training_dataset_full.parquet"
cache_dir = str(ROOT / "data_cache")
# Exact arrays extracted by diffusion_3D from the data_path and columns below.
# These permit paired training when the original parquet is offline/relocated.
cached_x_path = str(ROOT.parent / "diffusion_3D/data_temp/training_dataset_full_69987e34a4a6a7bc_parameters.npy")
cached_y_path = str(ROOT.parent / "diffusion_3D/data_temp/training_dataset_full_69987e34a4a6a7bc_observations.npy")
output_dir = str(ROOT / "output" / "fff_starforge_slos_run01")

x_col_names = ([f"log_dens_starforge_z_{i}" for i in range(64)] +
               [f"log_temp_starforge_z_{i}" for i in range(64)])
y_col_names = [
    "log_wise_1_raw", "log_irac_1_raw", "log_irac_2_raw", "log_wise_2_raw",
    "log_irac_3_raw", "log_irac_4_raw", "log_msx_1_raw", "log_wise_3_raw",
    "log_msx_2_raw", "log_msx_3_raw", "log_msx_4_raw", "log_wise_4_raw",
    "log_mips_raw", "log_sofia_A_raw", "log_sofia_B_raw", "log_pacs_1_raw",
    "log_sofia_C_raw", "log_pacs_2_raw", "log_sofia_D_raw", "log_pacs_3_raw",
    "log_sofia_E_raw", "log_spire_1_raw", "log_spire_2_raw",
    "log_alma_10_c43_8_raw", "log_alma_9_c43_8_raw", "log_spire_3_raw",
    "log_alma_8_c43_8_raw", "log_laboca_raw", "log_alma_7_c43_8_raw",
    "log_bolocam_raw", "log_alma_6_c43_8_raw",
]
x_dim, y_dim = len(x_col_names), len(y_col_names)
test_size, val_size, split_seed = 40960, 32768, 42
model = dict(x_dim=x_dim, y_dim=y_dim, width=512, condition_width=256, blocks=6, dropout=0.0)

device = "cuda"
weight_seed, train_seed = 1337, 666
batch_size, steps_per_epoch, epochs = 2048, 2048, 150
learning_rate, weight_decay, gradient_clip = 2e-4, 0.0, 1.0
warmup_epochs, min_learning_rate = 5, 1e-6
reconstruction_beta = 1000.0
hutchinson_samples = 1
early_stopping_patience, best_min_delta = 25, 1e-4
eval_queries, posterior_samples, sample_batch_size = 200, 4096, 4096
credible_levels = (0.5, 0.68, 0.9, 0.95)

