"""Improved all-band FFF for family-split STARFORGE/POLARIS dataset v1."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
dataset_root = Path("/scratch/sjafaritabar/starforge_polaris_dataset_v1")
data_splits = {
    "train": str(dataset_root / "data/train"),
    "val": str(dataset_root / "data/val"),
    "test": str(dataset_root / "data/test"),
}
cache_dir = "/scratch/sjafaritabar/fff_cache/polaris_slos_allbands_v1"
output_dir = str(ROOT / "output" / "fff_polaris_slos_improved_run01")

# POLARIS input density (dust mass density) and radiative-equilibrium dust
# temperature. Cell 00 is nearest the observer.
x_col_names = ([f"dens_dust_{k:02d}_log" for k in range(64)] +
               [f"temp_polaris_{k:02d}" for k in range(64)])

all_bands = [
    "wise_1", "spitzer_irac_1", "spitzer_irac_2", "wise_2",
    "spitzer_irac_3", "spitzer_irac_4", "msx_1", "wise_3_or_iras_12",
    "msx_2", "msx_3", "msx_4", "wise_4", "spitzer_mips_24", "iras_25",
    "sofia_hawc_plus_a", "iras_60", "sofia_hawc_plus_b", "akari_fis_65",
    "herschel_pacs_1", "sofia_hawc_plus_c", "akari_fis_90",
    "herschel_pacs_2_or_iras_100", "akari_fis_140", "sofia_hawc_plus_d",
    "herschel_pacs_3", "sofia_hawc_plus_e", "herschel_spire_1",
    "herschel_spire_2_or_alma_band_10_c43_8_or_planck_hfi_857ghz",
    "alma_band_9_c43_8", "herschel_spire_3", "planck_hfi_545ghz",
    "alma_band_8_c43_8", "planck_hfi_353ghz", "apex_laboca",
    "alma_band_7_c43_8", "cso_bolocam", "alma_band_6_c43_8",
    "planck_hfi_217ghz",
]
y_col_names = [f"{band}_I_log" for band in all_bands]
x_dim, y_dim = len(x_col_names), len(y_col_names)

# These limits select rows only within the already family-disjoint splits.
test_size, val_size, split_seed = 40960, 32768, 42
model = dict(x_dim=x_dim, y_dim=y_dim, width=768, condition_width=384,
             blocks=8, dropout=0.0, residual_init=True)

device = "cuda"
weight_seed, train_seed = 1337, 666
batch_size, steps_per_epoch, epochs = 2048, 4096, 180
learning_rate, weight_decay, gradient_clip = 1e-4, 1e-6, 1.0
warmup_epochs, min_learning_rate = 8, 1e-6
reconstruction_beta = 1000.0
# Two orthogonal probes reduce trace-estimator variance versus the old run.
hutchinson_samples = 2
early_stopping_patience, best_min_delta = 30, 1e-4

eval_queries, posterior_samples, sample_batch_size = 200, 4096, 4096
credible_levels = (0.5, 0.68, 0.9, 0.95)
