# Conditional Free-Form Flows for STARFORGE SLOS inference

This repository implements an end-to-end conditional Free-Form Flow (FFF) for the same inverse problem used by the neighboring `cINN_SCOOP` and `diffusion_3D` projects:

`31-band SED observations -> posterior over 64 density + 64 temperature layers`.

The encoder `f(x, y) -> z` and learned inverse `g(z, y) -> x` are unrestricted FiLM-conditioned residual MLPs. Training combines the FFF maximum-likelihood gradient surrogate with cycle reconstruction. The Jacobian trace uses an orthogonal Hutchinson estimator, one decoder JVP, and one encoder VJP. Posterior generation is a standard-normal draw followed by one decoder evaluation.

## Family-split POLARIS inference

For the 38-band POLARIS data, use the conditional location-scale FFF. Its encoder and decoder share an SED-dependent center and scale. Training adds a two-draw energy score in standardized profile coordinates. Early stopping uses the validation energy score (lower is better). The logged NLL column contains the FFF gradient surrogate.

```bash
python evaluate.py -c config_polaris_slos_affine.py
```

This loads the trained checkpoint from `output/fff_polaris_slos_affine_run02`. To retrain, run `python train.py -c config_polaris_slos_affine.py`. Set a fresh `output_dir` in a copy of the config to keep the delivered weights. The experiment uses a seeded subset of 524,288 training rows and 4,096 validation rows from the existing family-disjoint splits.

### Full-data run and inference

`config_polaris_slos_full.py` uses all 18,898,944 training sightlines. Each epoch shuffles their order and uses each sightline once. It selects a checkpoint on a fixed sample of 32,768 validation sightlines using the energy score. The test families are reserved for evaluation.

```bash
python train.py -c config_polaris_slos_full.py
python evaluate.py -c config_polaris_slos_full.py
```

At inference, one row contains the 38 logged Stokes I intensities, in the exact band order recorded in the checkpoint. The intensity unit before logging is MJy/sr. Each posterior draw is a **joint** profile with 64 log dust mass densities (density before logging in g/cm³), followed by 64 dust temperatures in kelvin. Layer 00 is nearest the observer. For a pandas DataFrame named `observations` containing one row with the dataset's logged intensity columns:

```python
import torch
from model import ConditionalFreeFormFlow
from scaling import StandardScaler
from utils import torch_load

saved = torch_load("output/fff_polaris_slos_full_run01/model_fff_best.pt", "cpu")
flow = ConditionalFreeFormFlow(**saved["model_settings"])
flow.load_state_dict(saved["model_state_dict"])
flow.eval()
values = observations.loc[:, saved["y_col_names"]].to_numpy()
y = StandardScaler.from_state_dict(saved["y_scaler"]).transform(values)
with torch.inference_mode():
    draws = flow.sample(torch.as_tensor(y, dtype=torch.float32), 512)
profiles = StandardScaler.from_state_dict(saved["x_scaler"]).inverse_transform(draws.numpy())
log_dust_density, temperature_K = profiles[:, :64], profiles[:, 64:]
```

### Spectral ratios and supervised center

The spectral experiment uses the same 38 logged intensities and 128 profile outputs. The model adds 37 standardized differences between adjacent logged intensities internally. Their scales come from training rows. A squared-error term on the decoder output at zero latent input supervises a central profile. Reported point estimates remain medians over posterior draws.

The following commands reproduce the first-seed trials and full-data refinement starting from the epoch-14 checkpoint. Each training command writes to the experiment directory configured in `config_polaris_slos_spectral.py`.

```bash
python train_spectral.py control ratios center ratios_center
python train_spectral.py control ratios ratios_center --seed 227
python refine_spectral.py output/fff_polaris_slos_spectral01/ratios_center_171.pt --max-passes 12
python refine_spectral.py output/fff_polaris_slos_spectral01/model_fff_best.pt --polish
```

To use the selected model, load `output/fff_polaris_slos_spectral01/model_fff_best.pt` in the inference example above. The checkpoint includes the settings, trained ratio scales, and original input/output scalers. The plots and CSVs for this experiment use 256 draws per sightline. The interval calibration file `model_fff_best_interval_levels.csv` gives four quantile probabilities for each of the 128 coordinates in checkpoint order. To reproduce the reported calibrated intervals, apply these probabilities to the corresponding coordinate's 256 draws for a single sightline. Keep the usual 0.50 quantile as the point estimate.

### Variable sky area at inference

The variable-area checkpoint accepts a square patch with 3, 5 or 9 pixels per side. All 38 logged intensity bands must use checkpoint order, with the target sightline at the middle pixel. Standardize every pixel using the saved per-band scaler. At a map boundary, fill off-map positions with the center spectrum as in training. Keep each patch within one map and viewing direction.

```python
import torch
from model import ConditionalFreeFormFlow
from scaling import StandardScaler
from utils import torch_load

state = torch_load("output/fff_polaris_slos_multiscale01/multiscale_center_variable_948.pt", "cpu")
flow = ConditionalFreeFormFlow(**state["model_settings"])
flow.load_state_dict(state["model_state_dict"])
flow.eval()
# log_intensities has shape (side, side, 38).
patch = StandardScaler.from_state_dict(state["y_scaler"]).transform(log_intensities)
draws = flow.sample(torch.as_tensor(patch, dtype=torch.float32), 256)
profiles = StandardScaler.from_state_dict(state["x_scaler"]).inverse_transform(draws.numpy())
```

The center spectrum is retained. Separate summaries of signed and absolute spectral differences describe the immediate neighbors and each available outer ring. Window indicators distinguish an unavailable ring from a uniform neighborhood. The output is the usual 128-component joint profile for the center pixel.

## Quick validation

```bash
python -m pytest -q
python make_toy_data.py
python train.py -c config_toy.py
python evaluate.py -c config_toy.py
```

## STARFORGE experiment

Review paths and GPU-sized hyperparameters in `config_starforge_slos.py`, then run:

```bash
python train.py -c config_starforge_slos.py
python evaluate.py -c config_starforge_slos.py
```

Resume an interrupted run with:

```bash
python train.py -c config_starforge_slos.py --resume output/fff_starforge_slos_run01/model_fff_last.pt
```

The split seed (`42`), test size (`40960`), selected 31 filters, target columns, and train-only z-score scaling match the existing STARFORGE diffusion setup. Evaluation uses 200 held-out queries and 4096 posterior samples, producing:

- `metrics.json` / `metrics.csv`: RMSE, range-normalized RMSE, MAE, bias, 68% width, empirical coverage, and rank-CvM calibration;
- `posterior_samples.npz`: samples, truths, and original held-out row indices for paired comparisons;
- point-estimate, residual, rank, and line-of-sight posterior-profile plots.

For a fair three-way comparison, use the same held-out row indices and report posterior quality alongside cost: parameter count, wall-clock training time, and samples/second. FFF sampling is one network call; EDM uses its configured 32 denoising steps; cINN uses its exact inverse.

## Architecture notes

- Standard-normal latent dimension equals target dimension (128).
- Both maps receive the standardized SED condition through a learned FiLM embedding.
- `reconstruction_beta=1000` is the primary FFF stability control. Monitor reconstruction error and `z_rms` (healthy latent scale is near one).
- Increase `hutchinson_samples` from 1 to 2–4 only if the likelihood estimate is too noisy; cost scales approximately linearly.
- Checkpoints contain model settings, both scalers, physical target bounds, column names, optimizer state, and validation metrics.

Method: Draxler et al., *Free-form Flows: Make Any Architecture a Normalizing Flow*, AISTATS 2024. The loss implementation follows the authors' public PyTorch reference estimator.


### Joint spatial FFF fine-tuning

`train_spatial_fff.py` starts from the single-pixel spectral checkpoint and freezes its weights. Both the encoder and decoder get spatial residual adapters after the input projection and after each of the two existing residual blocks. Each adapter has two replicate-padded 3×3 convolutions with dilation 1, 2 or 4 according to stage. The last projection in each adapter starts at zero. The loss treats one crop as a joint vector and normalizes the FFF term per pixel. Training adds a map energy score and a zero-latent center loss. Crops have sides of 16, 32, 48 or 64 pixels, with common rotations and flips of targets and intensities.

```bash
python train_spatial_fff.py --epochs 12 --steps 64
python evaluate_spatial_fff.py
```

The pilot writes into `output/fff_polaris_spatial_joint01`. The evaluator selects one map per family, using eight validation families for checkpoint selection, twelve other validation families for spread calibration, and sixteen test families for comparison. Its RMSE uses the posterior mean on every pixel. Coverage uses 256 randomly selected pixels per map and 128 joint draws. The lag-1 and lag-4 variogram diagnostics use standardized output coordinates and the raw draws.

For inference, load `best.pt` with `utils.torch_load`. Construct `SpatialFFF(state['backbone_settings'], state['channels'], state['dilations'])` and load `state['model_state_dict']`. Apply the stored y scaler to the map of logged intensities in checkpoint band order. Pass the resulting float32 tensor of shape (height, width, 38) to `sample_maps(map_tensor, draws)` on the model's device. Invert the stored x scaler on the final axis. Each draw contains a joint 128-coordinate profile at every pixel. To reproduce calibrated intervals, use 128 draws and scale deviations from each pixel and layer's ensemble mean by the corresponding spatial density or temperature factor in `calibration.json`.

### Resource-limited 9×9 adapter comparison

`compare_spatial_adapters.py` compares the frozen 9×9 variable-area FFF, the earlier joint-map FFF, and two fine-tuning arms initialized from the 9×9 checkpoint. Arm A uses 1×1 mixing independently at every pixel. Arm B uses 3×3 spatial mixing at dilations 1, 2 and 4. Hidden channel counts of 42 and 24 respectively give the two arms similar trainable parameter counts. Crops retain the true intensity halo around them, and map boundaries use the center spectrum for missing pixels. Model inputs remain intensity observations at inference.

The pilot is CPU-only. Use one allowed CPU ID in place of 105 on other hosts. Each arm and seed runs sequentially. The run directory is `output/fff_polaris_9x9_adapter_pilot01`.

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 nice -n 15 taskset -c 105 python -u compare_spatial_adapters.py
```

Checkpoint selection, model comparison, and fitting the interval scale use disjoint validation families. Evaluation uses 32 joint draws per map, common random numbers across models, posterior means on every pixel, and interval diagnostics on 256 sampled pixels per map. The lag-1 and lag-4 variogram scores use uncalibrated draws. For new-adapter checkpoints, construct `SpatialFFF(state['backbone_settings'], state['channels'], kernel=state['kernel'])`, load the saved weights and use `ring_features` on a band-standardized 64×64 map before drawing with `sample_maps`.
