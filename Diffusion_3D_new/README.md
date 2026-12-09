# Diffusion_3D_new

A clean four-stage pipeline that reconstructs 3D dust density and temperature cubes (64 cells along each line of
sight) from 38-band dust-emission maps. It is trained on the STARFORGE + POLARIS dataset
(`/scratch/sjafaritabar/starforge_polaris_dataset_v1`).

This is the shortened, from-scratch version of the model called `ResES3D_tot` in `../Diffusion_3D`; that
repository keeps the full research history.

| Stage | Script and config | What it trains | Starts from |
|---|---|---|---|
| 1 | `stage1_slos.py -c configs/slos.py` | SLoS: a per-sightline conditional EDM diffusion model (residual MLP with FiLM, 1024 wide, 8 blocks) | random init |
| 2 | `stage2_regression.py -c configs/regression.py` | the regression mean μ(y), trained with MSE (see below) | stage 1 |
| 3 | `stage3_residual.py -c configs/residual.py` | EDM diffusion of the residual r = (x − μ)/r_std (see below) | stage 2 |
| 4 | `stage3_residual.py -c configs/finetune.py` | stage 3 fine-tuned with energy scores (see below) | stage 3 |

**Stage 2 network:** the stage-1 network plus three new zero-initialised parts:
- 2D spatial layers with dilations 1, 2 and 4;
- a whole-map context block;
- a 3D depth block (`refine3d.Refine3D`).

**Stage 3 network:** the stage-2 network, conditioned on the observations and μ together, plus a noise-aware 3D
depth block (`refine3d.Refine3DNoise`).

**Stage 4 fine-tune:** adds two energy scores computed on generated samples, one on the full profiles and one on
the line-of-sight totals (column and mass-weighted temperature).

A posterior sample is x = μ(y) + r_std · r, with r drawn by the stage-3/4 diffusion model over the whole map at once.

## Running

- `./run_pipeline.sh` runs every stage in order. It skips any stage whose final checkpoint already exists, then
  evaluates the result.
- `evaluate.py RUN_DIR` samples a stage-3/4 model on the 16 comparison maps, using the same pixels as
  `reference/val16_selection.npz`.
- `compare_val16.py NAME=EVAL_DIR ...` compares models on accuracy, coverage, texture and line-of-sight totals.
- `physics_diagnostic.py EVAL_DIR` checks emission consistency (optically thin model) and shielding.
- `plot_val16_models.py` makes figures. It needs the per-pixel reference evaluation from `../Diffusion_3D`.

## Model selection

During training, checkpoints are selected on 64 validation maps. These come from families that do not appear among
the 16 comparison maps, so the comparison maps stay unseen until the final evaluation.

All settings live in `configs/`. `base.py` is shared, and each stage config adds only its own settings.
