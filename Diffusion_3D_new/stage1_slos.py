"""Stage 1 of the Diffusion_3D_new pipeline: the per-sightline (SLoS) EDM diffusion model.
Usage: python stage1_slos.py -c configs/slos.py

(Originally: training script for the SLoS EDM diffusion model.)

Mirrors the cINN_SCOOP `train_cinn.py` conventions: config-file driven,
prints per-epoch progress (no wandb/tensorboard), saves the best-val-loss
checkpoint plus a final checkpoint, writes a loss-curve CSV/PNG, and copies
the config used into the output directory.
"""
import argparse
import copy
import csv
import os
import shutil
import sys
from time import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import build_scheduler, load_config, resolve_device, update_ema
from data import load_datasets, scale_to_tensor, spin2_index_pairs, y_noise_std_phys, y_noise_std_scaled
from denoiser import EDMDenoiser
from edm_loss import EDMLoss


@torch.no_grad()
def evaluate_val_loss(model, loss_fn, val_x, val_y, batch_size, device, seed: int = 0) -> float:
    """val_x/val_y are already scaled and resident on `device`."""
    model.eval()
    total_loss, total_n = 0.0, 0
    with torch.random.fork_rng(devices=[] if device == "cpu" else [torch.device(device).index or 0]):
        torch.manual_seed(seed)
        for i in range(0, val_x.shape[0], batch_size):
            x = val_x[i:i + batch_size]
            y = val_y[i:i + batch_size]
            loss = loss_fn(model, x, y)
            total_loss += loss.item() * x.shape[0]
            total_n += x.shape[0]
    return total_loss / total_n




def spin2_augment(x, y, x_pairs, y_pairs):
    """Random sky-frame rotation (any angle) and mirror, per sample, applied to scaled spin-2 pairs in place.

    A rotation of the image frame by alpha turns every orientation angle by the same amount, so each
    (cos 2psi, sin 2psi)-like pair -- the field orientation in x and (Q/I, U/I) in y, which share one
    handedness in this dataset -- rotates by 2 alpha. A mirror flips the sign of the second member.
    Sign-free columns (I, |B|, sin^2 gamma, density, ...) are unchanged.
    """
    n = x.shape[0]
    two_a = torch.rand(n, 1, device=x.device) * (2 * torch.pi)
    c, s = torch.cos(two_a), torch.sin(two_a)
    m = torch.where(torch.rand(n, 1, device=x.device) < 0.5, -1.0, 1.0)
    for t, pairs in ((x, x_pairs), (y, y_pairs)):
        if not pairs:
            continue
        i = torch.as_tensor([p[0] for p in pairs], device=x.device)
        j = torch.as_tensor([p[1] for p in pairs], device=x.device)
        a, b = t[:, i], t[:, j] * m
        t[:, i] = a * c - b * s
        t[:, j] = a * s + b * c
    return x, y


def los_reversal_permutation(col_names):
    """Column permutation that reverses every per-cell profile (cell k <-> cell n-1-k); other columns stay.

    Cells are recognised by a two-digit index, e.g. dens_dust_07_log, temp_polaris_07, cos2psi_B_07, B_tot_07_log.
    """
    import re
    pat = re.compile(r"^(.*_)(\d\d)(_log)?$")
    index = {c: i for i, c in enumerate(col_names)}
    groups = {}
    for c in col_names:
        m = pat.match(c)
        if m:
            groups.setdefault((m.group(1), m.group(3)), []).append(int(m.group(2)))
    perm = list(range(len(col_names)))
    for (pre, suf), ks in groups.items():
        n = max(ks) + 1
        if sorted(ks) != list(range(n)):
            raise ValueError(f"profile {pre}NN{suf or ''} does not have cells 0..{n - 1}")
        for k in ks:
            perm[index[f"{pre}{k:02d}{suf or ''}"]] = index[f"{pre}{n - 1 - k:02d}{suf or ''}"]
    return perm


def los_reverse(x, perm):
    """Reverse the line-of-sight profiles of a random half of the batch (the observation is unchanged).

    Valid for optically thin emission, where every cell's emission reaches the observer unattenuated and the
    observed Stokes I, Q, U are sums over cells that do not depend on their order. The reversed profile is the
    cloud mirrored front-to-back; mirroring leaves all targets used here (log rho, T, cos/sin 2psi, sin^2 gamma,
    |B|) unchanged cell by cell.
    """
    flip = torch.rand(x.shape[0], device=x.device) < 0.5
    x[flip] = x[flip][:, perm]
    return x


def plot_loss_curve(loss_log_path: str, out_path: str) -> None:
    epochs, train_losses, val_losses = [], [], []
    with open(loss_log_path) as f:
        for row in csv.DictReader(f):
            epochs.append(int(row["epoch"]))
            train_losses.append(float(row["train_loss"]))
            val_losses.append(float(row["val_loss"]))
    fig = plt.figure(figsize=(6, 4))
    plt.plot(epochs, train_losses, label="train")
    plt.plot(epochs, val_losses, label="val (EMA)")
    plt.yscale("log")
    plt.xlabel("epoch")
    plt.ylabel("EDM loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main(config_path: str):
    cfg = load_config(config_path)

    os.makedirs(cfg.output_dir, exist_ok=True)
    shutil.copy(config_path, os.path.join(cfg.output_dir, os.path.basename(config_path)))

    print("train_edm: building datasets...", flush=True)
    data = load_datasets(cfg)
    train_ds, val_ds = data["train_ds"], data["val_ds"]
    x_scaler, y_scaler, ts_bounds = data["x_scaler"], data["y_scaler"], data["ts_bounds"]
    print(f"train_edm: train={len(train_ds)}, val={len(val_ds)}", flush=True)

    device = resolve_device(cfg.device)

    # Scale once and keep the (small, fully in-memory) dataset resident on
    # `device`, so the hot training loop never touches numpy or the CPU-side
    # DataLoader/collate path -- just a GPU-side random-index gather per step.
    train_x_raw, train_y_raw = train_ds.tensors
    val_x_raw, val_y_raw = val_ds.tensors
    # cfg.data_on_gpu = False keeps the (large) training set in pinned CPU memory and moves one gathered
    # batch to the GPU per step, for datasets too big to sit on the GPU next to other jobs.
    on_gpu = getattr(cfg, "data_on_gpu", True)
    train_dev = device if on_gpu else "cpu"
    train_x = scale_to_tensor(x_scaler, train_x_raw.numpy(), train_dev)
    train_y = scale_to_tensor(y_scaler, train_y_raw.numpy(), train_dev)
    del train_ds, train_x_raw, train_y_raw, data
    if not on_gpu and device != "cpu":
        train_x, train_y = train_x.pin_memory(), train_y.pin_memory()
    val_x = scale_to_tensor(x_scaler, val_x_raw.numpy(), device)
    val_y = scale_to_tensor(y_scaler, val_y_raw.numpy(), device)
    n_train = train_x.shape[0]
    print(f"train_edm: training data on {train_dev} "
          f"({(train_x.numel() + train_y.numel()) * 4 / 2**30:.1f} GiB)", flush=True)

    augment = bool(getattr(cfg, "spin2_rotation_augment", False))
    x_pairs = spin2_index_pairs(cfg.x_col_names, getattr(cfg, "x_spin2_pairs", ()))
    y_pairs = spin2_index_pairs(cfg.y_col_names, getattr(cfg, "y_spin2_pairs", ()))
    if augment:
        print(f"train_edm: spin-2 rotation/mirror augmentation on {len(x_pairs)} x pairs, {len(y_pairs)} y pairs",
              flush=True)
    los_flip = bool(getattr(cfg, "los_reversal_augment", False))
    if los_flip:
        flip_perm = torch.as_tensor(los_reversal_permutation(cfg.x_col_names), device=device)
        n_moved = int((flip_perm != torch.arange(len(flip_perm), device=device)).sum())
        print(f"train_edm: line-of-sight reversal augmentation ({n_moved} of {len(flip_perm)} target columns move)",
              flush=True)

    # Observational noise on the condition y (cfg.y_noise_log10_std, physical log10 units; 0 = off):
    # a fresh draw for every training batch, one fixed draw for the validation set.
    noise_std = torch.as_tensor(y_noise_std_scaled(cfg, y_scaler), device=device)
    use_noise = bool((noise_std > 0).any())
    if use_noise:
        gen = torch.Generator(device=device).manual_seed(cfg.seed_ts_split + 1)
        val_y = val_y + torch.randn(val_y.shape, device=device, generator=gen) * noise_std
        ph = y_noise_std_phys(cfg)
        print(f"train_edm: y noise on, physical std {ph.min():g}-{ph.max():g} "
              f"(scaled std {noise_std.min().item():.4f}-{noise_std.max().item():.4f})", flush=True)

    # Optional faster arithmetic (off unless the config asks; all MLP runs so far are full fp32):
    # allow_tf32 -> TF32 matmuls/convolutions, amp_bf16 -> bf16 autocast of the forward pass.
    if getattr(cfg, "allow_tf32", False):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    amp = bool(getattr(cfg, "amp_bf16", False)) and device != "cpu"
    if amp:
        print("train_edm: bf16 autocast on", flush=True)

    torch.manual_seed(cfg.seed_weight_init)
    model = EDMDenoiser(sigma_data=cfg.sigma_data, **cfg.denoiser_settings).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"train_edm: model has {n_params:,} parameters", flush=True)

    # EMA of the weights (Karras et al. 2022 sample from the EMA model, not
    # the raw SGD trajectory -- it consistently improves sample quality).
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    loss_fn = EDMLoss(p_mean=cfg.p_mean, p_std=cfg.p_std, sigma_data=cfg.sigma_data)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.lr_init, betas=cfg.adam_betas, weight_decay=cfg.l2_weight_reg
    )
    scheduler = build_scheduler(optimizer, cfg)

    torch.manual_seed(cfg.seed_train)

    loss_log_path = os.path.join(cfg.output_dir, "losses.csv")
    with open(loss_log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "lr", "time_s"])

    best_val_loss = float("inf")
    epochs_since_improve = 0

    for epoch in range(cfg.n_epochs):
        t0 = time()
        model.train()
        running_loss, running_n = 0.0, 0

        for _ in range(cfg.n_its_per_epoch):
            idx = torch.randint(0, n_train, (cfg.batch_size,), device=train_dev)
            x = train_x[idx].to(device, non_blocking=True)
            y = train_y[idx].to(device, non_blocking=True)
            if augment:
                x, y = spin2_augment(x, y, x_pairs, y_pairs)
            if los_flip:
                x = los_reverse(x, flip_perm)
            if use_noise:
                y = y + torch.randn_like(y) * noise_std

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss = loss_fn(model, x, y)
            loss.float().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm)
            optimizer.step()
            update_ema(ema_model, model, cfg.ema_decay)

            running_loss += loss.item() * x.shape[0]
            running_n += x.shape[0]

        scheduler.step()
        train_loss = running_loss / running_n
        # Validation is scored under the EMA weights, since those are the
        # weights actually used for sampling/deployment.
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            val_loss = evaluate_val_loss(ema_model, loss_fn, val_x, val_y, cfg.batch_size, device)
        dt = time() - t0
        lr_now = optimizer.param_groups[0]["lr"]

        if cfg.verbose:
            print(
                f"epoch {epoch:4d}/{cfg.n_epochs} | train {train_loss:.4f} | "
                f"val {val_loss:.4f} | lr {lr_now:.2e} | {dt:.1f}s",
                flush=True,
            )

        with open(loss_log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, train_loss, val_loss, lr_now, dt])
        if cfg.plot_loss_curve:   # redrawn every epoch, so the curve can be followed during training
            plot_loss_curve(loss_log_path, os.path.join(cfg.output_dir, "losses.png"))

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema_model.state_dict(),
            "denoiser_settings": cfg.denoiser_settings,
            "sigma_data": cfg.sigma_data,
            "x_scaler": x_scaler.state_dict(),
            "y_scaler": y_scaler.state_dict(),
            "ts_bounds": ts_bounds,
            "x_col_names": cfg.x_col_names,
            "y_col_names": cfg.y_col_names,
            "y_noise_log10_std": float(getattr(cfg, "y_noise_log10_std", 0.0)),
            "y_noise_std": y_noise_std_phys(cfg),
            "epoch": epoch,
            "val_loss": val_loss,
        }

        if val_loss < best_val_loss - cfg.best_model_min_delta:
            best_val_loss = val_loss
            epochs_since_improve = 0
            torch.save(checkpoint, os.path.join(cfg.output_dir, "model_EDM.pt"))
        else:
            epochs_since_improve += 1

        torch.save(checkpoint, os.path.join(cfg.output_dir, "model_EDM_final.pt"))

        if epochs_since_improve >= cfg.early_stopping_patience:
            print(f"train_edm: early stopping at epoch {epoch} (best val_loss={best_val_loss:.4f})", flush=True)
            break

    if cfg.plot_loss_curve:
        plot_loss_curve(loss_log_path, os.path.join(cfg.output_dir, "losses.png"))

    print(f"train_edm: done. best val_loss={best_val_loss:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", default="configs/slos.py")
    args = parser.parse_args()
    main(args.config)
