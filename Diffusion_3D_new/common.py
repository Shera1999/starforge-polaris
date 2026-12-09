"""Small helpers shared by all stages: config loading, device, LR schedule, EMA, fixed-seed patch validation loss."""
import importlib.util

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from spatial_data import sample_patches


def load_config(path: str):
    spec = importlib.util.spec_from_file_location("config", path)
    config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config)
    return config


def resolve_device(device: str) -> str:
    """Fall back to CPU if a config requests "cuda" on a machine without one."""
    if device.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return device


def build_scheduler(optimizer, cfg):
    sched_cfg = cfg.lr_scheduler
    if sched_cfg["name"] != "SequentialLR":
        raise NotImplementedError(f"Unsupported scheduler {sched_cfg['name']}")
    schedulers = []
    for name, settings in zip(sched_cfg["schedulers"], sched_cfg["settings"]):
        if name == "LinearLR":
            schedulers.append(LinearLR(optimizer, **settings))
        elif name == "CosineAnnealingLR":
            schedulers.append(CosineAnnealingLR(optimizer, **settings))
        else:
            raise NotImplementedError(f"Unsupported sub-scheduler {name}")
    return SequentialLR(optimizer, schedulers=schedulers, milestones=sched_cfg["milestones"])


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    ema_params = dict(ema_model.named_parameters())
    for name, param in model.named_parameters():
        ema_params[name].mul_(decay).add_(param, alpha=1 - decay)
    ema_buffers = dict(ema_model.named_buffers())
    for name, buf in model.named_buffers():
        ema_buffers[name].copy_(buf)


@torch.no_grad()
def evaluate_patch_loss(model, loss_fn, x_grids, y_grids, val_idx, patch_size, n_val_patches, device, seed=0,
                        chunk_patches=64):
    """Loss on the same val patches with the same diffusion noise every epoch (fixed seed)."""
    model.eval()
    total, n = 0.0, 0
    chunk_patches = max(1, min(chunk_patches, 16384 // (patch_size * patch_size)))   # <= 16k sightlines per call
    with torch.random.fork_rng(devices=[] if device == "cpu" else [torch.device(device).index or 0]):
        torch.manual_seed(seed)
        for start in range(0, n_val_patches, chunk_patches):
            b = min(chunk_patches, n_val_patches - start)
            x_patch, y_patch = sample_patches(x_grids, y_grids, b, patch_size, val_idx)
            x_flat = x_patch.reshape(-1, x_patch.shape[-1]).to(device)
            y_flat = y_patch.reshape(-1, y_patch.shape[-1]).to(device)
            total += loss_fn(model, x_flat, y_flat, (patch_size, patch_size)).item() * b
            n += b
    return total / n
