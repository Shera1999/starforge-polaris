"""Heun sampler for `SpatialEDMDenoiser` -- same algorithm as `sampler.
edm_sample` (Karras et al. 2022, Algorithm 1), just threading `patch_hw`
through to the model call so its spatial-mix layers know how to reshape into
a grid. `sampler.py` is untouched; this is a standalone additive module.

Also supports Karras et al.'s *stochastic* sampler (their Algorithm 2, via
the s_churn/s_tmin/s_tmax/s_noise kwargs -- all default to the deterministic,
zero-stochasticity case, so existing callers are unaffected). This re-injects
calibrated noise mid-trajectory at each step in [s_tmin, s_tmax], which is
the standard EDM tool for counteracting under-diversity/error-accumulation in
the deterministic ODE sampler -- worth trying here since the joint spatial
model's posteriors were measured to be overconfident (too narrow) relative to
the original per-pixel model, even after fixing the sigma-per-patch training
bug (see conversation). This is a sampling-time-only change: no retraining,
applies directly to any existing checkpoint.
"""
import math
from typing import Optional

import numpy as np
import torch

from sampler import karras_sigmas
from scaling import Standardize
from spatial_denoiser import SpatialEDMDenoiser


@torch.no_grad()
def spatial_edm_sample(
    model: SpatialEDMDenoiser,
    y_cond: torch.Tensor,
    x_dim: int,
    patch_hw,
    num_steps: int = 32,
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
    rho: float = 7.0,
    generator: Optional[torch.Generator] = None,
    init_noise: Optional[torch.Tensor] = None,
    s_churn: float = 0.0,
    s_tmin: float = 0.0,
    s_tmax: float = float("inf"),
    s_noise: float = 1.0,
) -> torch.Tensor:
    """Jointly sample all `y_cond.shape[0]` pixels of one (or more concatenated)
    `patch_hw`-shaped patch(es) -- each Heun step denoises the whole grid at
    once, so the spatial-mix layers can couple neighbouring pixels at every
    step of the reverse ODE (unlike the sampling-time noise-correlation
    prototype, which only coupled the initial condition).

    s_churn=0 (default) reproduces the original deterministic sampler exactly.
    """
    device = y_cond.device
    n = y_cond.shape[0]
    t_steps = karras_sigmas(num_steps, sigma_min, sigma_max, rho, device)
    num_steps_total = len(t_steps) - 1
    gamma_max = min(s_churn / num_steps_total, math.sqrt(2) - 1) if s_churn > 0 else 0.0

    if init_noise is None:
        x = torch.randn(n, x_dim, device=device, generator=generator, dtype=torch.float64) * t_steps[0]
    else:
        x = init_noise.to(device=device, dtype=torch.float64) * t_steps[0]

    for t_cur, t_next in zip(t_steps[:-1], t_steps[1:]):
        t_cur_val = t_cur.item()
        gamma = gamma_max if (gamma_max > 0 and s_tmin <= t_cur_val <= s_tmax) else 0.0
        t_hat = t_cur * (1 + gamma)

        if gamma > 0:
            churn_noise = torch.randn(x.shape, device=device, generator=generator, dtype=torch.float64)
            x_hat = x + torch.sqrt(t_hat ** 2 - t_cur ** 2) * s_noise * churn_noise
        else:
            x_hat = x

        sigma_hat = t_hat.expand(n).float()
        denoised = model(x_hat.float(), sigma_hat, y_cond, patch_hw).double()
        d_cur = (x_hat - denoised) / t_hat

        x_next = x_hat + (t_next - t_hat) * d_cur

        if t_next > 0:
            sigma_next = t_next.expand(n).float()
            denoised_next = model(x_next.float(), sigma_next, y_cond, patch_hw).double()
            d_next = (x_next - denoised_next) / t_next
            x_next = x_hat + (t_next - t_hat) * 0.5 * (d_cur + d_next)

        x = x_next

    return x.float()


@torch.no_grad()
def sample_grid(
    model: SpatialEDMDenoiser,
    y_grid: np.ndarray,
    x_scaler: Standardize,
    y_scaler: Standardize,
    device: str,
    num_steps: int = 32,
    seed: Optional[int] = None,
    s_churn: float = 0.0,
    s_tmin: float = 0.0,
    s_tmax: float = float("inf"),
    s_noise: float = 1.0,
) -> np.ndarray:
    """One joint posterior draw for a full (H, W, y_dim) patch/cube. Returns
    an (H, W, x_dim) array in physical units."""
    model.eval()
    height, width = y_grid.shape[0], y_grid.shape[1]
    x_dim = x_scaler.coeffs["mu"].shape[0]

    generator = None
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)

    y_scaled = y_scaler.transform(y_grid.reshape(height * width, -1)).astype(np.float32)
    y_tensor = torch.as_tensor(y_scaled, device=device)

    x_scaled = spatial_edm_sample(model, y_tensor, x_dim, (height, width), num_steps=num_steps, generator=generator,
                                   s_churn=s_churn, s_tmin=s_tmin, s_tmax=s_tmax, s_noise=s_noise)
    x_phys = x_scaler.inverse_transform(x_scaled.cpu().numpy().astype(np.float64))
    return x_phys.reshape(height, width, x_dim)
