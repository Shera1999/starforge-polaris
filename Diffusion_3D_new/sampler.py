"""Deterministic 2nd-order (Heun) ODE sampler for the EDM diffusion model.

Standard EDM sampler (Karras et al. 2022, Algorithm 1) with zero stochasticity
(S_churn=0): follows the probability-flow ODE along a Karras sigma schedule.
`sample_posterior` wraps this to mirror the calling convention of the cINN's
`model.sample_posterior(y, n_samples)` used in test_cinn.py, so eval code can
be reused with minimal changes.
"""
from typing import Optional

import numpy as np
import torch

from denoiser import EDMDenoiser
from scaling import Standardize


def karras_sigmas(num_steps: int, sigma_min: float, sigma_max: float, rho: float, device) -> torch.Tensor:
    steps = torch.arange(num_steps, dtype=torch.float64, device=device)
    t = (
        sigma_max ** (1 / rho)
        + steps / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
    ) ** rho
    return torch.cat([t, torch.zeros(1, dtype=torch.float64, device=device)])


@torch.no_grad()
def edm_sample(
    model: EDMDenoiser,
    y_cond: torch.Tensor,
    x_dim: int,
    num_steps: int = 32,
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
    rho: float = 7.0,
    generator: Optional[torch.Generator] = None,
    init_noise: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sample `y_cond.shape[0]` points (one per row of y_cond, already batched
    to the desired number of posterior samples with identical conditioning).

    `init_noise`, if given, is a unit-variance `(n, x_dim)` tensor used in
    place of `torch.randn(...)` for the initial noise (e.g. a spatially
    correlated field across a batch of neighbouring conditionings). Each
    row's reverse ODE only ever depends on its own `y_cond` row and its own
    initial noise, so this cannot change any row's marginal distribution --
    it only changes which combination of per-row samples get drawn together.
    """
    device = y_cond.device
    n = y_cond.shape[0]
    t_steps = karras_sigmas(num_steps, sigma_min, sigma_max, rho, device)

    if init_noise is None:
        x = torch.randn(n, x_dim, device=device, generator=generator, dtype=torch.float64) * t_steps[0]
    else:
        x = init_noise.to(device=device, dtype=torch.float64) * t_steps[0]

    for t_cur, t_next in zip(t_steps[:-1], t_steps[1:]):
        sigma_cur = t_cur.expand(n).float()
        denoised = model(x.float(), sigma_cur, y_cond).double()
        d_cur = (x - denoised) / t_cur

        x_next = x + (t_next - t_cur) * d_cur

        if t_next > 0:
            sigma_next = t_next.expand(n).float()
            denoised_next = model(x_next.float(), sigma_next, y_cond).double()
            d_next = (x_next - denoised_next) / t_next
            x_next = x + (t_next - t_cur) * 0.5 * (d_cur + d_next)

        x = x_next

    return x.float()


@torch.no_grad()
def sample_posterior(
    model: EDMDenoiser,
    y_query: np.ndarray,
    n_samples: int,
    x_scaler: Standardize,
    y_scaler: Standardize,
    device: str,
    num_steps: int = 32,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Draw `n_samples` posterior samples of x for a single conditioning `y_query`.

    `y_query` is a 1D array in *physical* (unscaled) units, matching the
    convention of `test_cinn.py`'s per-query call to `model.sample_posterior`.
    Returns an `(n_samples, x_dim)` array of x samples in physical units.
    """
    model.eval()
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)

    y_scaled = y_scaler.transform(y_query.reshape(1, -1)).astype(np.float32)
    y_batch = torch.as_tensor(y_scaled, device=device).repeat(n_samples, 1)

    x_dim = x_scaler.coeffs["mu"].shape[0]
    x_scaled = edm_sample(model, y_batch, x_dim, num_steps=num_steps, generator=generator)

    x_scaled_np = x_scaled.cpu().numpy().astype(np.float64)
    return x_scaler.inverse_transform(x_scaled_np)
