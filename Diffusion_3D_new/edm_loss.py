"""EDM training loss (Karras et al. 2022, Elucidating the Design Space of
Diffusion-Based Generative Models).

Noise levels are sampled log-normally, and the loss weight cancels the
sigma-dependence of the effective target, so `F_theta`'s raw regression
targets are all comparably scaled regardless of noise level.
"""
import torch

from denoiser import EDMDenoiser


class EDMLoss:
    def __init__(self, p_mean: float = -1.2, p_std: float = 1.2, sigma_data: float = 1.0):
        self.p_mean = p_mean
        self.p_std = p_std
        self.sigma_data = sigma_data

    def __call__(self, model: EDMDenoiser, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        device = x.device

        log_sigma = torch.randn(batch_size, device=device) * self.p_std + self.p_mean
        sigma = log_sigma.exp()

        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2

        noise = torch.randn_like(x) * sigma.reshape(-1, 1)
        x_noisy = x + noise

        d_theta = model(x_noisy, sigma, y)
        per_sample_mse = ((d_theta - x) ** 2).mean(dim=-1)
        return (weight * per_sample_mse).mean()
