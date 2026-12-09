"""Conditional EDM denoiser for the 64-dim SLoS posterior.

The target `x` (32 log_dens_z_i + 32 log_temp_z_i) is a plain vector, not an
image, so the denoiser backbone is a residual MLP over `x`, FiLM-modulated by
an embedding of the noise level `sigma` and the 31-dim SED condition `y`. This
plays the same structural role as the cINN's `subnet_fc` coupling subnets
(fcl_internal_size=1024) plus its `FullyConnectedNetwork` conditioning net
(y_dim_features=256) -- see cINN_SCOOP/model.py:296 and feature_net.py:99.

Preconditioning follows Karras et al. 2022 ("Elucidating the Design Space of
Diffusion-Based Generative Models"), with `sigma_data = 1.0` because the
targets are z-score standardized (matches `scaling.Standardize`) before being
passed to the model.
"""
import math

import torch
import torch.nn as nn


class FourierFeatures(nn.Module):
    """Random Fourier feature embedding of a scalar (here, c_noise(sigma))."""

    def __init__(self, num_channels: int, scale: float = 16.0):
        super().__init__()
        self.register_buffer("freqs", torch.randn(num_channels // 2) * scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,) -> (B, num_channels)
        angles = 2 * math.pi * x[:, None] * self.freqs[None, :]
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class FiLMResidualBlock(nn.Module):
    """Linear -> FiLM(cond) -> activation -> Linear, with a residual add."""

    def __init__(self, width: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        self.film = nn.Linear(cond_dim, 2 * width)
        self.act = nn.SiLU()

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.film(cond).chunk(2, dim=-1)
        residual = h
        h = self.norm(h)
        h = self.act(self.fc1(h))
        h = h * (1 + scale) + shift
        h = self.fc2(h)
        return residual + h


class ConditionalDenoiserMLP(nn.Module):
    """F_theta(x, sigma, y): the raw network wrapped by EDM preconditioning."""

    def __init__(
        self,
        x_dim: int = 64,
        y_dim: int = 31,
        y_embed_dim: int = 256,
        noise_embed_dim: int = 128,
        hidden: int = 1024,
        n_blocks: int = 8,
    ):
        super().__init__()
        self.x_dim = x_dim

        # Condition embedding, mirrors cINN's FullyConnectedNetwork(y_dim_features=256).
        self.y_embed = nn.Sequential(
            nn.Linear(y_dim, y_embed_dim),
            nn.ReLU(),
            nn.Linear(y_embed_dim, y_embed_dim),
            nn.ReLU(),
            nn.Linear(y_embed_dim, y_embed_dim),
        )

        self.noise_fourier = FourierFeatures(noise_embed_dim)
        self.noise_embed = nn.Sequential(
            nn.Linear(noise_embed_dim, noise_embed_dim),
            nn.SiLU(),
            nn.Linear(noise_embed_dim, noise_embed_dim),
        )

        cond_dim = y_embed_dim + noise_embed_dim

        self.in_proj = nn.Linear(x_dim, hidden)
        self.blocks = nn.ModuleList(
            [FiLMResidualBlock(hidden, cond_dim) for _ in range(n_blocks)]
        )
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, x_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor, c_noise: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        y_emb = self.y_embed(y)
        n_emb = self.noise_embed(self.noise_fourier(c_noise))
        cond = torch.cat([y_emb, n_emb], dim=-1)

        h = self.in_proj(x)
        for block in self.blocks:
            h = block(h, cond)
        h = self.out_norm(h)
        return self.out_proj(h)


class EDMDenoiser(nn.Module):
    """Wraps `ConditionalDenoiserMLP` with Karras et al. EDM preconditioning."""

    def __init__(self, sigma_data: float = 1.0, arch: str = "mlp", **net_kwargs):
        """arch "mlp": ConditionalDenoiserMLP (default, all existing runs); "los_unet": the 1D line-of-sight U-Net
        (los_denoiser.py). `arch` is part of the config's denoiser_settings, so checkpoints rebuild the right one."""
        super().__init__()
        self.sigma_data = sigma_data
        if arch == "mlp":
            self.net = ConditionalDenoiserMLP(**net_kwargs)
        elif arch == "los_unet":
            from los_denoiser import ConditionalDenoiserLOSUNet
            self.net = ConditionalDenoiserLOSUNet(**net_kwargs)
        else:
            raise ValueError(f"unknown denoiser arch {arch!r}")

    def forward(self, x: torch.Tensor, sigma: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """D_theta(x; sigma, y) -- x is the *noisy* target, sigma per-sample noise level."""
        sigma = sigma.reshape(-1, 1)
        sigma_data = self.sigma_data

        c_skip = sigma_data ** 2 / (sigma ** 2 + sigma_data ** 2)
        c_out = sigma * sigma_data / torch.sqrt(sigma ** 2 + sigma_data ** 2)
        c_in = 1.0 / torch.sqrt(sigma ** 2 + sigma_data ** 2)
        c_noise = 0.25 * torch.log(sigma)

        F_x = self.net(c_in * x, c_noise.reshape(-1), y)
        return c_skip * x + c_out * F_x
