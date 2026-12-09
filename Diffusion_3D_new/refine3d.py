"""Depth-aware 3D refinement block, grafted onto the output of the per-sightline (+ 2D spatial) networks.

The base network predicts, for every sightline of a patch, a profile of 64 densities + 64 temperatures (model-scaled
units). Stacked over the patch these form a real cube (2 quantities, 64 depth cells, H, W). This block looks at that
cube with 3D convolutions -- every voxel sees its neighbours on the sky AND in front of / behind it -- and adds a
correction:
    cube' = cube + Refine3D(cube, observations, depth position)
Inputs per voxel: the 2 predicted values, a small embedding of the pixel's 38 observed bands (the same for all depths
of that sightline), and a depth-position code (cell 0 = nearest the observer; depth is not equivalent to the sky axes:
the box faces are better constrained and the observations carry front/back information).
Residual blocks of two dilated 3x3x3 convolutions (dilations e.g. 1, 2, 4, 8 -> reach +-30 voxels along every axis),
GroupNorm + SiLU. The output convolution is zero-initialised, so at the start the model is exactly the base network.
"""
import math

import torch
import torch.nn as nn


class Block3D(nn.Module):
    def __init__(self, ch, dilation):
        super().__init__()
        self.n1, self.n2 = nn.GroupNorm(8, ch), nn.GroupNorm(8, ch)
        self.c1 = nn.Conv3d(ch, ch, 3, padding=dilation, dilation=dilation, padding_mode="replicate")
        self.c2 = nn.Conv3d(ch, ch, 3, padding=dilation, dilation=dilation, padding_mode="replicate")
        self.act = nn.SiLU()

    def forward(self, h):
        return h + self.c2(self.act(self.n2(self.c1(self.act(self.n1(h))))))


class Refine3D(nn.Module):
    def __init__(self, y_dim, n_depth=64, n_q=2, channels=64, dilations=(1, 2, 4, 8), y_emb=16, n_freq=4):
        super().__init__()
        self.n_depth, self.n_q = n_depth, n_q
        k = torch.arange(n_depth, dtype=torch.float32)
        f = [torch.sin(math.pi * k * 2 ** i / n_depth) for i in range(n_freq)] + \
            [torch.cos(math.pi * k * 2 ** i / n_depth) for i in range(n_freq)] + [k / (n_depth - 1)]
        self.register_buffer("depth_code", torch.stack(f)[None, :, :, None, None])     # (1, P, D, 1, 1)
        self.y_proj = nn.Linear(y_dim, y_emb)
        self.inp = nn.Conv3d(n_q + y_emb + self.depth_code.shape[1], channels, 3, padding=1, padding_mode="replicate")
        self.blocks = nn.ModuleList([Block3D(channels, d) for d in dilations])
        self.out_norm = nn.GroupNorm(8, channels)
        self.out = nn.Conv3d(channels, n_q, 3, padding=1, padding_mode="replicate")
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, y, patch_hw):
        """x: (B*H*W, n_q*n_depth) predicted profiles (raster order per patch), y: (B*H*W, y_dim) -> same shape as x."""
        h_, w_ = patch_hw
        b = x.shape[0] // (h_ * w_)
        cube = x.view(b, h_, w_, self.n_q, self.n_depth).permute(0, 3, 4, 1, 2)          # (B, Q, D, H, W)
        ye = self.y_proj(y).view(b, h_, w_, -1).permute(0, 3, 1, 2)[:, :, None]           # (B, E, 1, H, W)
        inp = torch.cat([cube, ye.expand(-1, -1, self.n_depth, -1, -1),
                         self.depth_code.expand(b, -1, -1, h_, w_)], 1)
        h = self.inp(inp)
        for blk in self.blocks:
            h = blk(h)
        d = self.out(torch.nn.functional.silu(self.out_norm(h)))                           # (B, Q, D, H, W)
        return x + d.permute(0, 3, 4, 1, 2).reshape(x.shape)


class Block3DFiLM(Block3D):
    """Block3D whose second normalisation is modulated by the noise level (scale/shift, zero-init -> plain Block3D)."""

    def __init__(self, ch, dilation, emb_dim):
        super().__init__(ch, dilation)
        self.film = nn.Linear(emb_dim, 2 * ch)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, h, emb):
        s, t = self.film(emb)[:, :, None, None, None].chunk(2, 1)
        z = self.c1(self.act(self.n1(h)))
        return h + self.c2(self.act(self.n2(z) * (1 + s) + t))


class Refine3DNoise(nn.Module):
    """Noise-aware 3D refinement of a denoiser's output D(x_noisy, sigma) for the residual diffusion (stage 2).
    Per-voxel cube inputs: the denoised residual (2), the preconditioned noisy input c_in*x (2), the regression mean
    mu (2, taken from y = [y_obs, mu]), an embedding of the 38 observed bands, the depth-position code; the noise level
    enters every block by FiLM. Zero-initialised output -> exactly the base denoiser at the start."""

    def __init__(self, y_dim, sigma_data, n_depth=64, n_q=2, channels=64, dilations=(1, 2, 4, 8), y_emb=16, n_freq=4,
                 n_mu=None, emb_dim=64):
        super().__init__()
        self.n_depth, self.n_q, self.sigma_data = n_depth, n_q, sigma_data
        self.n_mu = n_q * n_depth if n_mu is None else n_mu
        self.n_obs = y_dim - self.n_mu
        k = torch.arange(n_depth, dtype=torch.float32)
        f = [torch.sin(math.pi * k * 2 ** i / n_depth) for i in range(n_freq)] + \
            [torch.cos(math.pi * k * 2 ** i / n_depth) for i in range(n_freq)] + [k / (n_depth - 1)]
        self.register_buffer("depth_code", torch.stack(f)[None, :, :, None, None])
        self.register_buffer("freqs", torch.exp(torch.linspace(0, math.log(100.0), emb_dim // 2)))
        self.noise_mlp = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.y_proj = nn.Linear(self.n_obs, y_emb)
        self.inp = nn.Conv3d(3 * n_q + y_emb + self.depth_code.shape[1], channels, 3, padding=1,
                             padding_mode="replicate")
        self.blocks = nn.ModuleList([Block3DFiLM(channels, d, emb_dim) for d in dilations])
        self.out_norm = nn.GroupNorm(8, channels)
        self.out = nn.Conv3d(channels, n_q, 3, padding=1, padding_mode="replicate")
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def _cube(self, v, b, h_, w_):
        return v.reshape(b, h_, w_, self.n_q, self.n_depth).permute(0, 3, 4, 1, 2)

    def forward(self, d, x_noisy, sigma, y, patch_hw):
        """d, x_noisy: (B*H*W, n_q*n_depth); sigma: (B*H*W,) (one value per patch); y: (B*H*W, n_obs + n_mu)."""
        h_, w_ = patch_hw
        b = d.shape[0] // (h_ * w_)
        sig = sigma.reshape(b, h_ * w_)[:, 0]
        c_in = (1.0 / torch.sqrt(sig ** 2 + self.sigma_data ** 2))[:, None]
        a = 0.25 * torch.log(sig)[:, None] * self.freqs[None]
        emb = self.noise_mlp(torch.cat([a.sin(), a.cos()], 1))
        ye = self.y_proj(y[:, :self.n_obs]).view(b, h_, w_, -1).permute(0, 3, 1, 2)[:, :, None]
        xn = self._cube(x_noisy, b, h_, w_) * c_in[:, :, None, None, None]
        inp = torch.cat([self._cube(d, b, h_, w_), xn, self._cube(y[:, self.n_obs:], b, h_, w_),
                         ye.expand(-1, -1, self.n_depth, -1, -1), self.depth_code.expand(b, -1, -1, h_, w_)], 1)
        hh = self.inp(inp)
        for blk in self.blocks:
            hh = blk(hh, emb)
        out = self.out(torch.nn.functional.silu(self.out_norm(hh)))
        return d + out.permute(0, 3, 4, 1, 2).reshape(d.shape)


class Denoiser3D(nn.Module):
    """Stage-2 denoiser = spatial EDM denoiser followed by the noise-aware 3D refinement; same call signature."""

    def __init__(self, den, refine):
        super().__init__()
        self.den, self.refine = den, refine

    def forward(self, x, sigma, y, patch_hw):
        sigma = sigma.reshape(-1)
        return self.refine(self.den(x, sigma, y, patch_hw), x, sigma, y, patch_hw)
