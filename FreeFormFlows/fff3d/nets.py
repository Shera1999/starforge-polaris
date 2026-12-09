"""Free-form flow networks for whole maps.

FFFMap: v -> v + F(v; y) (+ optional 3D depth block), where F is the Diffusion_3D_new per-sightline residual MLP with
FiLM conditioning on y, optionally with 2D spatial layers (dilated convolutions over the sky) and a whole-map context
block between its residual blocks. The output projection (and the 3D block's output convolution) start at zero, so
every map starts as the identity. The noise-level input of the diffusion network is held at a constant (c_noise_const)
so that weights taken from a diffusion / regression network see the conditioning they were trained with.

FFFModel: encoder f(x; y) and decoder g(z; y), both FFFMaps of the same architecture. A posterior sample is
g(z; y) with z ~ N(0, I) (one network call). Inputs/outputs are (n_pixels, 128) rows of whole patches in raster order;
patch_hw gives the patch shape (1, 1 for independent sightlines).
"""
import paths  # noqa: F401
import torch
import torch.nn as nn

from refine3d import Refine3D
from spatial_denoiser import SpatialConditionalDenoiserMLP


class FFFMap(nn.Module):
    def __init__(self, x_dim, y_dim, hidden=1024, n_blocks=8, y_embed_dim=256, noise_embed_dim=128,
                 mix_after_blocks=(), mix_channels=128, mix_kernel_size=3, mix_dilations=None,
                 global_after_block=None, c_noise_const=0.0, refine3d=None):
        super().__init__()
        self.net = SpatialConditionalDenoiserMLP(
            x_dim=x_dim, y_dim=y_dim, y_embed_dim=y_embed_dim, noise_embed_dim=noise_embed_dim, hidden=hidden,
            n_blocks=n_blocks, mix_after_blocks=tuple(mix_after_blocks), mix_channels=mix_channels,
            mix_kernel_size=mix_kernel_size, mix_dilations=mix_dilations, global_after_block=global_after_block)
        self.c_noise_const = c_noise_const
        self.refine = Refine3D(y_dim, **refine3d) if refine3d else None

    def forward(self, v, y, patch_hw):
        c = torch.full((v.shape[0],), self.c_noise_const, device=v.device, dtype=v.dtype)
        out = v + self.net(v, c, y, patch_hw)
        if self.refine is not None:
            out = self.refine(out, y, patch_hw)
        return out


class FFFModel(nn.Module):
    """decoder_refine3d: 3D depth block settings for the decoder only (the encoder keeps map_settings' refine3d)."""

    def __init__(self, decoder_refine3d=None, **map_settings):
        super().__init__()
        self.settings = dict(map_settings, decoder_refine3d=decoder_refine3d)
        self.encoder = FFFMap(**map_settings)
        self.decoder = FFFMap(**dict(map_settings, refine3d=decoder_refine3d or map_settings.get("refine3d")))

    def encode(self, x, y, patch_hw):
        return self.encoder(x, y, patch_hw)

    def decode(self, z, y, patch_hw):
        return self.decoder(z, y, patch_hw)

    @torch.no_grad()
    def sample(self, y, patch_hw, n_samples=1, temperature=1.0, generator=None):
        """(n_samples, n_pixels, x_dim) draws for the patches in y (all pixels of a patch jointly)."""
        x_dim = self.settings["x_dim"]
        out = []
        for _ in range(n_samples):
            z = torch.randn(y.shape[0], x_dim, device=y.device, generator=generator) * temperature
            out.append(self.decode(z, y, patch_hw))
        return torch.stack(out)
