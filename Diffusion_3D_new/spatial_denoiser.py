"""Spatially-coupled EDM denoiser: prototype #5 for the SLoS spatial-
consistency problem (see conversation).

`SpatialConditionalDenoiserMLP` subclasses `denoiser.ConditionalDenoiserMLP`
and adds 2D-conv "spatial mixing" layers, interleaved between the existing
per-pixel FiLM residual blocks, that let a pixel's hidden state see its
neighbours' before the network finishes denoising it. Depth (z) stays a
channel dimension exactly as before -- only the (i, j) sightline grid gets
spatial coupling, since the per-pixel z-profile is already well modelled by
the trained SLoS network.

Because the class only *adds* new parameters (the `spatial_mix` layers) on
top of the exact same attribute names/shapes as `ConditionalDenoiserMLP`, a
pretrained per-pixel checkpoint's `net` state dict loads directly via
`load_state_dict(..., strict=False)`. The new conv layers are zero-initialized,
so at the moment of warm-start the network is an exact no-op graft: it
reproduces the pretrained per-pixel model's output bit-for-bit until the new
layers are trained.

A noise-dependent gate on each SpatialMixBlock's contribution (scaling it by
EDM's c_skip, low at high sigma / high at low sigma) was tried as a fix for
posterior overconfidence and made calibration *worse* (0.0644 -> 0.1029 mean
|calib err|, see conversation) -- c_out, which weights the network's raw
output into the final denoised value, actually peaks at high sigma and goes
to 0 at low sigma, so gating mixing off at high sigma suppressed it exactly
where it mattered most. Reverted; noted here so it isn't retried blindly.

Nothing in `denoiser.py` / `edm_loss.py` / `sampler.py` / `train_edm.py` is
modified -- this is a fully additive, standalone prototype.
"""
import torch
import torch.nn as nn

from denoiser import ConditionalDenoiserMLP


class SpatialMixBlock(nn.Module):
    """LayerNorm -> down-project -> Conv2d -> SiLU -> Conv2d -> up-project
    (zero-init) -> residual, applied over the (H, W) grid of a batch of
    patches at the hidden-state level.

    The down/up bottleneck (hidden=1024 -> mix_channels, back to hidden) keeps
    this "adapter"'s parameter count small relative to the 1024-wide backbone
    (a full-width 3x3 conv at hidden=1024 would add ~9.4M params per conv,
    more than doubling the whole model across a few insertion points) --
    appropriate for fine-tuning on a comparatively small number of clouds.
    Zero-init on the final up-projection means this block starts as an exact
    identity map, so warm-starting from the pretrained per-pixel checkpoint
    is a no-op until these layers are trained.
    """

    def __init__(self, hidden: int, mix_channels: int = 128, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.down = nn.Linear(hidden, mix_channels)
        padding = dilation * (kernel_size // 2)          # dilation > 1: same 3x3 cost, wider reach (multi-scale)
        self.conv1 = nn.Conv2d(mix_channels, mix_channels, kernel_size, padding=padding, dilation=dilation,
                               padding_mode="replicate")
        self.conv2 = nn.Conv2d(mix_channels, mix_channels, kernel_size, padding=padding, dilation=dilation,
                               padding_mode="replicate")
        self.up = nn.Linear(mix_channels, hidden)
        self.act = nn.SiLU()
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, h: torch.Tensor, height: int, width: int) -> torch.Tensor:
        # h: (B*height*width, hidden), rows ordered i-major/j-minor per patch.
        n_pixels, hidden = h.shape
        batch = n_pixels // (height * width)
        residual = h

        h = self.act(self.down(self.norm(h)))
        h_grid = h.view(batch, height, width, -1).permute(0, 3, 1, 2)  # (B, mix_channels, H, W)
        h_grid = self.act(self.conv1(h_grid))
        h_grid = self.act(self.conv2(h_grid))
        h = h_grid.permute(0, 2, 3, 1).reshape(n_pixels, -1)
        h = self.up(h)

        return residual + h


class GlobalContextBlock(nn.Module):
    """LayerNorm -> down-project -> mean over the whole patch/map -> MLP -> up-project (zero-init), added back to
    every pixel: a summary of the entire patch, so each sightline can see the large-scale structure of its cloud.
    Starts as the identity like SpatialMixBlock."""

    def __init__(self, hidden: int, mix_channels: int = 128):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.down = nn.Linear(hidden, mix_channels)
        self.mid = nn.Linear(mix_channels, mix_channels)
        self.up = nn.Linear(mix_channels, hidden)
        self.act = nn.SiLU()
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, h: torch.Tensor, height: int, width: int) -> torch.Tensor:
        n_pixels, hidden = h.shape
        batch = n_pixels // (height * width)
        g = self.act(self.down(self.norm(h))).view(batch, height * width, -1).mean(1)      # (B, mix_channels)
        g = self.up(self.act(self.mid(g)))                                                   # (B, hidden)
        return h + g.repeat_interleave(height * width, dim=0)


class SpatialConditionalDenoiserMLP(ConditionalDenoiserMLP):
    """`ConditionalDenoiserMLP` + spatial mixing across a patch of neighbouring
    sightlines, inserted after the given residual-block indices."""

    def __init__(self, *args, mix_after_blocks=(2, 4, 6), mix_channels: int = 128, mix_kernel_size: int = 3,
                 mix_dilations=None, global_after_block=None, **kwargs):
        """mix_dilations: one dilation per entry of mix_after_blocks (default all 1 = the original graft);
        global_after_block: block index after which a GlobalContextBlock is added (None = none)."""
        super().__init__(*args, **kwargs)
        hidden = self.in_proj.out_features
        blocks = list(mix_after_blocks)
        dil = list(mix_dilations) if mix_dilations is not None else [1] * len(blocks)
        # mix_kernel_size: one int for all spatial layers, or one per entry of mix_after_blocks
        ks = [mix_kernel_size] * len(blocks) if isinstance(mix_kernel_size, int) else list(mix_kernel_size)
        assert len(dil) == len(blocks) == len(ks), (blocks, dil, ks)
        self.mix_after_blocks = set(blocks)
        self.spatial_mix = nn.ModuleDict({
            str(i): SpatialMixBlock(hidden, mix_channels, k, d) for i, d, k in zip(blocks, dil, ks)
        })
        self.global_after_block = global_after_block
        if global_after_block is not None:
            self.global_ctx = GlobalContextBlock(hidden, mix_channels)

    def forward(self, x: torch.Tensor, c_noise: torch.Tensor, y: torch.Tensor, patch_hw) -> torch.Tensor:
        height, width = patch_hw
        y_emb = self.y_embed(y)
        n_emb = self.noise_embed(self.noise_fourier(c_noise))
        cond = torch.cat([y_emb, n_emb], dim=-1)

        h = self.in_proj(x)
        for i, block in enumerate(self.blocks):
            h = block(h, cond)
            if i in self.mix_after_blocks:
                h = self.spatial_mix[str(i)](h, height, width)
            if i == self.global_after_block:
                h = self.global_ctx(h, height, width)
        h = self.out_norm(h)
        return self.out_proj(h)


class SpatialEDMDenoiser(nn.Module):
    """EDM preconditioning wrapper around `SpatialConditionalDenoiserMLP`.

    Mirrors `denoiser.EDMDenoiser`'s preconditioning exactly (it's elementwise,
    so it doesn't care about spatial layout) -- only the raw-network call
    differs, needing `patch_hw` to know how to reshape into a grid for the
    spatial-mix layers.
    """

    def __init__(self, sigma_data: float = 1.0, mix_after_blocks=(2, 4, 6), mix_channels: int = 128,
                 mix_kernel_size: int = 3, mix_dilations=None, global_after_block=None, **mlp_kwargs):
        super().__init__()
        self.sigma_data = sigma_data
        self.net = SpatialConditionalDenoiserMLP(
            mix_after_blocks=mix_after_blocks, mix_channels=mix_channels, mix_kernel_size=mix_kernel_size,
            mix_dilations=mix_dilations, global_after_block=global_after_block, **mlp_kwargs
        )

    def forward(self, x: torch.Tensor, sigma: torch.Tensor, y: torch.Tensor, patch_hw) -> torch.Tensor:
        sigma = sigma.reshape(-1, 1)
        sigma_data = self.sigma_data

        c_skip = sigma_data ** 2 / (sigma ** 2 + sigma_data ** 2)
        c_out = sigma * sigma_data / torch.sqrt(sigma ** 2 + sigma_data ** 2)
        c_in = 1.0 / torch.sqrt(sigma ** 2 + sigma_data ** 2)
        c_noise = 0.25 * torch.log(sigma)

        F_x = self.net(c_in * x, c_noise.reshape(-1), y, patch_hw)
        return c_skip * x + c_out * F_x

    def load_pretrained_backbone(self, pretrained_net_state_dict: dict) -> None:
        """Warm-start every parameter shared with `ConditionalDenoiserMLP`
        (y_embed/noise_embed/blocks/out_proj/...). Only the new spatial_mix.*
        parameters are left at their zero-init default."""
        missing, unexpected = self.net.load_state_dict(pretrained_net_state_dict, strict=False)
        assert not unexpected, f"unexpected keys not present in pretrained checkpoint: {unexpected}"
        assert all(k.startswith(("spatial_mix.", "global_ctx.")) for k in missing), \
            f"missing keys beyond the new spatial_mix layers -- warm start is incomplete: {missing}"
