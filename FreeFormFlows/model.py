"""Conditional free-form flow with unrestricted residual MLP maps."""
from __future__ import annotations

import torch
from torch import nn
import math


class ResidualBlock(nn.Module):
    def __init__(self, width: int, cond_width: int, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.linear1 = nn.Linear(width, width)
        self.linear2 = nn.Linear(width, width)
        self.film = nn.Linear(cond_width, 2 * width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, value, condition):
        scale, shift = self.film(condition).chunk(2, -1)
        update = self.linear1(self.norm(value))
        update = torch.nn.functional.silu(update)
        update = update * (1 + scale) + shift
        return value + self.dropout(self.linear2(torch.nn.functional.silu(update)))


class ConditionalMap(nn.Module):
    def __init__(self, data_dim: int, condition_dim: int, condition_width: int,
                 width: int, blocks: int, dropout: float = 0.0,
                 residual_init: bool = False):
        super().__init__()
        self.condition = nn.Sequential(
            nn.Linear(condition_dim, condition_width), nn.SiLU(),
            nn.Linear(condition_width, condition_width), nn.SiLU(),
        )
        self.input = nn.Linear(data_dim, width)
        self.blocks = nn.ModuleList(
            ResidualBlock(width, condition_width, dropout) for _ in range(blocks)
        )
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, data_dim))
        self.skip = nn.Linear(data_dim, data_dim) if residual_init else None
        if self.skip is not None:
            nn.init.eye_(self.skip.weight)
            nn.init.zeros_(self.skip.bias)
            nn.init.zeros_(self.output[-1].weight)
            nn.init.zeros_(self.output[-1].bias)

    def forward(self, value, condition):
        c = self.condition(condition)
        h = self.input(value)
        for i, block in enumerate(self.blocks):
            h = block(h, c.select(-2, i) if condition.ndim == value.ndim + 1 else c)
        output = self.output(h)
        return output if self.skip is None else self.skip(value) + output


class SpectralResidualBlock(nn.Module):
    """Residual spectral convolution over wavelength-ordered observations."""
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.norm = nn.GroupNorm(1, channels)
        self.depthwise = nn.Conv1d(channels, channels, 3, padding=dilation,
                                   dilation=dilation, groups=channels)
        self.expand = nn.Conv1d(channels, 2 * channels, 1)
        self.project = nn.Conv1d(2 * channels, channels, 1)

    def forward(self, value):
        update = self.depthwise(self.norm(value))
        update = torch.nn.functional.silu(self.expand(update))
        return value + self.project(update)


class SpectralConditioner(nn.Module):
    """Encode intensities together with their physical wavelength positions."""
    def __init__(self, bands: int, channels: int, output_width: int,
                 wavelengths: list[float] | None = None):
        super().__init__()
        if wavelengths is None:
            wavelengths = list(range(1, bands + 1))
        if len(wavelengths) != bands:
            raise ValueError("band_wavelengths must match y_dim")
        log_wave = torch.log10(torch.tensor(wavelengths, dtype=torch.float32))
        log_wave = (log_wave - log_wave.mean()) / log_wave.std().clamp_min(1e-6)
        self.register_buffer("log_wavelength", log_wave.view(1, 1, bands))
        self.input = nn.Conv1d(2, channels, 1)
        self.position = nn.Parameter(torch.zeros(1, channels, bands))
        self.blocks = nn.ModuleList(
            SpectralResidualBlock(channels, dilation) for dilation in (1, 2, 4)
        )
        self.pool = nn.Sequential(
            nn.Linear(2 * channels, output_width), nn.SiLU(),
            nn.Linear(output_width, output_width), nn.SiLU(),
        )

    def forward(self, condition):
        wavelength = self.log_wavelength.expand(condition.shape[0], -1, -1)
        value = self.input(torch.cat((condition.unsqueeze(1), wavelength), dim=1))
        value = value + self.position
        for block in self.blocks:
            value = block(value)
        pooled = torch.cat((value.mean(-1), value.amax(-1)), dim=-1)
        return value, self.pool(pooled)


class ProfileResidualAttentionBlock(nn.Module):
    """Local dilated profile mixing plus global multi-head self-attention."""
    def __init__(self, channels: int, condition_width: int, dilation: int,
                 heads: int, dropout: float = 0.0, use_attention: bool = True):
        super().__init__()
        if channels % heads:
            raise ValueError("profile channels must be divisible by attention heads")
        self.heads = heads
        self.head_width = channels // heads
        self.use_attention = use_attention
        self.local_norm = nn.GroupNorm(1, channels)
        self.depthwise = nn.Conv1d(channels, channels, 3, padding=dilation,
                                   dilation=dilation, groups=channels)
        self.expand = nn.Conv1d(channels, 4 * channels, 1)
        self.project = nn.Conv1d(4 * channels, channels, 1)
        self.film = nn.Linear(condition_width, 2 * channels)
        if use_attention:
            self.attn_norm = nn.GroupNorm(1, channels)
            self.qkv = nn.Conv1d(channels, 3 * channels, 1)
            self.attn_out = nn.Conv1d(channels, channels, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, value, condition, condition_tokens=None):
        scale, shift = self.film(condition).chunk(2, dim=-1)
        update = self.depthwise(self.local_norm(value))
        update = update * (1 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        update = self.project(torch.nn.functional.silu(self.expand(update)))
        value = value + self.dropout(update)

        if not self.use_attention:
            return value
        batch, channels, length = value.shape
        q, k, v = self.qkv(self.attn_norm(value)).chunk(3, dim=1)
        q = q.reshape(batch, self.heads, self.head_width, length).transpose(-2, -1)
        k = k.reshape(batch, self.heads, self.head_width, length).transpose(-2, -1)
        v = v.reshape(batch, self.heads, self.head_width, length).transpose(-2, -1)
        weights = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) /
                                math.sqrt(self.head_width), dim=-1)
        attended = torch.matmul(weights, v).transpose(-2, -1).reshape(batch, channels, length)
        return value + self.dropout(self.attn_out(attended))


class ProfileCrossAttention(nn.Module):
    """Let each LOS cell query the wavelength-resolved SED representation."""
    def __init__(self, profile_channels: int, spectral_channels: int, heads: int,
                 dropout: float = 0.0):
        super().__init__()
        if profile_channels % heads:
            raise ValueError("profile channels must be divisible by attention heads")
        self.heads = heads
        self.head_width = profile_channels // heads
        self.profile_norm = nn.GroupNorm(1, profile_channels)
        self.query = nn.Conv1d(profile_channels, profile_channels, 1)
        self.key_value = nn.Conv1d(spectral_channels, 2 * profile_channels, 1)
        self.output = nn.Conv1d(profile_channels, profile_channels, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, profile, spectral_tokens):
        batch, channels, profile_length = profile.shape
        band_length = spectral_tokens.shape[-1]
        query = self.query(self.profile_norm(profile))
        key, value = self.key_value(spectral_tokens).chunk(2, dim=1)
        query = query.reshape(batch, self.heads, self.head_width,
                              profile_length).transpose(-2, -1)
        key = key.reshape(batch, self.heads, self.head_width,
                          band_length).transpose(-2, -1)
        value = value.reshape(batch, self.heads, self.head_width,
                              band_length).transpose(-2, -1)
        weights = torch.softmax(torch.matmul(query, key.transpose(-2, -1)) /
                                math.sqrt(self.head_width), dim=-1)
        attended = torch.matmul(weights, value).transpose(-2, -1)
        attended = attended.reshape(batch, channels, profile_length)
        return profile + self.dropout(self.output(attended))


class ConditionalProfileMap(nn.Module):
    """FFF map specialized for paired density/temperature LOS profiles."""
    def __init__(self, data_dim: int, condition_dim: int, profile_length: int,
                 channels: int, condition_width: int, blocks: int, heads: int,
                 dropout: float = 0.0, wavelengths: list[float] | None = None,
                 attention_every: int = 4, cross_attention: bool = False):
        super().__init__()
        if data_dim != 2 * profile_length:
            raise ValueError("profile map expects density and temperature profiles")
        self.profile_length = profile_length
        self.condition = SpectralConditioner(condition_dim, condition_width,
                                               condition_width, wavelengths)
        self.input = nn.Conv1d(2, channels, 3, padding=1)
        self.position = nn.Parameter(torch.zeros(1, channels, profile_length))
        dilations = (1, 2, 4, 8)
        self.blocks = nn.ModuleList(
            ProfileResidualAttentionBlock(channels, condition_width,
                                          dilations[index % len(dilations)],
                                          heads, dropout,
                                          use_attention=((index + 1) % attention_every == 0))
            for index in range(blocks)
        )
        self.cross_attention = cross_attention
        self.cross_blocks = nn.ModuleDict()
        if cross_attention:
            for index in range(blocks):
                if (index + 1) % attention_every == 0:
                    self.cross_blocks[str(index)] = ProfileCrossAttention(
                        channels, condition_width, heads, dropout)
        self.output_norm = nn.GroupNorm(1, channels)
        self.output = nn.Conv1d(channels, 2, 3, padding=1)
        # Standardized POLARIS profiles are already close to the base scale.
        # Starting as identity makes both FFF maps exact inverses initially.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, value, condition):
        profile = value.reshape(value.shape[0], 2, self.profile_length)
        hidden = self.input(profile) + self.position
        spectral_tokens, encoded_condition = self.condition(condition)
        for index, block in enumerate(self.blocks):
            hidden = block(hidden, encoded_condition)
            key = str(index)
            if key in self.cross_blocks:
                hidden = self.cross_blocks[key](hidden, spectral_tokens)
        update = self.output(torch.nn.functional.silu(self.output_norm(hidden)))
        return (profile + update).flatten(1)


class ConditionalFreeFormFlow(nn.Module):
    def __init__(self, x_dim: int, y_dim: int, width: int = 512,
                 condition_width: int = 256, blocks: int = 6, dropout: float = 0.0,
                 residual_init: bool = False, architecture: str = "mlp",
                 profile_length: int = 64, profile_channels: int = 192,
                 attention_heads: int = 8,
                 band_wavelengths: list[float] | None = None,
                 attention_every: int = 4, cross_attention: bool = False,
                 conditional_affine: bool = False, decoder_profile_channels: int = 0,
                 spectral_scales=None, ratio_scales=None, sky_context=False, multiscale_sky=False, aperture_gate=None, block_windows=None):
        super().__init__()
        self.block_windows = block_windows
        if block_windows is not None and (not multiscale_sky or architecture != "mlp" or
                len(block_windows) != blocks or any(w not in (3,5,9) for w in block_windows)):
            raise ValueError("supply one multiscale sky window (3, 5 or 9) per MLP block")
        self.multiscale_sky = multiscale_sky
        self.sky_context = sky_context
        self.y_dim = 9 * y_dim if sky_context else y_dim
        if (spectral_scales is None) != (ratio_scales is None):
            raise ValueError("both spectral and ratio scales are required")
        self.register_buffer("spectral_scales", None)
        self.register_buffer("ratio_scales", None)
        if spectral_scales is not None:
            if architecture != "mlp" or len(spectral_scales) != y_dim or len(ratio_scales) != y_dim - 1:
                raise ValueError("ratio conditioning requires ordered bands and matching scales")
            self.spectral_scales = torch.tensor(spectral_scales, dtype=torch.float32)
            self.ratio_scales = torch.tensor(ratio_scales, dtype=torch.float32)
            if not torch.all(self.ratio_scales > 0):
                raise ValueError("ratio scales must be positive")
            y_dim += len(ratio_scales)
        if multiscale_sky:
            y_dim = 7 * y_dim + 3
            self.y_dim = y_dim
        elif sky_context:
            y_dim *= 3
        if architecture == "mlp":
            kwargs = dict(data_dim=x_dim, condition_dim=y_dim,
                          condition_width=condition_width, width=width,
                          blocks=blocks, dropout=dropout,
                          residual_init=residual_init)
            map_class = ConditionalMap
        elif architecture == "profile_hybrid":
            kwargs = dict(data_dim=x_dim, condition_dim=y_dim,
                          profile_length=profile_length,
                          channels=profile_channels,
                          condition_width=condition_width, blocks=blocks,
                          heads=attention_heads, dropout=dropout,
                          wavelengths=band_wavelengths,
                          attention_every=attention_every,
                          cross_attention=cross_attention)
            map_class = ConditionalProfileMap
        else:
            raise ValueError(f"Unknown FFF architecture: {architecture}")
        self.encoder = map_class(**kwargs)
        self.decoder = map_class(**kwargs)
        self.profile_update = None
        if decoder_profile_channels:
            if x_dim != 2 * profile_length:
                raise ValueError("profile refinement requires two equal-length profiles")
            self.register_buffer("depth", torch.linspace(-1, 1, profile_length)[None, None])
            self.profile_update = nn.Sequential(
                nn.Conv1d(3, decoder_profile_channels, 5, padding=2), nn.SiLU(),
                nn.Conv1d(decoder_profile_channels, 2, 5, padding=2))
            nn.init.zeros_(self.profile_update[-1].weight)
            nn.init.zeros_(self.profile_update[-1].bias)
        self.x_dim = x_dim
        self.affine = None
        if conditional_affine:
            self.affine = nn.Sequential(nn.Linear(y_dim, condition_width), nn.SiLU(),
                                        nn.Linear(condition_width, condition_width), nn.SiLU(),
                                        nn.Linear(condition_width, 2 * x_dim))
            nn.init.zeros_(self.affine[-1].weight)
            nn.init.zeros_(self.affine[-1].bias)

        self.aperture_logits = None
        if aperture_gate is not None:
            if aperture_gate not in ("shared", "depth") or not (conditional_affine and multiscale_sky):
                raise ValueError("aperture gating requires a multiscale conditional affine model")
            if x_dim != 2 * profile_length:
                raise ValueError("aperture gating expects two profiles of equal length")
            positions = profile_length if aperture_gate == "depth" else 1
            self.aperture_logits = nn.Parameter(torch.zeros(positions, 3))

    def block_conditions(self, features):
        if self.block_windows is None:
            return features
        dim = (features.shape[-1] - 3) // 7
        parts = []
        for width in self.block_windows:
            count = (3, 5, 9).index(width) + 1
            end = (1 + 2 * count) * dim
            parts.append(torch.cat((features[..., :end], torch.zeros_like(features[..., end:-3]),
                                    features[..., -3:][..., :count],
                                    torch.zeros_like(features[..., -3:][..., count:])), dim=-1))
        return torch.stack(parts, dim=-2)

    def aperture_weights(self, flags):
        logits = 20 * self.aperture_logits
        return logits.masked_fill(flags.unsqueeze(-2) == 0, -torch.inf).softmax(-1)

    def _pixel_features(self, y):
        if self.spectral_scales is None:
            return y
        centered_logs = y * self.spectral_scales
        ratios = (centered_logs[..., 1:] - centered_logs[..., :-1]) / self.ratio_scales
        return torch.cat((y, ratios), dim=-1)

    def pack_sky_patch(self, patch):
        """Pack a band-standardized square sky patch into multiscale conditioning features."""
        width = patch.shape[-2]
        if width not in (3, 5, 9) or patch.shape[-3] != width:
            raise ValueError("expected a 3x3, 5x5 or 9x9 sky patch")
        radius = width // 2
        center = self._pixel_features(patch[..., radius, radius, :])
        axis = torch.arange(-radius, radius+1, device=patch.device).abs()
        distance = torch.maximum(axis[:, None], axis[None, :])
        parts = [center]
        for inner, outer in ((0,1),(1,2),(2,4)):
            if radius >= outer:
                ring = self._pixel_features(patch[..., (distance>inner) & (distance<=outer), :])
                contrast = ring - center.unsqueeze(-2)
                parts.extend((contrast.mean(-2), contrast.abs().mean(-2)))
            else:
                parts.extend((torch.zeros_like(center),torch.zeros_like(center)))
        flags = center.new_tensor([radius>=r for r in (1,2,4)]).expand(*center.shape[:-1],3)
        return torch.cat([*parts,flags],dim=-1)

    def condition_features(self, y):
        if self.multiscale_sky:
            return y
        if not self.sky_context:
            return self._pixel_features(y)
        pixels = y.reshape(*y.shape[:-1], 9, self.y_dim // 9)
        features = self._pixel_features(pixels)
        center = features[..., 0, :]
        contrast = features[..., 1:, :] - center.unsqueeze(-2)
        return torch.cat((center, contrast.mean(-2), contrast.abs().mean(-2)), dim=-1)

    def location_scale(self, y):
        if self.aperture_logits is None:
            affine = self.affine(y)
        else:
            dim = (y.shape[-1] - 3) // 7
            flags = y[..., -3:]
            masked_inputs = []
            for count in (1, 2, 3):
                end = (1 + 2 * count) * dim
                masked_inputs.append(torch.cat((y[..., :end], torch.zeros_like(y[..., end:-3]),
                                                flags[..., :count], torch.zeros_like(flags[..., count:])), -1))
            # Each candidate only sees pixels inside its own aperture.
            candidates = self.affine(torch.stack(masked_inputs, dim=-2))
            candidates = candidates.unflatten(-1, (4, self.x_dim // 2)).movedim(-3, -1)
            affine = (candidates * self.aperture_weights(flags).unsqueeze(-3)).sum(-1).flatten(-2)
        location, raw_scale = affine.chunk(2, dim=-1)
        return location, (3 * torch.tanh(raw_scale / 3)).exp()

    def encode(self, x, y):
        y = self.condition_features(y)
        if self.affine is not None:
            location, scale = self.location_scale(y)
            x = (x - location) / scale
        return self.encoder(x, self.block_conditions(y))

    def decode(self, z, y):
        y = self.condition_features(y)
        value = self.decoder(z, self.block_conditions(y))
        if self.profile_update is not None:
            profiles = value.reshape(len(value), 2, -1)
            inputs = torch.cat((profiles, self.depth.expand(len(value), -1, -1)), dim=1)
            value = value + self.profile_update(inputs).flatten(1)
        if self.affine is not None:
            location, scale = self.location_scale(y)
            value = value * scale + location
        return value

    @torch.no_grad()
    def sample(self, y, n_samples: int, generator=None):
        if self.multiscale_sky and y.ndim in (3, 4):
            y = self.pack_sky_patch(y)
        if y.ndim == 1:
            y = y[None]
        y = y.repeat_interleave(n_samples, dim=0)
        z = torch.randn(y.shape[0], self.x_dim, device=y.device,
                        dtype=y.dtype, generator=generator)
        return self.decode(z, y)

