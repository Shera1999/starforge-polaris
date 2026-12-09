"""Joint spatial FFF with a frozen two-block per-sightline spectral backbone."""
import math
import torch
from torch import nn
from model import ConditionalFreeFormFlow


class SpatialAdapter(nn.Module):
    def __init__(self, width, channels, dilation, kernel=3):
        super().__init__()
        self.reduce = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, channels))
        self.mix = nn.Sequential(nn.Conv2d(channels, channels, kernel, dilation=dilation,
                                           padding=dilation*(kernel//2), padding_mode='replicate'),
                                 nn.SiLU(),
                                 nn.Conv2d(channels, channels, kernel, dilation=dilation,
                                           padding=dilation*(kernel//2), padding_mode='replicate'))
        self.expand = nn.Linear(channels, width)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, h):
        grid = self.reduce(h).permute(0, 3, 1, 2)
        return h + self.expand(self.mix(grid).permute(0, 2, 3, 1))


class SpatialFFF(nn.Module):
    """FFF loss sees each H x W x D map as one vector; y is (B,H,W,bands)."""
    def __init__(self, settings, channels=24, dilations=(1,2,4), kernel=3, after_blocks=None):
        super().__init__()
        self.backbone = ConditionalFreeFormFlow(**settings)
        block_count = len(self.backbone.decoder.blocks)
        positions = tuple(range(block_count + 1)) if after_blocks is None else tuple(after_blocks)
        if len(positions) != len(dilations) or len(set(positions)) != len(positions) or any(
                pos < 0 or pos > block_count for pos in positions):
            raise ValueError("supply a distinct valid placement for each dilation (0 denotes input)")
        self.adapter_at = {pos: i for i,pos in enumerate(positions)}
        if (settings.get('architecture','mlp') != 'mlp' or (self.backbone.sky_context and not self.backbone.multiscale_sky) or
                self.backbone.affine is None):
            raise ValueError('requires a conditional affine per-pixel MLP and one dilation per stage')
        self.backbone.requires_grad_(False)
        def adapters():
            return nn.ModuleList(SpatialAdapter(settings['width'],channels,d,kernel) for d in dilations)
        self.encoder_adapters, self.decoder_adapters = adapters(), adapters()

    def _map(self, module, adapters, v, y):
        c = module.condition(y)
        h = module.input(v)
        if 0 in self.adapter_at:
            h = adapters[self.adapter_at[0]](h)
        for i,block in enumerate(module.blocks,1):
            h = block(h,c)
            if i in self.adapter_at:
                h = adapters[self.adapter_at[i]](h)
        result = module.output(h)
        return result if module.skip is None else result + module.skip(v)

    def encode(self,x,y):
        features = self.backbone.condition_features(y)
        loc,scale = self.backbone.location_scale(features)
        v = (x.reshape_as(loc)-loc)/scale
        return self._map(self.backbone.encoder,self.encoder_adapters,v,features).flatten(1)

    def decode(self,z,y):
        features = self.backbone.condition_features(y)
        loc,scale = self.backbone.location_scale(features)
        v = self._map(self.backbone.decoder,self.decoder_adapters,z.reshape_as(loc),features)
        return (v*scale + loc).flatten(1)

    @torch.no_grad()
    def sample_maps(self,y,draws,generator=None):
        """One standardized H x W x bands map -> draws x H x W x profile coordinates."""
        if y.ndim != 3:
            raise ValueError('pass one H x W x bands intensity map')
        z = torch.randn(draws, math.prod(y.shape[:2])*self.backbone.x_dim,
                        device=y.device,dtype=y.dtype,generator=generator)
        return self.decode(z,y.unsqueeze(0).expand(draws,-1,-1,-1)).reshape(draws,*y.shape[:2],-1)
