"""FFF maximum-likelihood gradient surrogate (Draxler et al., AISTATS 2024)."""
from __future__ import annotations

import math
import torch
from torch.autograd import forward_ad, grad


def _orthogonal_hutchinson(reference: torch.Tensor, samples: int,
                           generator=None) -> torch.Tensor:
    batch, dim = reference.shape
    if not 1 <= samples <= dim:
        raise ValueError(f"hutchinson_samples must be in [1, {dim}]")
    random = torch.randn(batch, dim, samples, device=reference.device,
                         dtype=reference.dtype, generator=generator)
    return torch.linalg.qr(random, mode="reduced").Q * math.sqrt(dim)


def fff_loss(model, x: torch.Tensor, y: torch.Tensor, beta: float,
             hutchinson_samples: int = 1, generator=None,
             conditional_weight: float = 0.0,
             conditional_margin: float = 1.0) -> dict[str, torch.Tensor]:
    """Return scalar loss and diagnostics; Jacobians are only w.r.t. x/z."""
    x = x.requires_grad_(True)
    z = model.encode(x, y)
    vectors = _orthogonal_hutchinson(z, hutchinson_samples, generator)
    surrogate = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
    reconstruction = None
    for k in range(hutchinson_samples):
        v = vectors[..., k]
        # Decoder JVP g_z v (one forward-mode pass).
        with forward_ad.dual_level():
            dual_z = forward_ad.make_dual(z, v)
            dual_reconstruction = model.decode(dual_z, y)
            reconstruction, decoder_jvp = forward_ad.unpack_dual(dual_reconstruction)
        # Encoder VJP v^T f_x (one reverse-mode pass).
        encoder_vjp, = grad(z, x, v, create_graph=True, retain_graph=True)
        surrogate = surrogate + (encoder_vjp * decoder_jvp.detach()).sum(-1) / hutchinson_samples

    reconstruction_error = (x - reconstruction).square().sum(-1)
    latent_nll = 0.5 * z.square().sum(-1) + 0.5 * z.shape[-1] * math.log(2 * math.pi)
    nll_surrogate = latent_nll - surrogate
    conditional = torch.zeros((), device=x.device, dtype=x.dtype)
    if conditional_weight > 0 and len(y) > 1:
        # If the decoder ignores the SED, a shuffled condition reconstructs as
        # well as the correct one. Require wrong-condition reconstruction to be
        # worse by a margin, while the main cycle term improves the correct one.
        wrong_reconstruction = model.decode(z.detach(), torch.roll(y, 1, 0))
        wrong_error = (x.detach() - wrong_reconstruction).square().sum(-1)
        conditional = torch.relu(conditional_margin +
                                 reconstruction_error.detach() - wrong_error).mean()
    total = (nll_surrogate + beta * reconstruction_error +
             conditional_weight * conditional)
    return {"loss": total.mean(), "nll": nll_surrogate.mean(),
            "reconstruction": reconstruction_error.mean(),
            "conditional": conditional, "z_rms": z.square().mean().sqrt()}



def energy_score(model, x, y, generator=None):
    """Unbiased two-draw energy score per observation in standardized units."""
    noise = torch.randn(2 * len(x), x.shape[1], device=x.device, dtype=x.dtype,
                        generator=generator)
    a, b = model.decode(noise, y.repeat(2, 1)).chunk(2)
    return ((a - x).norm(dim=1) + (b - x).norm(dim=1) -
            (a - b).norm(dim=1)).mean() / (2 * math.sqrt(x.shape[1]))
