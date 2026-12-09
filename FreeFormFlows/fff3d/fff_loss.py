"""Free-form flow loss for whole patches (Draxler et al. 2024), plus optional energy scores.

One training example is a whole patch (H x W sightlines x 128 values, D = H*W*128 dimensions; H = W = 1 for
independent sightlines). With z = f(x; y), x_hat = g(z; y):

  NLL surrogate  = [ |z|^2 / 2  -  v^T J_f(x) . stopgrad(J_g(z) v) ] / D     (Hutchinson, one probe v per patch,
                                                                              |v|^2 = D; gradient of -log|det J_f|)
  reconstruction = mean (x - x_hat)^2
  loss = NLL + beta * reconstruction  [+ es_weight * ES(samples) + tot_weight * ES(totals of samples)]

The samples for the energy scores are g(z'; y) with fresh z' ~ N(0, I) (one decoder call each, differentiable).
Energy scores are computed in model-scaled target units x (for the residual model x = mu + r_std * r), per sightline
over the 128 values, divided by sqrt(128) (reads like an RMSE), as in Diffusion_3D_new stage 4. Both energy scores
are proper scoring rules.
"""
import math

import paths  # noqa: F401
import torch
from torch.autograd import forward_ad, grad


def energy_score(samples, x):
    """samples (m, n, d), x (n, d) -> mean over n of the unbiased m-sample energy score / sqrt(d)."""
    m, d = samples.shape[0], samples.shape[-1]
    term1 = (samples - x[None]).norm(dim=-1).mean(0)
    pair = (samples[:, None] - samples[None]).norm(dim=-1)
    term2 = pair.sum((0, 1)) / (m * (m - 1))
    return ((term1 - 0.5 * term2) / math.sqrt(d)).mean()


class FFFLoss:
    """target_to_x(t, y) maps the model's target (x itself, or the residual r) to model-scaled x for the energy
    scores; totals (optional) is a residual-stage TotalsTerm (its .scaled maps x to totals in units of tot_scale)."""

    def __init__(self, beta, es_weight=0.0, es_m=4, es_max_pixels=4096, tot_weight=0.0, totals=None,
                 target_to_x=None, fff_weight=1.0):
        """fff_weight = 0: no flow terms at all -- the decoder alone is a generator trained only with the energy
        scores (engression); the encoder is then unused."""
        self.fff_weight = fff_weight
        self.beta, self.es_weight, self.es_m, self.es_max_pixels = beta, es_weight, es_m, es_max_pixels
        self.tot_weight, self.totals = tot_weight, totals
        self.target_to_x = target_to_x or (lambda t, y: t)
        self.last = {}

    def fff_terms(self, model, x, y, patch_hw):
        ppp = patch_hw[0] * patch_hw[1]
        n, d = x.shape
        b = n // ppp
        x = x.detach().requires_grad_(True)
        z = model.encode(x, y, patch_hw)
        v = torch.randn_like(z)
        vp = v.view(b, ppp * d)
        v = (vp * (math.sqrt(ppp * d) / vp.norm(dim=1, keepdim=True))).view(n, d)
        with forward_ad.dual_level():
            x_hat, jvp = forward_ad.unpack_dual(model.decode(forward_ad.make_dual(z, v), y, patch_hw))
        vjp, = grad(z, x, v, create_graph=True)
        surrogate = (vjp * jvp.detach()).view(b, -1).sum(1)
        nll = (0.5 * z.square().view(b, -1).sum(1) - surrogate) / (ppp * d)
        rec = (x - x_hat).square().mean()
        return nll.mean(), rec, z

    def energy_terms(self, model, t, y, patch_hw):
        ppp = patch_hw[0] * patch_hw[1]
        k = max(1, self.es_max_pixels // ppp) * ppp
        t, y = t[:k], y[:k]
        z = torch.randn(self.es_m, *t.shape, device=t.device)
        samples = torch.stack([model.decode(z[i], y, patch_hw) for i in range(self.es_m)])
        xs, xt = self.target_to_x(samples, y), self.target_to_x(t, y)
        es = energy_score(xs, xt)
        tot = torch.zeros((), device=t.device)
        if self.totals is not None and self.tot_weight > 0:
            tot = energy_score(self.totals.scaled(xs), self.totals.scaled(xt)) * math.sqrt(2)
        return es, tot

    def __call__(self, model, t, y, patch_hw):
        if self.fff_weight > 0:
            nll, rec, z = self.fff_terms(model, t, y, patch_hw)
            loss = self.fff_weight * (nll + self.beta * rec)
        else:
            nll = rec = loss = torch.zeros((), device=t.device)
            z = torch.zeros(1, device=t.device)
        es = tot = torch.zeros((), device=t.device)
        if self.es_weight > 0 or self.tot_weight > 0:
            es, tot = self.energy_terms(model, t, y, patch_hw)
            loss = loss + self.es_weight * es + self.tot_weight * tot
        self.last = {"nll": nll.item(), "rec": rec.item(), "z_rms": z.detach().square().mean().sqrt().item(),
                     "es": es.item(), "tot": tot.item()}
        return loss
