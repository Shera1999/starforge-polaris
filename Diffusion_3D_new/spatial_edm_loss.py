"""EDM training loss for `SpatialEDMDenoiser`.

Almost identical to `edm_loss.EDMLoss`, with one deliberate difference: the
noise level sigma is drawn *once per patch* and shared by every pixel in
that patch, not independently per pixel. This matters because at sampling
time (spatial_sampler.py's Heun loop) every pixel in a patch/cloud shares the
same sigma at each step -- that's structurally required for a joint reverse
diffusion process. Drawing sigma independently per pixel during training (as
a naive per-row copy of EDMLoss would) would train the SpatialMixBlock conv
layers on wildly heterogeneous per-pixel noise levels within a patch, a
feature distribution that never occurs at inference. `edm_loss.py` is
untouched; this is a standalone additive module.
"""
import torch

from denoiser import EDMDenoiser
from spatial_denoiser import SpatialEDMDenoiser


class SpatialEDMLoss:
    def __init__(self, p_mean: float = -1.2, p_std: float = 1.2, sigma_data: float = 1.0):
        self.p_mean = p_mean
        self.p_std = p_std
        self.sigma_data = sigma_data

    def __call__(self, model: SpatialEDMDenoiser, x: torch.Tensor, y: torch.Tensor, patch_hw) -> torch.Tensor:
        height, width = patch_hw
        pixels_per_patch = height * width
        n_pixels = x.shape[0]
        n_patches = n_pixels // pixels_per_patch
        device = x.device

        # One sigma per patch, shared by all its pixels (matches the sampler).
        log_sigma = torch.randn(n_patches, device=device) * self.p_std + self.p_mean
        sigma = log_sigma.exp().repeat_interleave(pixels_per_patch)

        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2

        noise = torch.randn_like(x) * sigma.reshape(-1, 1)
        x_noisy = x + noise

        d_theta = model(x_noisy, sigma, y, patch_hw)
        per_sample_mse = ((d_theta - x) ** 2).mean(dim=-1)
        return (weight * per_sample_mse).mean()


class SpatialCalibrationLoss:
    """SpatialEDMLoss + a diversity-preserving penalty, targeting the
    overconfidence diagnosed in the joint spatial model (see conversation):
    plain per-pixel MSE never penalizes the spatial-mix layers for making the
    denoiser's output less sensitive to a pixel's own noise realization (by
    leaning on the smoothed neighbour signal instead) -- which is exactly
    what shrinks posterior diversity/calibration at sampling time, even
    though it doesn't hurt the point estimate.

    Fix: use the *frozen pretrained per-pixel model* (already validated as
    well-calibrated) as a live reference. For two independent noise draws of
    the same (x, sigma, y), the per-pixel model's two outputs differ by some
    amount -- that's the amount of denoising uncertainty a calibrated model
    should express at that noise level. Penalize the spatial model only when
    its own two outputs differ by *less* than the reference (a one-sided
    hinge -- being at least as diverse as the reference is required, but the
    spatial model is free to be more diverse, e.g. from legitimately using
    more information, without penalty).
    """

    def __init__(self, reference_model: EDMDenoiser, p_mean: float = -1.2, p_std: float = 1.2,
                 sigma_data: float = 1.0, diversity_weight: float = 1.0):
        self.reference_model = reference_model
        self.p_mean = p_mean
        self.p_std = p_std
        self.sigma_data = sigma_data
        self.diversity_weight = diversity_weight
        self.last_denoise_loss = 0.0
        self.last_diversity_penalty = 0.0

    def __call__(self, model: SpatialEDMDenoiser, x: torch.Tensor, y: torch.Tensor, patch_hw) -> torch.Tensor:
        height, width = patch_hw
        pixels_per_patch = height * width
        n_pixels = x.shape[0]
        n_patches = n_pixels // pixels_per_patch
        device = x.device

        log_sigma = torch.randn(n_patches, device=device) * self.p_std + self.p_mean
        sigma = log_sigma.exp().repeat_interleave(pixels_per_patch)
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2

        noise_a = torch.randn_like(x) * sigma.reshape(-1, 1)
        noise_b = torch.randn_like(x) * sigma.reshape(-1, 1)
        x_noisy_a = x + noise_a
        x_noisy_b = x + noise_b

        d_a = model(x_noisy_a, sigma, y, patch_hw)
        per_sample_mse = ((d_a - x) ** 2).mean(dim=-1)
        denoise_loss = (weight * per_sample_mse).mean()

        d_b = model(x_noisy_b, sigma, y, patch_hw)
        with torch.no_grad():
            ref_a = self.reference_model(x_noisy_a, sigma, y)
            ref_b = self.reference_model(x_noisy_b, sigma, y)
        spatial_diversity = ((d_a - d_b) ** 2).mean(dim=-1)
        reference_diversity = ((ref_a - ref_b) ** 2).mean(dim=-1)
        diversity_penalty = (weight * (reference_diversity - spatial_diversity).clamp(min=0)).mean()

        self.last_denoise_loss = denoise_loss.item()
        self.last_diversity_penalty = diversity_penalty.item()
        return denoise_loss + self.diversity_weight * diversity_penalty


class SpatialEnergyScoreLoss:
    """SpatialEDMLoss + an energy score on real posterior samples: a proper scoring rule that directly judges the
    *spread* of the generated posteriors, not just the denoised mean.

    For every pixel, m posterior samples x_1..x_m of its whole profile are drawn with a short differentiable Heun
    sampler (from pure noise, the same algorithm as at evaluation, gradients through every step), and scored against
    the true profile x:
        ES = mean_i ||x_i - x|| - 1/2 * mean_{i != j} ||x_i - x_j||        (divided by sqrt(dim))
    The first term rewards samples close to the truth; the second rewards samples that are spread out. Its expected
    value is minimised only when the samples follow the true posterior: too narrow (overconfident) and too wide are
    both penalised. The denoising loss is kept as the main training signal; the energy score is added with es_weight.

    To keep memory and time small, the energy score is computed on at most es_max_pixels pixels per step (whole
    patches from the start of the batch), with es_m samples each and es_steps sampler steps; every model call is
    gradient-checkpointed (recomputed in the backward pass instead of stored)."""

    def __init__(self, p_mean: float = -1.2, p_std: float = 1.2, sigma_data: float = 1.0, es_weight: float = 1.0,
                 es_m: int = 4, es_steps: int = 10, es_max_pixels: int = 2048, sigma_min: float = 0.002,
                 sigma_max: float = 80.0, rho: float = 7.0, es_layers: bool = False, shielding=None,
                 phys_weight: float = 0.0):
        self.denoise = SpatialEDMLoss(p_mean, p_std, sigma_data)
        self.shielding, self.phys_weight = shielding, phys_weight     # ShieldingTerm (whole 64x64 maps only)
        self.last_phys_mismatch, self.last_true_mismatch = 0.0, 0.0
        self.es_layers = es_layers      # True: score whole depth layers as pictures (energy_score_layers)
        self.es_weight, self.es_m, self.es_steps, self.es_max_pixels = es_weight, es_m, es_steps, es_max_pixels
        self.sigma_min, self.sigma_max, self.rho = sigma_min, sigma_max, rho
        self.last_denoise_loss = 0.0
        self.last_energy_score = 0.0

    def sample(self, model, y, x_dim, patch_hw, grad=True):
        """m differentiable posterior draws for every pixel of y (whole patches): (m, n_pixels, x_dim)."""
        from torch.utils.checkpoint import checkpoint
        from sampler import karras_sigmas
        n = y.shape[0]
        t_steps = karras_sigmas(self.es_steps, self.sigma_min, self.sigma_max, self.rho, y.device).float()
        yy = y.repeat(self.es_m, 1)                     # m copies, each a separate set of whole patches
        x = torch.randn(self.es_m * n, x_dim, device=y.device) * t_steps[0]

        def call(xin, s):
            return model(xin, s.expand(xin.shape[0]), yy, patch_hw)
        f = (lambda xin, s: checkpoint(call, xin, s, use_reentrant=False)) if grad else call
        for t_cur, t_next in zip(t_steps[:-1], t_steps[1:]):
            d_cur = (x - f(x, t_cur)) / t_cur
            x_next = x + (t_next - t_cur) * d_cur
            if t_next > 0:
                d_next = (x_next - f(x_next, t_next)) / t_next
                x_next = x + (t_next - t_cur) * 0.5 * (d_cur + d_next)
            x = x_next
        return x.view(self.es_m, n, x_dim)

    def energy_score(self, samples, x):
        """Mean over pixels of the (unbiased, m-sample) energy score, divided by sqrt(dim) so it reads like an RMSE."""
        m, dim = samples.shape[0], samples.shape[-1]
        term1 = (samples - x[None]).norm(dim=-1).mean(0)
        pair = (samples[:, None] - samples[None]).norm(dim=-1)              # (m, m, n); zero on the diagonal
        term2 = pair.sum((0, 1)) / (m * (m - 1))
        return ((term1 - 0.5 * term2) / dim ** 0.5).mean()

    def es_subset(self, x, y, patch_hw):
        ppp = patch_hw[0] * patch_hw[1]
        k = max(1, self.es_max_pixels // ppp) * ppp
        return x[:k], y[:k]

    def energy_score_layers(self, samples, x, patch_hw):
        """Energy score of every depth layer as ONE picture: for each patch and each output column (density or
        temperature of one cell along the sightline) the vector of its values over all H*W pixels is scored jointly
        (sampled layer vs true layer), divided by sqrt(H*W); mean over patches and columns. Proper for the joint
        distribution of each layer, so it also judges the spatial structure of single samples, not only per-pixel
        values."""
        m, n, dim = samples.shape
        ppp = patch_hw[0] * patch_hw[1]
        s = samples.view(m, n // ppp, ppp, dim).permute(0, 1, 3, 2)          # (m, patches, columns, pixels)
        t = x.view(n // ppp, ppp, dim).permute(0, 2, 1)                      # (patches, columns, pixels)
        term1 = (s - t[None]).norm(dim=-1).mean(0)
        pair = (s[:, None] - s[None]).norm(dim=-1)
        term2 = pair.sum((0, 1)) / (m * (m - 1))
        return ((term1 - 0.5 * term2) / ppp ** 0.5).mean()

    def __call__(self, model, x, y, patch_hw):
        denoise_loss = self.denoise(model, x, y, patch_hw)
        if not torch.is_grad_enabled():                  # validation: plain denoising loss, comparable with F
            return denoise_loss
        xs, ys = self.es_subset(x, y, patch_hw)
        samples = self.sample(model, ys, x.shape[-1], patch_hw, grad=True)
        es = (self.energy_score_layers(samples, xs, patch_hw) if self.es_layers
              else self.energy_score(samples, xs))
        phys = 0.0
        if self.shielding is not None and self.phys_weight > 0 and tuple(patch_hw) == (64, 64):
            phys, ms, mt = self.shielding.penalty(samples, xs)
            self.last_phys_mismatch, self.last_true_mismatch = ms.item(), mt.item()
        self.last_denoise_loss, self.last_energy_score = denoise_loss.item(), es.item()
        return denoise_loss + self.es_weight * es + self.phys_weight * phys


def shielding_features_torch(cube):
    """Differentiable version of physics_diagnostic.shielding_features. cube: (B, 64, 64, 128) physical
    [log10 rho, T]; returns (B, 64, 64, 64, 8): sorted log10 columns to the 6 box faces, local log10 rho,
    min log10 column."""
    n = cube.shape[-1] // 2
    lr = cube[..., :n]
    rho = 10.0 ** lr
    cols = []
    for ax in (1, 2, 3):
        cols.append(torch.cumsum(rho, ax) - 0.5 * rho)
        cols.append(torch.flip(torch.cumsum(torch.flip(rho, (ax,)), ax), (ax,)) - 0.5 * rho)
    lc = torch.log10(torch.stack(cols, -1) + 1e-40)
    return torch.cat([torch.sort(lc, -1).values, lr[..., None], lc.min(-1, keepdim=True).values], -1)


class ShieldingTerm:
    """Physics term: excess violation of the shielding relation T = f(dust columns to the box faces, local density)
    by sampled whole-map cubes, relative to the true cube of the same map:
        penalty = relu( mean (T_sample - f(sample densities))^2  -  mean (T_true - f(true densities))^2 )   [K^2]
    f is the frozen surrogate from fit_shielding_surrogate.py. Only applied to whole 64x64 maps (the columns need the
    full map). Samples that are as self-consistent as real clouds are not penalised."""

    def __init__(self, surrogate_path, x_mu, x_sd, device):
        from fit_shielding_surrogate import ShieldingMLP
        ck = torch.load(surrogate_path, map_location=device)
        self.f = ShieldingMLP().to(device)
        self.f.load_state_dict(ck["state"])
        self.f.eval()
        for p in self.f.parameters():
            p.requires_grad_(False)
        self.fmu = torch.as_tensor(ck["fmu"], device=device, dtype=torch.float32)
        self.fsd = torch.as_tensor(ck["fsd"], device=device, dtype=torch.float32)
        self.tmu, self.tsd = ck["tmu"], ck["tsd"]
        self.x_mu = torch.as_tensor(x_mu, device=device, dtype=torch.float32)
        self.x_sd = torch.as_tensor(x_sd, device=device, dtype=torch.float32)

    def mismatch(self, x_scaled, side=64):
        """Mean squared shielding violation [K^2] per cube. x_scaled: (..., n_pixels, 128) model-space values of
        whole side x side maps."""
        x = x_scaled * self.x_sd + self.x_mu
        cube = x.reshape(-1, side, side, x.shape[-1])
        n = cube.shape[-1] // 2
        t_hat = self.f((shielding_features_torch(cube) - self.fmu) / self.fsd) * self.tsd + self.tmu
        return ((cube[..., n:] - t_hat) ** 2).mean((1, 2, 3))

    def penalty(self, samples, x_true, side=64):
        ms = self.mismatch(samples.reshape(-1, side * side, samples.shape[-1]), side).mean()
        with torch.no_grad():
            mt = self.mismatch(x_true.reshape(-1, side * side, x_true.shape[-1]), side).mean()
        return torch.relu(ms - mt), ms.detach(), mt
