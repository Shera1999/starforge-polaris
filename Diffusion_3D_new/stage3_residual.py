"""Stages 3 and 4: spatial EDM diffusion model of the residual r = (x - mu(y)) / r_std around the frozen stage-2 mean.

  mu(y)   stage-2 regression, computed on WHOLE 64x64 maps (as at evaluation), frozen;
  r       x_scaled - mu, divided by its per-channel std on the training maps (r_std) -> unit-variance target;
  model   stage-2's 2D network (EMA weights), conditioned on [y, mu] (zero-initialised input columns for mu), followed
          by a zero-initialised noise-aware 3D depth block (refine3d.Refine3DNoise, noise level by FiLM).
Posterior sample: x = mu + r_std * r, r drawn with the spatial EDM sampler on the whole map.

Stage 3 (cfg.es_weight = 0): plain EDM denoising loss on random patches (dihedral augmentation).
Stage 4 (cfg.es_weight > 0, cfg.init_residual = stage-3 checkpoint): + energy score on m differentiable samples of the
profiles x (SpatialEnergyScoreLoss), + (cfg.tot_weight > 0) energy score on the samples' line-of-sight totals
[log10 column, mass-weighted T] in units cfg.tot_scale -- both proper scoring rules (accurate AND well spread).
Validation: EDM loss on whole val maps from families outside the 16 comparison maps (fixed patches and noise).

Usage: python stage3_residual.py -c configs/residual.py      (and -c configs/finetune.py)
"""
import argparse
import copy
import os
import shutil
from time import time

import numpy as np
import torch

from common import build_scheduler, evaluate_patch_loss, load_config, resolve_device, update_ema
from data import scale_to_tensor
from refine3d import Denoiser3D, Refine3DNoise
from spatial_data import dihedral_augment, load_starforge_maps, sample_patches
from spatial_edm_loss import SpatialEDMLoss, SpatialEnergyScoreLoss
from stage2_regression import augment_pairs, build_den, load_regressor, predict_maps, quantities, selection_maps

N = 64


def build_residual_model(settings, device):
    """settings: den_settings (stage 2) + n_mu + refine3d -> untrained model (2D network [+ 3D block])."""
    den = build_den(settings["den_settings"], device, extra_y=settings["n_mu"])
    if settings.get("refine3d"):
        y_dim = settings["den_settings"]["denoiser_settings"]["y_dim"] + settings["n_mu"]
        return Denoiser3D(den, Refine3DNoise(y_dim, settings["den_settings"]["sigma_data"], **settings["refine3d"])).to(device)
    return den


def init_from_regression(model, reg_state, n_mu):
    """Load stage-2's 2D network weights into the residual model; the new mu input columns start at zero."""
    st = dict(reg_state["ema_state_dict"])
    w = st["net.y_embed.0.weight"]
    st["net.y_embed.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], n_mu, device=w.device)], 1)
    den = model.den if isinstance(model, Denoiser3D) else model
    den.load_state_dict(st)


def load_residual_model(path, device):
    """Trained stage-3/4 checkpoint -> (model, regressor, x_scaler, y_scaler, r_std tensor)."""
    c = torch.load(path, map_location=device)
    model = build_residual_model(c["settings"], device)
    model.load_state_dict(c["ema_state_dict"])
    reg, xs, ys = load_regressor(c["mu_regression"], device)
    return model.eval(), reg, xs, ys, torch.as_tensor(c["r_std"], dtype=torch.float32)


class TotalsTerm:
    """Line-of-sight totals of model-scaled cubes (physical units).
    kind "dens_T": (..., 2) = [log10 column, mass-weighted T];
    kind "los_mean": (..., n_q) = the mean over the 64 cells of every quantity (e.g. the LOS-averaged B orientation,
    inclination and log|B|)."""

    def __init__(self, x_mu, x_sd, scale, device, kind="dens_T"):
        f = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float32, device=device)
        self.x_mu, self.x_sd, self.scale, self.kind = f(x_mu), f(x_sd), f(scale), kind

    def totals(self, x_scaled):
        x = x_scaled * self.x_sd + self.x_mu
        if self.kind == "los_mean":
            return x.unflatten(-1, (-1, N)).mean(-1)
        a = x[..., :N] * np.log(10)
        return torch.stack([torch.logsumexp(a, -1) / np.log(10), (torch.softmax(a, -1) * x[..., N:]).sum(-1)], -1)

    def scaled(self, x_scaled):
        return self.totals(x_scaled) / self.scale


class ResidualESLoss(SpatialEnergyScoreLoss):
    """Energy score (and totals energy score) for the residual model: samples r -> x = mu + r_std * r before
    scoring. y passed to the model = [y_scaled, mu_scaled]."""

    def __init__(self, r_std, n_y, totals=None, tot_weight=0.0, **kw):
        super().__init__(**kw)
        self.r_std, self.n_y, self.totals, self.tot_weight = r_std, n_y, totals, tot_weight
        self.last_tot_es = 0.0

    def __call__(self, model, r, y, patch_hw):
        denoise_loss = self.denoise(model, r, y, patch_hw)
        if not torch.is_grad_enabled():
            return denoise_loss
        rs, ys = self.es_subset(r, y, patch_hw)
        samples = self.sample(model, ys, r.shape[-1], patch_hw, grad=True)
        mu = ys[:, self.n_y:]
        xs_s, xs_t = mu[None] + samples * self.r_std, mu + rs * self.r_std
        es = self.energy_score(xs_s, xs_t)
        tot = 0.0
        if self.totals is not None and self.tot_weight > 0:
            # sqrt(2) undone so it reads as a distance in units of tot_scale
            tot = self.energy_score(self.totals.scaled(xs_s), self.totals.scaled(xs_t)) * 2 ** 0.5
            self.last_tot_es = tot.item()
        self.last_denoise_loss, self.last_energy_score = denoise_loss.item(), es.item()
        return denoise_loss + self.es_weight * es + self.tot_weight * tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    device = resolve_device(cfg.device)
    os.makedirs(cfg.output_dir, exist_ok=True)
    shutil.copy(a.config, os.path.join(cfg.output_dir, os.path.basename(a.config)))
    torch.manual_seed(cfg.seed_train)

    reg, xs, ys = load_regressor(cfg.mu_regression, device)
    for p in reg.parameters():
        p.requires_grad_(False)
    reg_state = torch.load(cfg.mu_regression, map_location=device)
    x_dim = len(cfg.x_col_names)
    settings = {"den_settings": reg_state["den_settings"], "n_mu": x_dim, "refine3d": getattr(cfg, "refine3d", None)}
    model = build_residual_model(settings, device)
    if cfg.init_residual:
        c = torch.load(cfg.init_residual, map_location=device)
        assert c["settings"] == settings and c["mu_regression"] == cfg.mu_regression, "different model / mu"
        model.load_state_dict(c["ema_state_dict"])
        print(f"residual: weights continued from {cfg.init_residual}", flush=True)
    else:
        init_from_regression(model, reg_state, settings["n_mu"])
        print(f"residual: 2D network from {cfg.mu_regression} (+ zero mu inputs); 3D block {settings['refine3d']} "
              f"zero-init", flush=True)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    print(f"residual: {sum(p.numel() for p in model.parameters()):,} parameters, all trained", flush=True)

    data, metas = {}, {}
    for split in ("train", "val"):
        t0 = time()
        xm, ym, meta = load_starforge_maps(cfg.starforge_root, split, cfg.x_col_names, cfg.y_col_names,
                                           cfg.data_temp_dir)
        xg = scale_to_tensor(xs, xm.reshape(-1, xm.shape[-1]), "cpu").reshape(xm.shape)
        yg = scale_to_tensor(ys, ym.reshape(-1, ym.shape[-1]), "cpu").reshape(ym.shape)
        mu = predict_maps(reg, yg, np.arange(yg.shape[0]), device, chunk=8)
        data[split] = (xg - mu, torch.cat([yg, mu], -1))
        metas[split] = meta
        del xg, yg, mu
        print(f"residual: {split}: {xm.shape[0]} maps, mu computed in {time() - t0:.0f}s", flush=True)
    r_std = data["train"][0].reshape(-1, x_dim)[::7].std(0)
    Q = quantities(cfg)
    print("residual: r_std " + ", ".join(f"{n} {r_std[sl].mean():.3f}" for n, _, sl in Q)
          + " (scaled units; x itself has std 1)", flush=True)
    x_pairs, y_pairs = augment_pairs(cfg, n_mu=x_dim)
    rt, yt = data["train"][0] / r_std, data["train"][1]
    rv, yv = data["val"][0] / r_std, data["val"][1]
    del data
    _, sel = selection_maps(cfg, metas["val"])
    sel = torch.as_tensor(sel)

    n_y = len(cfg.y_col_names)
    es_loss = getattr(cfg, "es_weight", 0.0) > 0
    if es_loss:
        totals = None
        if getattr(cfg, "tot_weight", 0.0) > 0:
            totals = TotalsTerm(xs.coeffs["mu"], xs.coeffs["w_inv"], cfg.tot_scale, device,
                                getattr(cfg, "totals_kind", "dens_T"))
        loss_fn = ResidualESLoss(r_std.to(device), n_y, totals, getattr(cfg, "tot_weight", 0.0),
                                 p_mean=cfg.p_mean, p_std=cfg.p_std, sigma_data=cfg.sigma_data, es_weight=cfg.es_weight,
                                 es_m=cfg.es_m, es_steps=cfg.es_steps, es_max_pixels=cfg.es_max_pixels,
                                 sigma_min=cfg.sigma_min, sigma_max=cfg.sigma_max, rho=cfg.rho)
        print(f"residual: + energy score (weight {cfg.es_weight}, {cfg.es_m} samples x {cfg.es_steps} steps, <= "
              f"{cfg.es_max_pixels} pixels)"
              + (f" + totals energy score (weight {cfg.tot_weight}, scale {cfg.tot_scale})" if totals else ""),
              flush=True)
    else:
        loss_fn = SpatialEDMLoss(p_mean=cfg.p_mean, p_std=cfg.p_std, sigma_data=cfg.sigma_data)
    if isinstance(model, Denoiser3D):     # the new 3D block learns faster than the pretrained 2D network
        params = [{"params": list(model.den.parameters())},
                  {"params": list(model.refine.parameters()), "lr": getattr(cfg, "lr_refine", cfg.lr_init)}]
    else:
        params = model.parameters()
    opt = torch.optim.Adam(params, lr=cfg.lr_init, betas=cfg.adam_betas, weight_decay=cfg.l2_weight_reg)
    sched = build_scheduler(opt, cfg)
    train_idx = torch.arange(rt.shape[0])
    log = open(os.path.join(cfg.output_dir, "losses.csv"), "w")
    log.write("epoch,train_loss,val_loss,lr,time_s\n")
    v0 = evaluate_patch_loss(ema, loss_fn, rv, yv, sel, N, len(sel), device)
    print(f"epoch   -1 (init) | val {v0:.4f}", flush=True)
    tot_kind = getattr(cfg, "totals_kind", "dens_T")
    tot_monitor = TotalsTerm(xs.coeffs["mu"], xs.coeffs["w_inv"], 1.0, device, tot_kind)
    best = float("inf")
    for ep in range(cfg.n_epochs):
        t0 = time()
        model.train()
        tot, n = 0.0, 0
        comp = np.zeros(3)
        for _ in range(cfg.n_its_per_epoch):
            ps = cfg.patch_sizes[int(torch.randint(len(cfg.patch_sizes), (1,)))]
            nb = max(1, cfg.sightlines_per_step // (ps * ps))
            rp, yp = sample_patches(rt, yt, nb, ps, train_idx)
            rp, yp = dihedral_augment(rp, yp, x_pairs, y_pairs)
            loss = loss_fn(model, rp.reshape(-1, rp.shape[-1]).to(device, non_blocking=True),
                           yp.reshape(-1, yp.shape[-1]).to(device, non_blocking=True), (ps, ps))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm)
            opt.step()
            update_ema(ema, model, cfg.ema_decay)
            tot += loss.item(); n += 1
            if es_loss:
                comp += [loss_fn.last_denoise_loss, loss_fn.last_energy_score, loss_fn.last_tot_es]
        sched.step()
        vl = evaluate_patch_loss(ema, loss_fn, rv, yv, sel, N, len(sel), device)
        lr = opt.param_groups[0]["lr"]
        extra = ""
        if es_loss:
            c = comp / n
            extra = f" | denoise {c[0]:.4f} | ES {c[1]:.4f}" + (f" | train tot ES {c[2]:.4f}" if loss_fn.totals else "")
            # one fixed whole validation map: energy score and line-of-sight totals of samples (no gradients)
            with torch.no_grad(), torch.random.fork_rng(devices=[torch.device(device).index or 0]):
                torch.manual_seed(1)
                k = max(1, cfg.es_max_pixels // (N * N))
                rvv = rv[sel[:k]].reshape(-1, x_dim).to(device); yvv = yv[sel[:k]].reshape(-1, yv.shape[-1]).to(device)
                sv = loss_fn.sample(ema, yvv, x_dim, (N, N), grad=False)
                mu = yvv[:, n_y:]
                xs_s, xs_t = mu[None] + sv * loss_fn.r_std, mu + rvv * loss_fn.r_std
                dm = tot_monitor.totals(xs_s).median(0).values - tot_monitor.totals(xs_t)
                rm = [dm[:, i].pow(2).mean().sqrt().item() for i in range(dm.shape[1])]
                names = ["column [dex]", "mass-T [K]"] if tot_kind == "dens_T" else [f"LOS-mean {q[0]}" for q in Q]
                extra += (f" | val ES {loss_fn.energy_score(xs_s, xs_t).item():.4f} | val totals (median of samples) "
                          + ", ".join(f"{a} {b:.4f}" for a, b in zip(names, rm)))
        print(f"epoch {ep:4d} | train {tot / n:.4f} | val {vl:.4f} | lr {lr:.1e} | {time() - t0:.0f}s{extra}", flush=True)
        log.write(f"{ep},{tot / n},{vl},{lr},{time() - t0}\n"); log.flush()
        state = {"ema_state_dict": ema.state_dict(), "settings": settings, "r_std": r_std.numpy(),
                 "mu_regression": cfg.mu_regression, "epoch": ep, "val_loss": vl}
        if vl < best:
            best = vl
            torch.save(state, os.path.join(cfg.output_dir, "model_residual.pt"))
        torch.save(state, os.path.join(cfg.output_dir, "model_residual_final.pt"))
    print(f"residual: done, best val {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
