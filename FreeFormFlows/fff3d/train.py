"""Train a free-form flow (fff3d) stage. One script for all stages; the config decides:

  target      "x": the scaled cube itself (stages F1, F2)
              "residual": r = (x - mu(y)) / r_std around the frozen Diffusion_3D_new stage-2 mean, conditioned on
              [y, mu] (stages F3, F4)
  init        None (random) | ("fff", path) continue / extend an fff3d checkpoint (new layers zero-init)
              | ("regression",) both maps from the stage-2 regression network (+ zero mu inputs, zeroed output)
  patch_sizes [1] = independent sightlines; [32, 48, 64] = whole patches (spatial layers active)
  loss        FFF NLL surrogate + beta * reconstruction (+ energy score, + totals energy score)

Model selection: validation energy score (8 draws, model-scaled x units) of whole 64x64 maps from cfg.n_sel_maps of
the model-selection validation maps (families outside the 16 comparison maps).

Usage: python train.py -c configs/f1_slos.py
"""
import argparse
import copy
import math
import os
import shutil
from time import time

import paths  # noqa: F401
import numpy as np
import torch

from common import build_scheduler, load_config, resolve_device, update_ema
from data import scale_to_tensor
from fff_loss import FFFLoss, energy_score
from nets import FFFModel
from spatial_data import dihedral_augment, load_starforge_maps, sample_patches
from stage2_regression import augment_pairs, load_regressor, predict_maps, quantities, selection_maps
from stage3_residual import TotalsTerm

N = 64
NEW_LAYERS = ("net.spatial_mix.", "net.global_ctx.", "refine.")


def map_settings_from_regression(reg_state, cfg):
    s = reg_state["den_settings"]
    ds = s["denoiser_settings"]
    x_dim = len(cfg.x_col_names)
    return dict(x_dim=x_dim, y_dim=ds["y_dim"] + x_dim, hidden=ds["hidden"], n_blocks=ds["n_blocks"],
                y_embed_dim=ds["y_embed_dim"], noise_embed_dim=ds["noise_embed_dim"],
                mix_after_blocks=tuple(s["mix_after_blocks"]), mix_channels=s["mix_channels"],
                mix_kernel_size=s["mix_kernel_size"], mix_dilations=tuple(s["mix_dilations"]),
                global_after_block=s["global_after_block"], c_noise_const=0.25 * math.log(reg_state["sigma_r"]),
                refine3d=getattr(cfg, "refine3d", None))


def init_from_regression(model, reg_state, n_mu):
    st = {k[len("net."):]: v for k, v in reg_state["ema_state_dict"].items() if k.startswith("net.")}
    w = st["y_embed.0.weight"]
    st["y_embed.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], n_mu, device=w.device)], 1)
    st["out_proj.weight"] = torch.zeros_like(st["out_proj.weight"])      # start as the identity map
    st["out_proj.bias"] = torch.zeros_like(st["out_proj.bias"])
    for m in (model.encoder, model.decoder):
        m.net.load_state_dict(st)


def load_fff(path, device):
    """fff3d checkpoint -> (model (EMA weights, eval), checkpoint dict)."""
    c = torch.load(path, map_location=device)
    model = FFFModel(**c["settings"]).to(device)
    model.load_state_dict(c["ema_state_dict"])
    return model.eval(), c


@torch.no_grad()
def val_metrics(model, t, y, maps, to_x, device, m=8, seed=1):
    """Whole-map validation: energy score and RMSE of the m-draw mean (model-scaled x units), reconstruction error
    and latent rms of the encoded truth."""
    model.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    es, se, rec, zz, n = 0.0, 0.0, 0.0, 0.0, 0
    for mi in maps:
        tm = t[mi].reshape(-1, t.shape[-1]).to(device)
        ym = y[mi].reshape(-1, y.shape[-1]).to(device)
        s = model.sample(ym, (N, N), m, generator=g)
        xs, xt = to_x(s, ym), to_x(tm, ym)
        es += energy_score(xs, xt).item()
        se += (xs.mean(0) - xt).square().mean().item()
        z = model.encode(tm, ym, (N, N))
        rec += (model.decode(z, ym, (N, N)) - tm).square().mean().item()
        zz += z.square().mean().item()
        n += 1
    return {"es": es / n, "rmse": math.sqrt(se / n), "rec": rec / n, "z_rms": math.sqrt(zz / n)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    device = resolve_device(cfg.device)
    os.makedirs(cfg.output_dir, exist_ok=True)
    shutil.copy(a.config, os.path.join(cfg.output_dir, os.path.basename(a.config)))
    torch.manual_seed(cfg.seed_train)

    residual = cfg.target == "residual"
    x_dim = len(cfg.x_col_names)                 # 64 cells x number of target quantities
    reg, xs, ys = load_regressor(cfg.mu_regression, device)       # scalers always from the stage-2 checkpoint
    for p in reg.parameters():
        p.requires_grad_(False)
    reg_state = torch.load(cfg.mu_regression, map_location=device)

    # ---- model ------------------------------------------------------------------------------------------------
    init = getattr(cfg, "init", None)
    if residual:
        settings = map_settings_from_regression(reg_state, cfg)
    else:
        settings = dict(x_dim=x_dim, y_dim=len(cfg.y_col_names), **cfg.map_settings)
    settings["decoder_refine3d"] = getattr(cfg, "decoder_refine3d", None)
    model = FFFModel(**settings).to(device)
    if init is None:
        print("fff3d: random initialisation", flush=True)
    elif init[0] == "regression":
        init_from_regression(model, reg_state, x_dim)
        print(f"fff3d: encoder and decoder from {cfg.mu_regression} (+ zero mu inputs, zero output layer)", flush=True)
    elif init[0] == "fff":
        c = torch.load(init[1], map_location=device)
        missing, unexpected = model.load_state_dict(c["ema_state_dict"], strict=False)
        assert not unexpected, unexpected
        assert all(any(s in k for s in NEW_LAYERS) for k in missing), missing
        print(f"fff3d: weights from {init[1]}; new (zero-init) tensors: {len(missing)}", flush=True)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"fff3d: {n_par:,} parameters (encoder + decoder), target {cfg.target}", flush=True)

    # ---- data ----------------------------------------------------------------------------------------------------
    data, metas = {}, {}
    for split in ("train", "val"):
        t0 = time()
        xm, ym, meta = load_starforge_maps(cfg.starforge_root, split, cfg.x_col_names, cfg.y_col_names,
                                           cfg.data_temp_dir)
        xg = scale_to_tensor(xs, xm.reshape(-1, xm.shape[-1]), "cpu").reshape(xm.shape)
        yg = scale_to_tensor(ys, ym.reshape(-1, ym.shape[-1]), "cpu").reshape(ym.shape)
        if residual:
            mu = predict_maps(reg, yg, np.arange(yg.shape[0]), device, chunk=8)
            data[split] = (xg - mu, torch.cat([yg, mu], -1))
            del mu
        else:
            data[split] = (xg, yg)
        metas[split] = meta
        del xg, yg
        print(f"fff3d: {split}: {xm.shape[0]} maps loaded in {time() - t0:.0f}s", flush=True)
    n_y = len(cfg.y_col_names)
    if residual:
        r_std = data["train"][0].reshape(-1, x_dim)[::7].std(0)
        print("fff3d: r_std " + ", ".join(f"{nm} {r_std[sl].mean():.3f}" for nm, _, sl in quantities(cfg)), flush=True)
        tt, yt = data["train"][0] / r_std, data["train"][1]
        tv, yv = data["val"][0] / r_std, data["val"][1]
        r_std_d = r_std.to(device)
        to_x = lambda t, y: y[..., n_y:] + t * r_std_d
    else:
        r_std = None
        tt, yt = data["train"]
        tv, yv = data["val"]
        to_x = lambda t, y: t
    del data
    x_pairs, y_pairs = augment_pairs(cfg, n_mu=x_dim if residual else 0)     # spin-2 pairs (B field); empty for dens/T
    _, sel = selection_maps(cfg, metas["val"])
    sel_maps = sel[:cfg.n_sel_maps]

    totals = None
    if getattr(cfg, "tot_weight", 0.0) > 0:
        totals = TotalsTerm(xs.coeffs["mu"], xs.coeffs["w_inv"], cfg.tot_scale, device,
                            kind=getattr(cfg, "totals_kind", "dens_T"))
    loss_fn = FFFLoss(cfg.beta, getattr(cfg, "es_weight", 0.0), getattr(cfg, "es_m", 4),
                      getattr(cfg, "es_max_pixels", 4096), getattr(cfg, "tot_weight", 0.0), totals, to_x,
                      getattr(cfg, "fff_weight", 1.0))
    new = [p for n, p in model.named_parameters() if any(s in n for s in NEW_LAYERS)]
    old = [p for n, p in model.named_parameters() if not any(s in n for s in NEW_LAYERS)]
    groups = [{"params": old}] + ([{"params": new, "lr": getattr(cfg, "lr_new", cfg.lr_init)}] if new else [])
    opt = torch.optim.Adam(groups, lr=cfg.lr_init, betas=cfg.adam_betas, weight_decay=cfg.l2_weight_reg)
    sched = build_scheduler(opt, cfg)

    log = open(os.path.join(cfg.output_dir, "losses.csv"), "w")
    log.write("epoch,loss,nll,rec,z_rms,es,tot,val_es,val_rmse,val_rec,val_z_rms,lr,time_s\n")
    v = val_metrics(ema, tv, yv, sel_maps, to_x, device)
    print(f"epoch   -1 (init) | val ES {v['es']:.4f} | val RMSE(mean of 8) {v['rmse']:.4f} | val rec {v['rec']:.2e} "
          f"| val z_rms {v['z_rms']:.3f}", flush=True)
    train_idx = torch.arange(tt.shape[0])
    best = float("inf")
    for ep in range(cfg.n_epochs):
        t0 = time()
        model.train()
        acc = np.zeros(6)
        n = 0
        for _ in range(cfg.n_its_per_epoch):
            ps = cfg.patch_sizes[int(torch.randint(len(cfg.patch_sizes), (1,)))]
            nb = max(1, cfg.sightlines_per_step // (ps * ps))
            tp, yp = sample_patches(tt, yt, nb, ps, train_idx)
            if ps > 1:
                tp, yp = dihedral_augment(tp, yp, x_pairs, y_pairs)
            loss = loss_fn(model, tp.reshape(-1, tp.shape[-1]).to(device, non_blocking=True),
                           yp.reshape(-1, yp.shape[-1]).to(device, non_blocking=True), (ps, ps))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm)
            opt.step()
            update_ema(ema, model, cfg.ema_decay)
            l = loss_fn.last
            acc += [loss.item(), l["nll"], l["rec"], l["z_rms"], l["es"], l["tot"]]
            n += 1
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"non-finite loss at epoch {ep}: {l}")
        sched.step()
        c = acc / n
        v = val_metrics(ema, tv, yv, sel_maps, to_x, device)
        lr = opt.param_groups[0]["lr"]
        dt = time() - t0
        print(f"epoch {ep:4d} | loss {c[0]:.4f} | nll {c[1]:.4f} | rec {c[2]:.2e} | z_rms {c[3]:.3f} | ES {c[4]:.4f} "
              f"| tot {c[5]:.4f} || val ES {v['es']:.4f} | val RMSE {v['rmse']:.4f} | val rec {v['rec']:.2e} | "
              f"val z_rms {v['z_rms']:.3f} | lr {lr:.1e} | {dt:.0f}s", flush=True)
        log.write(",".join(str(q) for q in [ep, *c, v["es"], v["rmse"], v["rec"], v["z_rms"], lr, dt]) + "\n")
        log.flush()
        state = {"ema_state_dict": ema.state_dict(), "settings": settings, "target": cfg.target,
                 "r_std": None if r_std is None else r_std.numpy(), "mu_regression": cfg.mu_regression,
                 "epoch": ep, "val": v}
        if v["es"] < best:
            best = v["es"]
            torch.save(state, os.path.join(cfg.output_dir, "model_fff.pt"))
        torch.save(state, os.path.join(cfg.output_dir, "model_fff_final.pt"))
    print(f"fff3d: done, best val ES {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
