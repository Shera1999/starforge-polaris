"""Stage 2: deterministic regression mu(y) of the whole cube, trained with MSE.

Network: the stage-1 per-sightline network (EMA weights) with, added and zero-initialised,
  - 2D spatial layers after residual blocks mix_after_blocks (multi-scale dilations) and a whole-map context block,
  - a depth-aware 3D block on the predicted cube (refine3d.Refine3D: dilated 3x3x3 convolutions over sky and depth,
    observation embedding, depth-position code),
run deterministically: noisy input x = 0 at a fixed noise level sigma_r, output D(0; sigma_r, y), then the 3D block.
At initialisation this is the stage-1 model's denoised guess from pure noise. All weights trained with MSE on random
patches cut from whole maps (dihedral augmentation); the new layers with a larger learning rate (cfg.lr_new).
Model selection on cfg.n_val_maps validation maps from families not among the 16 comparison maps; final score on
those 16 maps (whole 64x64x64 cubes) -> val16_score.txt, val16_pred.npz.

The checkpoint is self-contained (architecture, scalers, weights): load_regressor(path, device).

Usage: python stage2_regression.py -c configs/regression.py
"""
import argparse
import copy
import os
import shutil
from time import time

import numpy as np
import torch

from common import build_scheduler, load_config, resolve_device, update_ema
from data import scale_to_tensor, spin2_index_pairs
from refine3d import Refine3D
from scaling import Standardize
from spatial_data import dihedral_augment, load_starforge_maps, sample_patches
from spatial_denoiser import SpatialEDMDenoiser

N = 64


class Regressor(torch.nn.Module):
    """den run deterministically (zero input, fixed sigma_r), followed by the 3D depth block (if any)."""

    def __init__(self, den: SpatialEDMDenoiser, sigma_r: float, refine=None):
        super().__init__()
        self.den, self.sigma_r, self.refine = den, sigma_r, refine

    def forward(self, y, patch_hw):
        x0 = torch.zeros(y.shape[0], self.den.net.x_dim, device=y.device)
        out = self.den(x0, torch.full((y.shape[0],), self.sigma_r, device=y.device), y, patch_hw)
        return self.refine(out, y, patch_hw) if self.refine is not None else out


def den_settings_from(cfg, slos_ckpt):
    """Architecture of the 2D network: stage-1 backbone settings + the spatial layers of the config."""
    return dict(sigma_data=slos_ckpt["sigma_data"], mix_after_blocks=tuple(cfg.mix_after_blocks),
                mix_channels=cfg.mix_channels, mix_kernel_size=cfg.mix_kernel_size,
                mix_dilations=tuple(cfg.mix_dilations), global_after_block=cfg.global_after_block,
                denoiser_settings=dict(slos_ckpt["denoiser_settings"]))


def build_den(s, device, extra_y=0):
    ds = dict(s["denoiser_settings"], y_dim=s["denoiser_settings"]["y_dim"] + extra_y)
    return SpatialEDMDenoiser(sigma_data=s["sigma_data"], mix_after_blocks=s["mix_after_blocks"],
                              mix_channels=s["mix_channels"], mix_kernel_size=s["mix_kernel_size"],
                              mix_dilations=s["mix_dilations"], global_after_block=s["global_after_block"],
                              **ds).to(device)


def load_regressor(path, device):
    """A trained stage-2 checkpoint -> (Regressor in eval mode, x_scaler, y_scaler)."""
    st = torch.load(path, map_location=device)
    xs = Standardize(); xs.load_state_dict(st["x_scaler"])
    ys = Standardize(); ys.load_state_dict(st["y_scaler"])
    den = build_den(st["den_settings"], device)
    den.load_state_dict(st["ema_state_dict"])
    refine = None
    if st.get("refine3d"):
        refine = Refine3D(st["den_settings"]["denoiser_settings"]["y_dim"], **st["refine3d"])
        refine.load_state_dict(st["refine_state_dict"])
    return Regressor(den, st["sigma_r"], refine).to(device).eval(), xs, ys


@torch.no_grad()
def predict_maps(model, yg, idx, device, chunk=4):
    """yg (n_maps, 64, 64, ny) scaled; returns (len(idx), 64, 64, 128) scaled predictions."""
    model.eval()
    out = []
    for s in range(0, len(idx), chunk):
        yb = yg[idx[s:s + chunk]].to(device)
        b = yb.shape[0]
        out.append(model(yb.reshape(-1, yb.shape[-1]), (N, N)).reshape(b, N, N, -1).cpu())
    return torch.cat(out)


def quantities(cfg):
    """[(name, unit, slice)] of the target's 64-cell blocks; default density + temperature."""
    q = getattr(cfg, "quantities", [("density", "dex"), ("temperature", "K")])
    return [(n, u, slice(i * N, (i + 1) * N)) for i, (n, u) in enumerate(q)]


def augment_pairs(cfg, n_mu=0):
    """Spin-2 index pairs for dihedral_augment: (x pairs, y pairs); with n_mu > 0 the model input y is [y, mu] and the
    mu block (laid out like x) gets the x pairs too."""
    xp = spin2_index_pairs(cfg.x_col_names, getattr(cfg, "x_spin2_pairs", ()))
    yp = spin2_index_pairs(cfg.y_col_names, getattr(cfg, "y_spin2_pairs", ()))
    if n_mu:
        ny = len(cfg.y_col_names)
        yp = yp + [(ny + i, ny + j) for i, j in xp]
    return xp, yp


def selection_maps(cfg, meta_val):
    """(the 16 comparison maps, cfg.n_val_maps model-selection val maps from other families)"""
    v16 = np.load(cfg.reference_selection)["maps"]
    fam16 = set(meta_val["family_id"][v16])
    pool = np.flatnonzero([f not in fam16 for f in meta_val["family_id"]])
    return v16, np.random.default_rng(0).choice(pool, min(cfg.n_val_maps, len(pool)), replace=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    device = resolve_device(cfg.device)
    os.makedirs(cfg.output_dir, exist_ok=True)
    shutil.copy(a.config, os.path.join(cfg.output_dir, os.path.basename(a.config)))
    torch.manual_seed(cfg.seed_train)

    ck = torch.load(cfg.init_slos, map_location=device)
    assert list(ck["x_col_names"]) == list(cfg.x_col_names) and list(ck["y_col_names"]) == list(cfg.y_col_names)
    xs = Standardize(); xs.load_state_dict(ck["x_scaler"])
    ys = Standardize(); ys.load_state_dict(ck["y_scaler"])
    den_settings = den_settings_from(cfg, ck)
    den = build_den(den_settings, device)
    den.load_pretrained_backbone({k[len("net."):]: v for k, v in ck["ema_state_dict"].items() if k.startswith("net.")})
    refine = Refine3D(cfg.y_dim, **cfg.refine3d) if getattr(cfg, "refine3d", None) else None
    model = Regressor(den, cfg.sigma_r, refine).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    backbone = [p for n, p in model.den.named_parameters() if not n.startswith(("net.spatial_mix.", "net.global_ctx."))]
    new = [p for n, p in model.den.named_parameters() if n.startswith(("net.spatial_mix.", "net.global_ctx."))]
    new += list(model.refine.parameters()) if refine is not None else []
    print(f"regression: backbone from {cfg.init_slos} ({sum(p.numel() for p in backbone):,} parameters, lr "
          f"{cfg.lr_init}); new zero-init layers (2D spatial {cfg.mix_dilations}, whole-map context after block "
          f"{cfg.global_after_block}, 3D block {cfg.refine3d}): {sum(p.numel() for p in new):,} parameters, lr "
          f"{cfg.lr_new}; sigma_r {cfg.sigma_r}", flush=True)

    grids, metas = {}, {}
    for split in ("train", "val"):
        xm, ym, meta = load_starforge_maps(cfg.starforge_root, split, cfg.x_col_names, cfg.y_col_names,
                                           cfg.data_temp_dir)
        grids[split] = (scale_to_tensor(xs, xm.reshape(-1, xm.shape[-1]), "cpu").reshape(xm.shape),
                        scale_to_tensor(ys, ym.reshape(-1, ym.shape[-1]), "cpu").reshape(ym.shape))
        metas[split] = meta
    xg, yg = grids["train"]
    xv, yv = grids["val"]
    v16, sel = selection_maps(cfg, metas["val"])
    print(f"regression: {xg.shape[0]} train maps; model selection on {len(sel)} val maps outside the families of the "
          f"16 comparison maps", flush=True)
    w_inv = torch.as_tensor(xs.coeffs["w_inv"], dtype=torch.float32)

    Q = quantities(cfg)
    x_pairs, y_pairs = augment_pairs(cfg)
    if x_pairs or y_pairs:
        print(f"regression: dihedral augmentation rotates/mirrors {len(x_pairs)} x and {len(y_pairs)} y spin-2 pairs",
              flush=True)

    def val_rmse(m):
        p = predict_maps(m, yv, sel, device)
        e2 = ((p - xv[sel]) * w_inv) ** 2                                             # physical units
        return ((p - xv[sel]) ** 2).mean().item(), [e2[..., sl].mean().sqrt().item() for _, _, sl in Q]

    qstr = lambda r: " | ".join(f"{n} {v:.4f} {u}" for (n, u, _), v in zip(Q, r))

    opt = torch.optim.Adam([{"params": backbone, "lr": cfg.lr_init}, {"params": new, "lr": cfg.lr_new}],
                           betas=cfg.adam_betas, weight_decay=cfg.l2_weight_reg)
    sched = build_scheduler(opt, cfg)
    train_idx = torch.arange(xg.shape[0])

    m0, r0 = val_rmse(ema)
    print(f"epoch   -1 (init = stage 1 at zero input) | val mse {m0:.4f} | {qstr(r0)}", flush=True)
    log = open(os.path.join(cfg.output_dir, "losses.csv"), "w")
    log.write("epoch,train_mse,val_mse," + ",".join(f"val_{n}_rmse" for n, _, _ in Q) + ",lr,time_s\n")
    best = float("inf")
    for ep in range(cfg.n_epochs):
        t0 = time()
        model.train()
        tot, n = 0.0, 0
        for _ in range(cfg.n_its_per_epoch):
            ps = cfg.patch_sizes[int(torch.randint(len(cfg.patch_sizes), (1,)))]
            nb = max(1, cfg.sightlines_per_step // (ps * ps))
            xp, yp = sample_patches(xg, yg, nb, ps, train_idx)
            xp, yp = dihedral_augment(xp, yp, x_pairs, y_pairs)
            xf = xp.reshape(-1, xp.shape[-1]).to(device, non_blocking=True)
            yf = yp.reshape(-1, yp.shape[-1]).to(device, non_blocking=True)
            loss = ((model(yf, (ps, ps)) - xf) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm)
            opt.step()
            update_ema(ema, model, cfg.ema_decay)
            tot += loss.item(); n += 1
        sched.step()
        vm, vr = val_rmse(ema)
        lr = opt.param_groups[0]["lr"]
        print(f"epoch {ep:4d} | train mse {tot / n:.4f} | val mse {vm:.4f} | {qstr(vr)} | "
              f"lr {lr:.1e} | {time() - t0:.0f}s", flush=True)
        log.write(f"{ep},{tot / n},{vm}," + ",".join(str(v) for v in vr) + f",{lr},{time() - t0}\n"); log.flush()
        state = {"ema_state_dict": ema.den.state_dict(), "den_settings": den_settings, "sigma_r": cfg.sigma_r,
                 "refine3d": getattr(cfg, "refine3d", None),
                 "refine_state_dict": ema.refine.state_dict() if ema.refine is not None else None,
                 "x_scaler": ck["x_scaler"], "y_scaler": ck["y_scaler"], "x_col_names": list(cfg.x_col_names),
                 "y_col_names": list(cfg.y_col_names), "init_slos": cfg.init_slos, "epoch": ep, "val_mse": vm}
        if vm < best:
            best = vm
            torch.save(state, os.path.join(cfg.output_dir, "model_regression.pt"))
        torch.save(state, os.path.join(cfg.output_dir, "model_regression_final.pt"))

    # final score on the 16 comparison maps (whole cubes), best checkpoint
    reg, _, _ = load_regressor(os.path.join(cfg.output_dir, "model_regression.pt"), device)
    pred = xs.inverse_transform(predict_maps(reg, yv, v16, device).numpy().astype(np.float64))
    truth = xs.inverse_transform(xv[v16].numpy().astype(np.float64))
    np.savez_compressed(os.path.join(cfg.output_dir, "val16_pred.npz"), pred=pred.astype(np.float32), maps=v16)
    e = (pred - truth) ** 2
    rng = np.random.default_rng(0)
    L = [f"{cfg.output_dir}: best epoch {torch.load(os.path.join(cfg.output_dir, 'model_regression.pt'))['epoch']}, "
         "16 comparison val maps, whole 64x64x64 cubes (RMSE, 95% bootstrap over maps)"]
    for q, unit, sl in Q:
        per_map = e[..., sl].mean((1, 2, 3))
        bs = [np.sqrt(per_map[rng.integers(0, 16, 16)].mean()) for _ in range(5000)]
        L.append(f"  {q:12s} RMSE {np.sqrt(per_map.mean()):.4f} {unit} [{np.percentile(bs, 2.5):.4f}, "
                 f"{np.percentile(bs, 97.5):.4f}]")
    txt = "\n".join(L) + "\n"
    print(txt)
    open(os.path.join(cfg.output_dir, "val16_score.txt"), "w").write(txt)


if __name__ == "__main__":
    main()
