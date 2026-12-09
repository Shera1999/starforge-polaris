"""Sample a trained fff3d model on the maps and pixels of a selection npz (default: Diffusion_3D_new's 16 comparison
maps, reference/val16_selection.npz), whole 64x64 maps drawn jointly. Writes, in Diffusion_3D_new's format,
  <run>/<out-name>/spatial/eval/posterior_summary.npz   (posterior samples + summaries at the 160 pixels per map)
  <run>/<out-name>/maps_<k>.npz                         truth, spatial_mean (whole map), spatial_draw, mu
so Diffusion_3D_new's compare_val16.py / physics_diagnostic.py / plot_val16_models.py work on it.

Usage: python evaluate_fff.py output/F3_residual [--checkpoint model_fff.pt] [--n-resamp 128] [--temperature 1.0]
"""
import argparse
import os

import paths  # noqa: F401
import numpy as np
import torch

from common import load_config, resolve_device
from evaluate import summary_dict          # Diffusion_3D_new/evaluate.py
from spatial_data import load_starforge_maps
from stage2_regression import load_regressor
from train import load_fff

N = 64
SEED = 777


@torch.no_grad()
def draw(model, y, n_resamp, chunk, gen, temperature):
    """(n_resamp, 4096, x_dim) scaled draws of the model target for one whole map; y (4096, ny)."""
    x_dim = model.settings["x_dim"]
    out = []
    done = 0
    while done < n_resamp:
        b = min(chunk, n_resamp - done)
        z = torch.randn(b * y.shape[0], x_dim, device=y.device, generator=gen) * temperature
        out.append(model.decode(z, y.repeat(b, 1), (N, N)).view(b, y.shape[0], -1).cpu())
        done += b
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--checkpoint", default="model_fff.pt")
    ap.add_argument("--config", default=os.path.join(paths.FFF3D, "configs", "fff_base.py"))
    ap.add_argument("--n-resamp", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--out-name", default="eval_val16")
    ap.add_argument("--selection", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    device = resolve_device(cfg.device)
    model, ck = load_fff(os.path.join(a.run_dir, a.checkpoint), device)
    reg, xs, ys = load_regressor(ck["mu_regression"], device)
    residual = ck["target"] == "residual"
    r_std = torch.as_tensor(ck["r_std"]) if residual else None
    ref = np.load(a.selection or cfg.reference_selection)
    split, maps = str(ref["split"]), ref["maps"]
    n_pix = len(ref["test_index"]) // len(maps)
    xm, ym, meta = load_starforge_maps(cfg.starforge_root, split, cfg.x_col_names, cfg.y_col_names, cfg.data_temp_dir)
    out = os.path.join(a.run_dir, a.out_name)
    os.makedirs(os.path.join(out, "spatial", "eval"), exist_ok=True)
    acc, xt_all, yo_all = [], [], []
    for mi, m in enumerate(maps):
        x_true = np.asarray(xm[m], dtype=np.float64).reshape(-1, xm.shape[-1])
        y_obs = np.asarray(ym[m], dtype=np.float64).reshape(-1, ym.shape[-1])
        pix = ref["test_index"][mi * n_pix:(mi + 1) * n_pix] - m * N * N
        assert np.allclose(x_true[pix], ref["x_true"][mi * n_pix:(mi + 1) * n_pix], atol=1e-5)
        y_s = torch.as_tensor(ys.transform(y_obs).astype(np.float32), device=device)
        with torch.no_grad():
            mu = reg(y_s, (N, N))
        gen = torch.Generator(device=device).manual_seed(SEED + 1000 * mi)
        if residual:
            r = draw(model, torch.cat([y_s, mu], -1), a.n_resamp, a.chunk, gen, a.temperature)
            scaled = mu.cpu()[None] + r * r_std
        else:
            scaled = draw(model, y_s, a.n_resamp, a.chunk, gen, a.temperature)
        phys = xs.inverse_transform(scaled.numpy().astype(np.float64))
        mu_phys = xs.inverse_transform(mu.cpu().numpy().astype(np.float64))
        np.savez_compressed(os.path.join(out, f"maps_{mi}.npz"), truth=x_true.reshape(N, N, -1),
                            box_id=meta["box_id"][m], view=meta["view"][m],
                            spatial_mean=phys.mean(0).reshape(N, N, -1), spatial_draw=phys[0].reshape(N, N, -1),
                            mu=mu_phys.reshape(N, N, -1))
        acc.append(np.transpose(phys[:, pix], (1, 0, 2)).astype(np.float32))
        xt_all.append(x_true[pix]); yo_all.append(y_obs[pix])
        e = lambda z: np.sqrt(((z - x_true) ** 2).mean())
        print(f"  map {mi + 1}/{len(maps)}: RMSE posterior mean {e(phys.mean(0)):.4f}, mu {e(mu_phys):.4f}", flush=True)
    d = summary_dict(np.concatenate(acc), np.concatenate(xt_all), np.concatenate(yo_all), ref["test_index"],
                     cfg.x_col_names, ref["param_range"])
    np.savez_compressed(os.path.join(out, "spatial", "eval", "posterior_summary.npz"), **d, split=split,
                        families=ref["families"], maps=maps)
    print(os.path.join(out, "spatial", "eval", "posterior_summary.npz"))


if __name__ == "__main__":
    main()
