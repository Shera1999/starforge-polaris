"""Sample a trained stage-3/4 residual model on the maps and pixels of a selection npz (default: the 16 comparison
reference/val16_selection.npz (identical to Diffusion_3D's eval_val16), whole maps drawn jointly. Writes
  <run>/eval_val16/spatial/eval/posterior_summary.npz   (posterior samples + summaries at the 160 pixels per map)
  <run>/eval_val16/maps_<k>.npz                         truth, spatial_mean (whole map), spatial_draw, mu
so compare_val16.py / physics_diagnostic.py / plot_val16_models.py work on it. Samples: x = mu(y) + r_std * r.

Usage: python evaluate.py output/stage4_finetune [--checkpoint model_residual_final.pt] [--n-resamp 128]
"""
import argparse
import os

import numpy as np
import torch

from common import load_config, resolve_device
from spatial_data import load_starforge_maps
from spatial_sampler import spatial_edm_sample
from stage3_residual import load_residual_model
from tools.eval_tools import calibration_curve, map_estimates

N = 64
SEED = 777
NUM_STEPS = 32
KEEP_SAMPLES = 256


@torch.no_grad()
def draw(model, y_flat, x_dim, n_resamp, chunk, side, gen):
    """(n_resamp, n_pix, x_dim) scaled draws of the whole side x side map (all pixels jointly)."""
    n_pix = y_flat.shape[0]
    out = torch.empty(n_resamp, n_pix, x_dim)
    done = 0
    while done < n_resamp:
        b = min(chunk, n_resamp - done)
        xs = spatial_edm_sample(model, y_flat.repeat(b, 1), x_dim, (side, side), num_steps=NUM_STEPS, generator=gen)
        out[done:done + b] = xs.reshape(b, n_pix, x_dim).cpu()
        done += b
    return out


def summary_dict(samples, x_true, y_obs, idx, names, param_range):
    """posterior_summary.npz content from (Q, S, D) physical samples."""
    s = samples.astype(np.float64)
    q = np.quantile(s, [0.16, 0.5, 0.84], axis=1)
    conf, cov, _ = calibration_curve(s, x_true)
    return dict(test_index=idx, x_true=x_true, y_obs=y_obs, x_map=map_estimates(s, grid_res=128), x_mean=s.mean(1),
                x_p16=q[0], x_p50=q[1], x_p84=q[2], samples=samples[:, :KEEP_SAMPLES].astype(np.float32),
                x_col_names=np.array(names), coverage=cov, confidences=conf, param_range=param_range)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--checkpoint", default="model_residual_final.pt")
    ap.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "base.py"))
    ap.add_argument("--n-resamp", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--out-name", default="eval_val16")
    ap.add_argument("--selection", default=None, help="maps/pixels npz (default cfg.reference_selection = val16); "
                    "test sets: reference/test16_selection.npz, reference/test28_selection.npz (make_selection.py)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    device = resolve_device(cfg.device)
    model, reg, xs, ys, r_std = load_residual_model(os.path.join(a.run_dir, a.checkpoint), device)
    ref = np.load(a.selection or cfg.reference_selection)
    split, maps = str(ref["split"]), ref["maps"]
    n_pix = len(ref["test_index"]) // len(maps)
    xm, ym, meta = load_starforge_maps(cfg.starforge_root, split, cfg.x_col_names, cfg.y_col_names, cfg.data_temp_dir)
    out = os.path.join(a.run_dir, a.out_name)
    os.makedirs(os.path.join(out, "spatial", "eval"), exist_ok=True)
    acc, xt_all, yo_all = [], [], []
    for mi, m in enumerate(maps):
        x_dim = len(r_std)
        x_true = np.asarray(xm[m], dtype=np.float64).reshape(-1, x_dim)
        y_obs = np.asarray(ym[m], dtype=np.float64).reshape(-1, ym.shape[-1])
        pix = ref["test_index"][mi * n_pix:(mi + 1) * n_pix] - m * N * N
        assert np.allclose(x_true[pix], ref["x_true"][mi * n_pix:(mi + 1) * n_pix], atol=1e-5)
        y_s = torch.as_tensor(ys.transform(y_obs).astype(np.float32), device=device)
        with torch.no_grad():
            mu = reg(y_s, (N, N))
        gen = torch.Generator(device=device).manual_seed(SEED + 1000 * mi)
        r = draw(model, torch.cat([y_s, mu], -1), x_dim, a.n_resamp, a.chunk, N, gen)      # (S, P, D) scaled
        phys = xs.inverse_transform((mu.cpu()[None] + r * r_std).numpy().astype(np.float64))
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
