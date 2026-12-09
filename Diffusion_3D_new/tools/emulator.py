"""Forward emulator x -> y (density + temperature profile of a sightline -> its 38 band intensities) and the
information-limit diagnostic built on it.

The forward direction is well posed, so a network can learn it far more accurately than the optically thin model of
physics_diagnostic.py. The diagnostic asks: do the posterior draws of a model reproduce the observed maps worse than
the true cubes do? If the truth is not systematically more consistent with the observations than the draws, the
observations cannot distinguish them, and the remaining error is the information limit of the data.

  train:    python tools/emulator.py train               -> output/emulator/emulator.pt, train log
  diagnose: python tools/emulator.py diagnose NAME=EVAL_DIR [...]   (EVAL_DIR with spatial/eval/posterior_summary.npz)

Diagnostic per model (val16, 160 pixels per map, all draws): RMS over bands of emulator(x) - observed log10 I, for
the truth, the posterior mean and the draws, separately for the far-IR (>= 53 um) and mid-IR bands; and the rank of
the truth among the draws by this misfit (0 = truth fits better than every draw, 0.5 = indistinguishable).
"""
import math
import os
import sys
from time import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.getcwd())
from common import load_config, resolve_device                     # noqa: E402
from data import load_starforge_split                              # noqa: E402
from stage2_regression import load_regressor                       # noqa: E402

OUT = "output/emulator"
CFG = "configs/base.py"
N_MIR = 14                      # the first 14 bands (3.4 - 25 um) are mid-IR, the other 24 far-IR


class Emulator(nn.Module):
    def __init__(self, d_in=128, d_out=38, width=1024, n_blocks=6):
        super().__init__()
        self.inp = nn.Linear(d_in, width)
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(),
                                                   nn.Linear(width, width)) for _ in range(n_blocks)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, d_out))

    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks:
            h = h + b(h)
        return self.out(h)


def scaled_rows(cfg, split, xs, ys):
    x, y = load_starforge_split(cfg.starforge_root, split, cfg.x_col_names, cfg.y_col_names, cfg.data_temp_dir)
    xo = np.empty(x.shape, np.float32)
    yo = np.empty(y.shape, np.float32)
    for s in range(0, len(x), 1 << 20):
        xo[s:s + (1 << 20)] = xs.transform(np.asarray(x[s:s + (1 << 20)], np.float64))
        yo[s:s + (1 << 20)] = ys.transform(np.asarray(y[s:s + (1 << 20)], np.float64))
    return xo, yo


def train():
    cfg = load_config(CFG)
    dev = resolve_device(cfg.device)
    torch.manual_seed(0)
    os.makedirs(OUT, exist_ok=True)
    _, xs, ys = load_regressor(os.path.join(cfg.OUT, "stage2_regression", "model_regression.pt"), "cpu")
    t0 = time()
    xt, yt = scaled_rows(cfg, "train", xs, ys)
    xv, yv = scaled_rows(cfg, "val", xs, ys)
    rv = np.random.default_rng(0).choice(len(xv), 200_000, replace=False)
    xv, yv = torch.as_tensor(xv[rv]).to(dev), torch.as_tensor(yv[rv]).to(dev)
    y_sd = torch.as_tensor(ys.coeffs["w_inv"] if "w_inv" in ys.coeffs else np.ones(yt.shape[1]),
                           dtype=torch.float32, device=dev).flatten()
    print(f"loaded {len(xt)} train rows in {time() - t0:.0f}s", flush=True)
    model = Emulator(xt.shape[1], yt.shape[1]).to(dev)
    steps, bs = 40000, 8192
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.03)
    g = np.random.default_rng(1)
    best = math.inf
    for it in range(steps):
        idx = np.sort(g.integers(0, len(xt), bs))
        xb, yb = torch.as_tensor(xt[idx]).to(dev), torch.as_tensor(yt[idx]).to(dev)
        loss = (model(xb) - yb).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (it + 1) % 2000 == 0:
            model.eval()
            with torch.no_grad():
                e = torch.cat([model(xv[s:s + 50000]) - yv[s:s + 50000] for s in range(0, len(xv), 50000)])
            model.train()
            dex = (e * y_sd).square().mean(0).sqrt()          # physical log10 I per band
            v = e.square().mean().item()
            print(f"step {it + 1} | train {loss.item():.2e} | val {v:.2e} | val RMS dex: far-IR "
                  f"{dex[N_MIR:].square().mean().sqrt():.4f} mid-IR {dex[:N_MIR].square().mean().sqrt():.4f} "
                  f"| max band {dex.max():.4f} | {time() - t0:.0f}s", flush=True)
            if v < best:
                best = v
                torch.save({"state": model.state_dict(), "per_band_dex": dex.cpu().numpy()},
                           os.path.join(OUT, "emulator.pt"))


@torch.no_grad()
def diagnose(models):
    cfg = load_config(CFG)
    dev = resolve_device(cfg.device)
    _, xs, ys = load_regressor(os.path.join(cfg.OUT, "stage2_regression", "model_regression.pt"), "cpu")
    ck = torch.load(os.path.join(OUT, "emulator.pt"), map_location=dev)
    emu = Emulator().to(dev).eval()
    emu.load_state_dict(ck["state"])

    def predict(x_phys):                    # (..., 128) physical -> (..., 38) physical log10 I
        sh = x_phys.shape
        xs_ = xs.transform(x_phys.reshape(-1, sh[-1]).astype(np.float64)).astype(np.float32)
        out = []
        for s in range(0, len(xs_), 200_000):
            out.append(emu(torch.as_tensor(xs_[s:s + 200_000], device=dev)).cpu().numpy())
        return ys.inverse_transform(np.concatenate(out).astype(np.float64)).reshape(*sh[:-1], -1)

    def rms(d, band):
        sl = slice(N_MIR, None) if band == "far" else slice(0, N_MIR)
        return np.sqrt((d[..., sl] ** 2).mean(-1))

    print("emulator held-out error per band [dex]:", np.round(ck["per_band_dex"], 4).tolist())
    lines = []
    for nm, d in (m.split("=", 1) for m in models):
        z = np.load(os.path.join(d, "spatial", "eval", "posterior_summary.npz"))
        yo = z["y_obs"].astype(np.float64)                                # (P, 38)
        res_t = predict(z["x_true"]) - yo
        res_m = predict(z["x_mean"]) - yo
        res_s = predict(z["samples"].astype(np.float64)) - yo[:, None]    # (P, S, 38)
        for band in ("far", "mid"):
            et, em, es = rms(res_t, band), rms(res_m, band), rms(res_s, band)
            rank = ((es < et[:, None]).mean(1) + 0.5 * (es == et[:, None]).mean(1))
            lines.append(f"{nm:28s} {band}-IR | misfit RMS [dex]: truth {np.sqrt((et ** 2).mean()):.4f}  "
                         f"post. mean {np.sqrt((em ** 2).mean()):.4f}  draws {np.sqrt((es ** 2).mean()):.4f} "
                         f"(median per sightline {np.median(es):.4f} vs truth {np.median(et):.4f}) | truth rank among "
                         f"draws: mean {rank.mean():.3f}, truth better than all draws {np.mean(rank == 0):.3f}")
            print(lines[-1], flush=True)
    with open(os.path.join(OUT, "diagnostic.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train()
    else:
        diagnose(sys.argv[2:])
