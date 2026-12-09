"""Test-time augmentation (TTA) of the stage-2 mean mu: predict mu for the 8 rotations / mirror images of each val16
map, transform each prediction back, and average. Compares plain mu and TTA mu against the truth on whole maps
(all 4096 sightlines) and on the 160 comparison pixels per map.

Transforms are applied in physical units, exactly like spatial_data.dihedral_augment (mirror the columns first, then
rot90 by k): spin-2 pairs (cos 2psi, sin 2psi) / (Q/I, U/I) get s -> -s under the mirror and (c, s) -> (-c, -s) under
an odd number of 90-deg rotations.

Usage: python tools/tta_mu.py [--config configs/bfield/bbase.py]  (default configs/base.py, density / temperature)
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from common import load_config, resolve_device                     # noqa: E402
from data import spin2_index_pairs                                 # noqa: E402
from spatial_data import load_starforge_maps                       # noqa: E402
from stage2_regression import load_regressor                       # noqa: E402

N = 64


def transform(a, k, m, pairs, inverse=False):
    """a (64, 64, d) physical; forward: mirror (if m) then rot90 k; inverse: rot90 -k then mirror."""
    a = a.copy()
    ci = [p[0] for p in pairs]
    si = [p[1] for p in pairs]

    def mirror(v):
        v = v[:, ::-1].copy()
        if si:
            v[..., si] = -v[..., si]
        return v

    def rot(v, kk):
        v = np.rot90(v, kk, axes=(0, 1)).copy()
        if kk % 2 and ci:
            v[..., ci + si] = -v[..., ci + si]
        return v

    if not inverse:
        if m:
            a = mirror(a)
        return rot(a, k) if k else a
    if k:
        a = rot(a, -k)
    return mirror(a) if m else a


def psi(c, s):
    return 0.5 * np.degrees(np.arctan2(s, c))


def ang(a, b):
    return np.abs((a - b + 90.0) % 180.0 - 90.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.py")
    a = ap.parse_args()
    cfg = load_config(a.config)
    dev = resolve_device(cfg.device)
    bfield = len(cfg.x_col_names) == 4 * N
    reg, xs, ys = load_regressor(os.path.join(cfg.OUT, "stage2_regression", "model_regression.pt"), dev)
    xp = spin2_index_pairs(cfg.x_col_names, getattr(cfg, "x_spin2_pairs", ()))
    yp = spin2_index_pairs(cfg.y_col_names, getattr(cfg, "y_spin2_pairs", ()))
    ref = np.load(cfg.reference_selection)
    maps = ref["maps"]
    n_pix = len(ref["test_index"]) // len(maps)
    xm, ym, _ = load_starforge_maps(cfg.starforge_root, str(ref["split"]), cfg.x_col_names, cfg.y_col_names,
                                    cfg.data_temp_dir)
    res = {"plain": [], "tta": []}
    truth_all, pix_all = [], []
    for mi, m in enumerate(maps):
        y = np.asarray(ym[m], dtype=np.float64)
        t = np.asarray(xm[m], dtype=np.float64)
        preds = []
        for k in range(4):
            for mm in range(2):
                yt = transform(y, k, mm, yp)
                ysc = torch.as_tensor(ys.transform(yt.reshape(-1, y.shape[-1])).astype(np.float32), device=dev)
                with torch.no_grad():
                    mu = reg(ysc, (N, N)).cpu().numpy().astype(np.float64)
                mu = xs.inverse_transform(mu).reshape(N, N, -1)
                preds.append(transform(mu, k, mm, xp, inverse=True))
        res["plain"].append(preds[0])
        res["tta"].append(np.mean(preds, 0))
        truth_all.append(t)
        pix_all.append(ref["test_index"][mi * n_pix:(mi + 1) * n_pix] - m * N * N)
        print(f"map {mi + 1}/{len(maps)}", flush=True)
    T = np.stack(truth_all).reshape(len(maps), N * N, -1)
    P = {k: np.stack(v).reshape(len(maps), N * N, -1) for k, v in res.items()}
    sl = [slice(i * N, (i + 1) * N) for i in range(T.shape[-1] // N)]

    def report(name, sel):
        t = np.stack([T[i][sel[i]] for i in range(len(maps))])
        out = {}
        for k, p in P.items():
            p = np.stack([p[i][sel[i]] for i in range(len(maps))])
            if bfield:
                e = ang(psi(p[..., sl[0]], p[..., sl[1]]), psi(t[..., sl[0]], t[..., sl[1]]))
                per_map = [np.sqrt(((p[i][:, sl[3]] - t[i][:, sl[3]]) ** 2).mean()) for i in range(len(maps))]
                out[k] = dict(psi_med=np.median(e), psi_mean=e.mean(),
                              sin2g=np.sqrt(((p[..., sl[2]] - t[..., sl[2]]) ** 2).mean()),
                              logB=np.sqrt(((p[..., sl[3]] - t[..., sl[3]]) ** 2).mean()), per_map=np.array(per_map))
            else:
                mse = [((p[i] - t[i]) ** 2) for i in range(len(maps))]
                out[k] = dict(dens=np.sqrt(np.mean([q[:, sl[0]].mean() for q in mse])),
                              temp=np.sqrt(np.mean([q[:, sl[1]].mean() for q in mse])),
                              per_map=np.array([q.mean() for q in mse]))
        print(f"\n== {name}")
        for k, d in out.items():
            print(f"  {k:5s} " + "  ".join(f"{a} {b:.4f}" for a, b in d.items() if a != "per_map"))
        better = (out["tta"]["per_map"] < out["plain"]["per_map"]).sum()
        keys = [q for q in out["plain"] if q != "per_map"]
        print("  change " + "  ".join(f"{q} {out['tta'][q] / out['plain'][q] - 1:+.2%}" for q in keys)
              + f"  | maps better {better}/{len(maps)}" + (" (log|B|)" if bfield else " (overall MSE)"))

    report("whole maps (4096 sightlines each)", [np.arange(N * N)] * len(maps))
    report("160 comparison pixels per map", pix_all)


if __name__ == "__main__":
    main()
