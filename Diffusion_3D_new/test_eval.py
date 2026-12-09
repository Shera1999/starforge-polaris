"""Final evaluation on test maps (no test data used for any choice): for each model, the widening factor s (density,
temperature) is fitted on its 16 validation maps (eval_val16) so that its central 68% intervals cover the truth 68% of
the time; the model is then scored once on test maps: RMSE of the posterior mean, raw and recalibrated 68% coverage,
calibration error over levels 5-95%, recalibrated 68% half-width, line-of-sight totals from the raw samples, and the
paired RMSE change relative to the first model with a bootstrap over maps.
Several test eval dirs can be pooled with '+'.

Usage: python test_eval.py NAME=VAL_DIR,TEST_DIR[+TEST_DIR2] [...] [-o OUT]
"""
import argparse
import os

import numpy as np

import recalibration_check as R

N = 64
QTY = [("density", slice(0, N), "dex"), ("temperature", slice(N, 2 * N), "K")]


def load(dirs):
    S, t, m = [], [], []
    for d in dirs.split("+"):
        z = np.load(os.path.join(d, "spatial", "eval", "posterior_summary.npz"))
        S.append(z["samples"].astype(np.float64)); t.append(z["x_true"])
        m.append(np.array([f"{z['split']}{i}" for i in z["test_index"] // 4096]))
    return np.concatenate(S), np.concatenate(t), np.concatenate(m)


def integrated(x):
    rho = 10.0 ** x[..., :N]
    return np.log10(rho.sum(-1)), (rho * x[..., N:]).sum(-1) / rho.sum(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    L, means, ref = [], {}, None
    for spec in a.runs:
        name, dirs = spec.split("=", 1)
        vdir, tdir = dirs.split(",")
        Sv, tv, _ = load(vdir)
        S, t, maps = load(tdir)
        if ref is None:
            ref = (t, maps)
            L.append(f"{len(np.unique(maps))} test maps x {len(t) // len(np.unique(maps))} pixels, {S.shape[1]} draws\n")
        assert np.array_equal(t, ref[0]), f"{name}: different test pixels"
        means[name] = S.mean(1)
        L.append(f"== {name}")
        for q, sl, unit in QTY:
            s = R.fit_s(R.prep(Sv[:, :, sl], tv[:, sl]), slice(None))
            p = R.prep(S[:, :, sl], t[:, sl])
            raw, rec = R.coverage(p, 1.0), R.coverage(p, s)
            hw = np.median(p["hi"][R.I68] - p["lo"][R.I68]) / 2 * s
            L.append(f"  {q:11s} RMSE {np.sqrt((p['r'] ** 2).mean()):.4f} {unit:3s} | s(val) {s:.2f} | 68% cov raw "
                     f"{raw[R.I68]:.3f} -> recal {rec[R.I68]:.3f} | calib err raw {np.mean(np.abs(raw - R.LEVELS)):.3f}"
                     f" -> recal {np.mean(np.abs(rec - R.LEVELS)):.3f} | recal 68% half-width {hw:.3f}")
        ct, tt = integrated(t)
        cs, ts = integrated(S)
        L.append(f"  from raw samples: column RMSE {np.sqrt(np.mean((np.median(cs, 1) - ct) ** 2)):.4f} dex | "
                 f"mass-weighted T RMSE {np.sqrt(np.mean((np.median(ts, 1) - tt) ** 2)):.4f} K")
    t, maps = ref
    um = np.unique(maps)
    rng = np.random.default_rng(0)
    base = a.runs[0].split("=")[0]
    L.append(f"\nRMSE change vs {base} (bootstrap over {len(um)} test maps)")
    for spec in a.runs[1:]:
        name = spec.split("=")[0]
        for q, sl in [("overall", slice(None))] + [(q, sl) for q, sl, _ in QTY]:
            e0 = np.array([((means[base][maps == u][:, sl] - t[maps == u][:, sl]) ** 2).mean() for u in um])
            e1 = np.array([((means[name][maps == u][:, sl] - t[maps == u][:, sl]) ** 2).mean() for u in um])
            f = lambda i: np.sqrt(e1[i].mean() / e0[i].mean()) - 1
            bs = [f(rng.integers(0, len(um), len(um))) for _ in range(5000)]
            L.append(f"  {name:20s} {q:11s} {100 * f(np.arange(len(um))):+.1f}% "
                     f"[{100 * np.percentile(bs, 2.5):+.1f}, {100 * np.percentile(bs, 97.5):+.1f}]  "
                     f"maps better {(e1 < e0).sum()}/{len(um)}")
    txt = "\n".join(L) + "\n"
    print(txt)
    open(os.path.join(a.out, "summary.txt"), "w").write(txt)


if __name__ == "__main__":
    main()
