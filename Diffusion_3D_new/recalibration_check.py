"""Post-hoc recalibration of the spatial fine-tunes: can widening the posterior fix their overconfidence?

For every evaluated model (spatial_eval_starforge.py output, posterior_summary.npz with its stored draws) each draw is
moved away from the posterior mean by a factor s, separately for density and temperature:
    x' = mean + s * (x - mean)
The posterior mean (hence the RMSE) is unchanged; only the spread changes. s is fitted on half of the 8 test maps so
that the central 68% intervals cover the truth 68% of the time, and checked on the other half (all 70 ways to split
8 maps into 4 + 4). Reported on the held-out halves: 68% coverage, mean |calibration error| over all levels, and the
interval half-width.

Usage: python recalibration_check.py [-o output/spatial_allbands/recalibration]
"""
import argparse
import itertools
import os

import numpy as np

BASE = "output/spatial_allbands"
REF = f"{BASE}/A_p16_full/eval_final/slos"
RUNS = [("original per-pixel model", REF)] + [
    (f"{r} {e.replace('eval_', '')}", f"{BASE}/{r}/{e}/spatial")
    for r in ["A_p16_full", "B_p16_frozen", "C_map64_full", "D_map64_frozen"] for e in ["eval_epoch10", "eval_final"]] + [
    (f"{r} {e.replace('eval_', '')}", f"{BASE}/{r}/{e}/spatial")
    for r in ["E_randsize_frozen", "F_multiscale_frozen", "G_multiscale_global_frozen"]
    for e in ["eval_epoch0010", "eval_epoch0020", "eval_final"]]
N = 64
LEVELS = np.array(sorted(set(np.round(np.linspace(0.05, 0.95, 19), 2)) | {0.68}))


def prep(samples, truth):
    """Everything coverage needs, computed once: for each level L the central-interval bounds relative to the mean,
    and the truth relative to the mean. Widening the draws by s around the mean widens these bounds by s, so
    truth is inside the widened interval  <=>  lo_L <= (truth - mean) / s <= hi_L."""
    m = samples.mean(1)
    q = np.quantile(samples, np.concatenate([0.5 - LEVELS / 2, 0.5 + LEVELS / 2]), axis=1) - m[None]
    return {"lo": q[:len(LEVELS)], "hi": q[len(LEVELS):], "r": truth - m}


def coverage(p, s, sel=slice(None), level_idx=None):
    """Coverage of the central intervals after widening by s, for all levels (or one), on pixels `sel`."""
    r = p["r"][sel] / s
    ids = range(len(LEVELS)) if level_idx is None else [level_idx]
    return np.array([((r >= p["lo"][i][sel]) & (r <= p["hi"][i][sel])).mean() for i in ids])


I68 = int(np.argmin(np.abs(LEVELS - 0.68)))


def fit_s(p, sel, target=0.68):
    """Bisection on s so that the 68% coverage on pixels `sel` equals `target` (coverage grows with s)."""
    lo, hi = 0.3, 4.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if coverage(p, mid, sel, I68)[0] < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default=f"{BASE}/recalibration")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ref = np.load(os.path.join(REF, "eval", "posterior_summary.npz"))
    idx = ref["test_index"]
    maps = idx // 4096
    umaps = np.unique(maps)
    splits = list(itertools.combinations(range(len(umaps)), len(umaps) // 2))
    lines = [f"{len(umaps)} test maps x {len(idx) // len(umaps)} pixels; s fitted on 4 maps, checked on the other 4, "
             f"all {len(splits)} splits; draws widened around the posterior mean (RMSE unchanged)", "",
             f"{'model':32s} {'qty':4s} {'RMSE':>6s} | {'raw cov68':>9s} {'raw cal':>7s} {'raw hw':>6s} | "
             f"{'s (median, range)':>18s} | {'held-out cov68':>14s} {'held-out cal':>12s} {'new hw':>6s}"]
    for name, path in RUNS:
        d = np.load(os.path.join(path, "eval", "posterior_summary.npz"))
        assert np.array_equal(d["test_index"], idx), name
        samp, truth = d["samples"].astype(np.float64), d["x_true"]
        for q, sl in [("rho", slice(0, N)), ("T", slice(N, 2 * N))]:
            S, t = samp[:, :, sl], truth[:, sl]
            p = prep(S, t)
            rmse = np.sqrt((p["r"] ** 2).mean())
            raw = coverage(p, 1.0)
            raw_cov, raw_cal = raw[I68], np.mean(np.abs(raw - LEVELS))
            raw_hw = np.median(p["hi"][I68] - p["lo"][I68]) / 2
            ss, cov, cal = [], [], []
            for sp in splits:
                fit = np.isin(maps, umaps[list(sp)])
                s = fit_s(p, fit)
                c = coverage(p, s, ~fit)
                ss.append(s); cov.append(c[I68]); cal.append(np.mean(np.abs(c - LEVELS)))
            lines.append(f"{name:32s} {q:4s} {rmse:6.3f} | {raw_cov:9.3f} {raw_cal:7.3f} {raw_hw:6.3f} | "
                         f"{np.median(ss):5.2f} ({np.min(ss):.2f}-{np.max(ss):.2f}) | "
                         f"{np.mean(cov):7.3f} +-{np.std(cov):.3f} {np.mean(cal):8.3f}     {raw_hw * np.median(ss):6.3f}")
        print(lines[-2]); print(lines[-1], flush=True)
    open(os.path.join(a.out, "summary.txt"), "w").write("\n".join(lines) + "\n")
    print(os.path.join(a.out, "summary.txt"))


if __name__ == "__main__":
    main()
