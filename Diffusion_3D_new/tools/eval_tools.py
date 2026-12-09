"""Posterior evaluation statistics.

Re-implements, from scratch, the exact statistical definitions used by
cINN_SCOOP's `tools/test_tools.py` so that numbers are directly comparable
between the cINN and the EDM diffusion model:

- Calibration error: empirical coverage of the central credible interval at
  a grid of nominal confidence levels, minus the nominal confidence.
- NRMSE: RMSE normalized by the training-set parameter range (max - min).
- Posterior width (u68): width of the 68% central credible interval,
  normalized by the training-set parameter range.

None of these require the model's exact density -- only posterior samples --
so they apply equally well to a diffusion model as to an exact-likelihood
flow.
"""
from typing import Tuple

import numpy as np
from scipy.stats import gaussian_kde


def calibration_curve(
    posterior_samples: np.ndarray, x_true: np.ndarray, n_steps: int = 100
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    posterior_samples: (n_queries, n_resamp, x_dim)
    x_true: (n_queries, x_dim)

    Returns (confidences, coverage, calibration_error), each shaped
    (n_steps,) / (n_steps, x_dim) / (n_steps, x_dim).
    """
    n_queries, n_resamp, x_dim = posterior_samples.shape
    confidences = np.linspace(0.01, 0.99, n_steps)
    lo_q = 0.5 * (1 - confidences)
    hi_q = 0.5 * (1 + confidences)
    q_levels = np.concatenate([lo_q, hi_q])

    coverage_sum = np.zeros((n_steps, x_dim))
    for n in range(n_queries):
        q_vals = np.quantile(posterior_samples[n], q_levels, axis=0)  # (2*n_steps, x_dim)
        lo, hi = q_vals[:n_steps], q_vals[n_steps:]
        inside = (x_true[n][None, :] >= lo) & (x_true[n][None, :] <= hi)
        coverage_sum += inside

    coverage = coverage_sum / n_queries
    calib_err = coverage - confidences[:, None]
    return confidences, coverage, calib_err


def kde_map_estimate(samples_1d: np.ndarray, grid_res: int = 256) -> float:
    kde = gaussian_kde(samples_1d)
    lo, hi = samples_1d.min(), samples_1d.max()
    grid = np.linspace(lo, hi, grid_res)
    dens = kde(grid)
    return float(grid[np.argmax(dens)])


def map_estimates(posterior_samples: np.ndarray, grid_res: int = 256) -> np.ndarray:
    """posterior_samples: (n_queries, n_resamp, x_dim) -> (n_queries, x_dim) MAP estimates."""
    n_queries, _, x_dim = posterior_samples.shape
    maps = np.zeros((n_queries, x_dim))
    for n in range(n_queries):
        for d in range(x_dim):
            maps[n, d] = kde_map_estimate(posterior_samples[n, :, d], grid_res=grid_res)
    return maps


def nrmse(x_pred: np.ndarray, x_true: np.ndarray, param_range: np.ndarray) -> np.ndarray:
    rmse = np.sqrt(np.mean((x_pred - x_true) ** 2, axis=0))
    return rmse / param_range


def posterior_width_u68(posterior_samples: np.ndarray, param_range: np.ndarray) -> np.ndarray:
    """Returns (n_queries, x_dim) array of 68%-CI widths, normalized by param_range."""
    lo = np.quantile(posterior_samples, 0.16, axis=1)
    hi = np.quantile(posterior_samples, 0.84, axis=1)
    return (hi - lo) / param_range[None, :]
