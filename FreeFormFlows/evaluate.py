"""Posterior sampling and model-agnostic SBI diagnostics."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import build_data
from model import ConditionalFreeFormFlow
from scaling import StandardScaler
from utils import load_config, resolve_device, torch_load


@torch.no_grad()
def draw_samples(model, conditions, count, batch_size, seed):
    generator = torch.Generator(device=conditions.device).manual_seed(seed)
    result = []
    for condition in conditions:
        chunks = []
        remaining = count
        while remaining:
            n = min(batch_size, remaining)
            chunks.append(model.sample(condition, n, generator).cpu())
            remaining -= n
        result.append(torch.cat(chunks))
    return torch.stack(result).numpy()


def diagnostics(samples, truth, bounds, levels):
    median = np.median(samples, axis=1)
    mean = np.mean(samples, axis=1)
    residual = median - truth
    dynamic_range = np.maximum(bounds["upper"] - bounds["lower"], 1e-12)
    ranks = (samples < truth[:, None, :]).mean(axis=1)
    result = {
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "nrmse": float(np.mean(np.sqrt(np.mean(residual ** 2, axis=0)) / dynamic_range)),
        "mae": float(np.mean(np.abs(residual))),
        "mean_bias": float(np.mean(mean - truth)),
        "posterior_width_68": float(np.mean(np.quantile(samples, .84, 1) - np.quantile(samples, .16, 1))),
        "rank_cvm": float(np.mean((np.sort(ranks.ravel()) -
                                    (np.arange(ranks.size) + .5) / ranks.size) ** 2)),
    }
    for level in levels:
        lo, hi = np.quantile(samples, [(1-level)/2, (1+level)/2], axis=1)
        result[f"coverage_{level:g}"] = float(np.mean((truth >= lo) & (truth <= hi)))
    n_z = truth.shape[1] // 2
    for name, group in (("density", slice(0, n_z)),
                        ("temperature", slice(n_z, 2*n_z))):
        group_residual = residual[:, group]
        result[f"{name}_rmse"] = float(np.sqrt(np.mean(group_residual ** 2)))
        result[f"{name}_mae"] = float(np.mean(np.abs(group_residual)))
        result[f"{name}_bias"] = float(np.mean(group_residual))
        for level in levels:
            lo, hi = np.quantile(samples[:, :, group],
                                 [(1-level)/2, (1+level)/2], axis=1)
            result[f"{name}_coverage_{level:g}"] = float(
                np.mean((truth[:, group] >= lo) & (truth[:, group] <= hi)))
    return result, median, ranks


def make_plots(samples, truth, median, ranks, output: Path,
               profile_labels=("log density", "log temperature")):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].scatter(truth.ravel(), median.ravel(), s=1, alpha=.15)
    limits = [min(truth.min(), median.min()), max(truth.max(), median.max())]
    axes[0].plot(limits, limits, "k--", lw=1); axes[0].set(xlabel="truth", ylabel="posterior median")
    axes[1].hist((median-truth).ravel(), bins=80, density=True)
    axes[1].set(xlabel="median - truth", ylabel="density")
    axes[2].hist(ranks.ravel(), bins=20, range=(0, 1), density=True)
    axes[2].axhline(1, color="k", ls="--", lw=1); axes[2].set(xlabel="posterior rank", ylabel="density")
    fig.tight_layout(); fig.savefig(output / "posterior_diagnostics.png", dpi=160); plt.close(fig)
    n_z = truth.shape[1] // 2
    fig, axes = plt.subplots(2, min(4, len(truth)), figsize=(12, 6), squeeze=False)
    for column in range(axes.shape[1]):
        for row, sl in enumerate((slice(0, n_z), slice(n_z, 2*n_z))):
            lo, med, hi = np.quantile(samples[column, :, sl], [.16, .5, .84], axis=0)
            axes[row, column].fill_between(np.arange(n_z), lo, hi, alpha=.3)
            axes[row, column].plot(med); axes[row, column].plot(truth[column, sl], "k--", lw=1)
    axes[0, 0].set_ylabel(profile_labels[0]); axes[1, 0].set_ylabel(profile_labels[1])
    fig.tight_layout(); fig.savefig(output / "posterior_profiles.png", dpi=160); plt.close(fig)


def main(config_path, checkpoint_path=None, seed=1234):
    cfg = load_config(config_path)
    device = resolve_device(cfg.device)
    checkpoint_path = checkpoint_path or str(Path(cfg.output_dir) / "model_fff_best.pt")
    saved = torch_load(checkpoint_path, device)
    model = ConditionalFreeFormFlow(**saved["model_settings"]).to(device)
    model.load_state_dict(saved["model_state_dict"]); model.eval()
    data = build_data(cfg)
    test_x, test_y = data["test"]
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(test_x), min(cfg.eval_queries, len(test_x)), replace=False)
    scaled_samples = draw_samples(model, test_y[ids].to(device), cfg.posterior_samples,
                                  cfg.sample_batch_size, seed)
    x_scaler = StandardScaler.from_state_dict(saved["x_scaler"])
    samples = x_scaler.inverse_transform(scaled_samples)
    truth = x_scaler.inverse_transform(test_x[ids].numpy())
    metrics, median, ranks = diagnostics(samples, truth, saved["bounds"], cfg.credible_levels)
    output = Path(cfg.output_dir) / "evaluation"; output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "posterior_samples.npz", samples=samples, truth=truth,
                        test_indices=data["indices"]["test"][ids])
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    with (output / "metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(["metric", "value"]); writer.writerows(metrics.items())
    density_label = ("log dust density" if "_log" in cfg.x_col_names[0]
                     else "dust density")
    temperature_label = ("log temperature" if "_log" in cfg.x_col_names[-1]
                         else "temperature (K)")
    make_plots(samples, truth, median, ranks, output,
               profile_labels=(density_label, temperature_label))
    print(json.dumps(metrics, indent=2)); print(f"saved evaluation to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", default="config_starforge_slos.py")
    parser.add_argument("--checkpoint"); parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(); main(args.config, args.checkpoint, args.seed)

