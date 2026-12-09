"""Train a conditional FFF with reproducible splits and resumable checkpoints."""
from __future__ import annotations

import argparse
import copy
import csv
import math
import shutil
import time
from pathlib import Path

import torch

from data import build_data
from loss import energy_score, fff_loss
from model import ConditionalFreeFormFlow
from utils import atomic_torch_save, load_config, resolve_device, seed_everything, torch_load


def learning_rate(epoch: int, cfg) -> float:
    if epoch < cfg.warmup_epochs:
        return cfg.learning_rate * (epoch + 1) / cfg.warmup_epochs
    progress = (epoch - cfg.warmup_epochs) / max(cfg.epochs - cfg.warmup_epochs - 1, 1)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return cfg.min_learning_rate + cosine * (cfg.learning_rate - cfg.min_learning_rate)


def random_batch(x, y, size: int, generator: torch.Generator):
    idx = torch.randint(len(x), (size,), generator=generator, device=x.device)
    return x[idx], y[idx]


def run_epoch(model, x, y, cfg, optimizer, generator, training: bool):
    model.train(training)
    totals = {key: 0.0 for key in
              ("loss", "nll", "reconstruction", "conditional", "z_rms")}
    steps = cfg.steps_per_epoch if training else max(1, math.ceil(len(x) / cfg.batch_size))
    order = None
    if training and getattr(cfg, "full_pass", False):
        order = torch.randperm(len(x), device=x.device, generator=generator)
        steps = math.ceil(len(x) / cfg.batch_size)
    probe_generator = None
    if not training:
        probe_generator = torch.Generator(device=x.device).manual_seed(
            getattr(cfg, "validation_seed", 20261123))
    count = 0
    for step in range(steps):
        if training:
            if order is None:
                xb, yb = random_batch(x, y, cfg.batch_size, generator)
            else:
                indices = order[step * cfg.batch_size:(step + 1) * cfg.batch_size]
                xb, yb = x[indices], y[indices]
            optimizer.zero_grad(set_to_none=True)
        else:
            lo, hi = step * cfg.batch_size, min((step + 1) * cfg.batch_size, len(x))
            xb, yb = x[lo:hi], y[lo:hi]
        # The FFF estimator itself requires autograd during validation too.
        metrics = fff_loss(
            model, xb, yb, cfg.reconstruction_beta, cfg.hutchinson_samples,
            generator=probe_generator,
            conditional_weight=getattr(cfg, "conditional_weight", 0.0),
            conditional_margin=getattr(cfg, "conditional_margin", 1.0))
        weight = getattr(cfg, "energy_weight", 0.0)
        if weight:
            with torch.set_grad_enabled(training):
                score = energy_score(model, xb, yb, probe_generator)
                metrics["energy"] = score
                totals.setdefault("energy", 0.0)
                metrics["loss"] = metrics["loss"] + weight * score
        center_weight = getattr(cfg, "center_weight", 0.0)
        if center_weight:
            with torch.set_grad_enabled(training):
                center = model.decode(torch.zeros_like(xb), yb)
                metrics["loss"] = metrics["loss"] + center_weight * (center - xb).square().mean()
        if training:
            metrics["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip)
            optimizer.step()
        count += len(xb)
        for key in totals:
            totals[key] += len(xb) * metrics[key].detach().item()
    return {key: value / count for key, value in totals.items()}


def checkpoint(model, optimizer, epoch, val, data, cfg):
    return {
        "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch, "val_metrics": val, "model_settings": cfg.model,
        "x_scaler": data["x_scaler"].state_dict(), "y_scaler": data["y_scaler"].state_dict(),
        "bounds": data["bounds"], "x_col_names": cfg.x_col_names,
        "y_col_names": cfg.y_col_names,
    }


def main(config_path: str, resume: str | None = None):
    cfg = load_config(config_path)
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, output / Path(config_path).name)
    device = resolve_device(cfg.device)
    seed_everything(cfg.weight_seed)
    data = build_data(cfg)
    train_x, train_y = (v.to(device) for v in data["train"])
    val_x, val_y = (v.to(device) for v in data["val"])
    model = ConditionalFreeFormFlow(**cfg.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                                  weight_decay=cfg.weight_decay)
    start, best, stale = 0, float("inf"), 0
    if resume:
        saved = torch_load(resume, device)
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        start = saved["epoch"] + 1
        best = saved.get("best_val_loss", saved["val_metrics"]["loss"])
    print(f"device={device} train={len(train_x):,} val={len(val_x):,} "
          f"parameters={sum(p.numel() for p in model.parameters()):,}", flush=True)
    generator = torch.Generator(device=device).manual_seed(cfg.train_seed)
    log_path = output / "losses.csv"
    if start == 0:
        with log_path.open("w", newline="") as handle:
            csv.writer(handle).writerow(["epoch", "train_loss", "val_loss", "train_nll",
                                         "val_nll", "train_reconstruction", "val_reconstruction",
                                         "train_conditional", "val_conditional",
                                         "z_rms", "lr", "seconds"] + (["train_energy", "val_energy"] if getattr(cfg, "energy_weight", 0) else []))
    for epoch in range(start, cfg.epochs):
        begin = time.time()
        lr = learning_rate(epoch, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        train = run_epoch(model, train_x, train_y, cfg, optimizer, generator, True)
        val = run_epoch(model, val_x, val_y, cfg, optimizer, generator, False)
        row = [epoch, train["loss"], val["loss"], train["nll"], val["nll"],
               train["reconstruction"], val["reconstruction"],
               train["conditional"], val["conditional"], val["z_rms"], lr,
               time.time() - begin]
        seconds = row[-1]
        if "energy" in val:
            row.extend([train["energy"], val["energy"]])
        with log_path.open("a", newline="") as handle:
            csv.writer(handle).writerow(row)
        state = checkpoint(model, optimizer, epoch, val, data, cfg)
        selection = val.get("energy", val["loss"])
        improved = selection < best - cfg.best_min_delta
        state["best_val_loss"] = selection if improved else best
        atomic_torch_save(state, output / "model_fff_last.pt")
        if improved:
            best, stale = selection, 0
            atomic_torch_save(state, output / "model_fff_best.pt")
        else:
            stale += 1
        print(f"epoch {epoch:03d} train={train['loss']:.5f} val={val['loss']:.5f} "
              f"recon={val['reconstruction']:.3e} z_rms={val['z_rms']:.3f} "
              f"cond={val['conditional']:.3e} "
              f"lr={lr:.2e} score={selection:.5f} time={seconds:.1f}s", flush=True)
        if stale >= cfg.early_stopping_patience:
            print(f"early stopping; best validation loss={best:.6f}", flush=True)
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", default="config_starforge_slos.py")
    parser.add_argument("--resume")
    args = parser.parse_args()
    main(args.config, args.resume)

