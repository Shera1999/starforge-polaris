"""Data extraction and cINN-compatible deterministic splitting."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scaling import StandardScaler


def _cache_key(path: Path, x_cols: list[str], y_cols: list[str]) -> str:
    if path.is_dir():
        files = sorted(path.glob("*.parquet"))
        fingerprint = [(item.name, item.stat().st_size, item.stat().st_mtime_ns)
                       for item in files]
    else:
        stat = path.stat()
        fingerprint = [(path.name, stat.st_size, stat.st_mtime_ns)]
    payload = [str(path.resolve()), fingerprint, x_cols, y_cols]
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()[:16]


def load_arrays(path: str, x_cols: list[str], y_cols: list[str], cache_dir: str):
    """Read only requested columns; cache the extracted dense arrays."""
    source, cache = Path(path), Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    tag = _cache_key(source, x_cols, y_cols)
    xp, yp = cache / f"{source.stem}_{tag}_x.npy", cache / f"{source.stem}_{tag}_y.npy"
    if xp.exists() and yp.exists():
        return np.load(xp, mmap_mode="r"), np.load(yp, mmap_mode="r")
    columns = x_cols + y_cols
    frame = (pd.read_parquet(source, columns=columns)
             if source.is_dir() or source.suffix == ".parquet"
             else pd.read_csv(source, usecols=columns))
    x = frame[x_cols].to_numpy(np.float32)
    y = frame[y_cols].to_numpy(np.float32)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Selected data contain NaN or infinite values")
    np.save(xp, x)
    np.save(yp, y)
    return x, y


def split_indices(n: int, test_size: int, val_size: int, seed: int):
    """Match the legacy np.random.seed + np.random.shuffle row permutation."""
    if test_size + val_size >= n:
        raise ValueError(f"test_size + val_size must be < n ({n})")
    idx = np.arange(n)
    np.random.RandomState(seed).shuffle(idx)
    return {
        "test": idx[:test_size],
        "val": idx[test_size:test_size + val_size],
        "train": idx[test_size + val_size:],
    }


def _fit_scaler_chunked(array, indices, chunk_size=100_000):
    total = np.zeros(array.shape[1], dtype=np.float64)
    square = np.zeros(array.shape[1], dtype=np.float64)
    lower = np.full(array.shape[1], np.inf)
    upper = np.full(array.shape[1], -np.inf)
    for start in range(0, len(indices), chunk_size):
        values = np.asarray(array[indices[start:start + chunk_size]], dtype=np.float64)
        total += values.sum(0); square += np.square(values).sum(0)
        lower = np.minimum(lower, values.min(0)); upper = np.maximum(upper, values.max(0))
    mean = total / len(indices)
    scale = np.sqrt(np.maximum(square / len(indices) - mean ** 2, 1e-16))
    scaler = StandardScaler(); scaler.mean = mean; scaler.scale = scale
    return scaler, lower, upper


def _scaled_tensors(x, y, indices, x_scaler, y_scaler, chunk_size=100_000):
    tx = torch.empty((len(indices), x.shape[1]), dtype=torch.float32)
    ty = torch.empty((len(indices), y.shape[1]), dtype=torch.float32)
    for start in range(0, len(indices), chunk_size):
        ids = indices[start:start + chunk_size]
        stop = start + len(ids)
        tx[start:stop] = torch.from_numpy(
            x_scaler.transform(np.asarray(x[ids])).astype(np.float32))
        ty[start:stop] = torch.from_numpy(
            y_scaler.transform(np.asarray(y[ids])).astype(np.float32))
    return tx, ty


def build_data(cfg) -> dict:
    split_paths = getattr(cfg, "data_splits", None)
    if split_paths:
        arrays = {
            name: load_arrays(path, cfg.x_col_names, cfg.y_col_names, cfg.cache_dir)
            for name, path in split_paths.items()
        }
        train_x, train_y = arrays["train"]
        train_idx = np.arange(len(train_x))
        limit = getattr(cfg, "train_size", None)
        if limit is not None and limit < len(train_idx):
            train_idx = np.random.RandomState(cfg.split_seed).choice(len(train_x), limit, replace=False)
        x_scaler, lower, upper = _fit_scaler_chunked(train_x, train_idx)
        y_scaler, _, _ = _fit_scaler_chunked(train_y, train_idx)
        bounds = {"lower": lower, "upper": upper}

        # Preserve the family-safe split, while deterministically limiting the
        # validation/test row counts to keep repeated evaluation tractable.
        rng = np.random.RandomState(cfg.split_seed)
        indices = {"train": train_idx}
        for name, limit_name in (("val", "val_size"), ("test", "test_size")):
            count = min(len(arrays[name][0]), getattr(cfg, limit_name))
            indices[name] = rng.permutation(len(arrays[name][0]))[:count]

        scaled = {
            name: _scaled_tensors(arrays[name][0], arrays[name][1], indices[name],
                                  x_scaler, y_scaler)
            for name in ("train", "val", "test")
        }
        return {**scaled, "indices": indices, "x_scaler": x_scaler,
                "y_scaler": y_scaler, "bounds": bounds}

    cached_x = getattr(cfg, "cached_x_path", None)
    cached_y = getattr(cfg, "cached_y_path", None)
    if cached_x and cached_y and Path(cached_x).exists() and Path(cached_y).exists():
        x, y = np.load(cached_x, mmap_mode="r"), np.load(cached_y, mmap_mode="r")
        if x.shape != (y.shape[0], len(cfg.x_col_names)) or y.shape[1] != len(cfg.y_col_names):
            raise ValueError("Configured cached arrays do not match the requested STARFORGE columns")
        print(f"data: using exact diffusion cache {cached_x} / {cached_y}", flush=True)
    else:
        x, y = load_arrays(cfg.data_path, cfg.x_col_names, cfg.y_col_names, cfg.cache_dir)
    indices = split_indices(len(x), cfg.test_size, cfg.val_size, cfg.split_seed)
    # Sampling a common permutation is joint-equivalent to the two same-seed
    # shuffles used in cINN_SCOOP, without copying the full arrays twice.
    train_idx = indices["train"]
    x_scaler, lower, upper = _fit_scaler_chunked(x, train_idx)
    y_scaler, _, _ = _fit_scaler_chunked(y, train_idx)
    bounds = {"lower": lower, "upper": upper}

    def scaled(which: str):
        return _scaled_tensors(x, y, indices[which], x_scaler, y_scaler)

    return {"train": scaled("train"), "val": scaled("val"), "test": scaled("test"),
            "indices": indices, "x_scaler": x_scaler, "y_scaler": y_scaler,
            "bounds": bounds}

