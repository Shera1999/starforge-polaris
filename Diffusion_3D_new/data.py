"""Data loading and splitting for the SLoS EDM diffusion model.

Standalone re-implementation of the cINN_SCOOP `get_loaders` conventions
(cINN_SCOOP/data.py:196-419), reproducing the *same* held-out test split from
the *same* source CSV so posterior-quality numbers are directly comparable
between the two models:

  1. Read target/observation columns from the CSV in file row order.
  2. `np.random.seed(seed)` + `np.random.shuffle` applied independently (but
     with the same seed) to the parameters and observations arrays, which
     reproduces the identical joint row permutation.
  3. Positional split: test = rows[:test_split], val = the next
     `val_size` rows, train = the remainder.

Only the seed and `test_split` need to match the cINN's SLoS run02 config
(`seed_ts_split=42`, `testsplit=40960`) for the test set to be byte-identical;
`val_size` is free to choose independently.
"""
import hashlib
import json
import os
from time import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

from scaling import Standardize


def _cache_tag(csv_path: str, x_cols: List[str], y_cols: List[str]) -> str:
    stat = os.stat(csv_path)
    signature = {
        "path": os.path.abspath(csv_path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "x_cols": list(x_cols),
        "y_cols": list(y_cols),
    }
    return hashlib.sha256(json.dumps(signature, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def load_raw_arrays(
    csv_path: str,
    x_col_names: List[str],
    y_col_names: List[str],
    cache_dir: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load target/observation columns from the CSV, in file row order.

    Caches extracted arrays as .npy next to `cache_dir`, keyed by a hash of
    the source file identity + requested columns (mirrors cINN_SCOOP's
    caching in data.py:288-306, so re-running the script is fast).
    """
    os.makedirs(cache_dir, exist_ok=True)
    tag = _cache_tag(csv_path, x_col_names, y_col_names)
    base = os.path.basename(csv_path).split(".")[0]
    params_path = os.path.join(cache_dir, f"{base}_{tag}_parameters.npy")
    obs_path = os.path.join(cache_dir, f"{base}_{tag}_observations.npy")

    if os.path.exists(params_path) and os.path.exists(obs_path):
        parameters = np.load(params_path)
        observations = np.load(obs_path)
        return parameters, observations

    t0 = time()
    all_cols = list(x_col_names) + list(y_col_names)
    if csv_path.endswith(".parquet"):
        # Parquet is columnar, so this only reads the requested columns off
        # disk regardless of how many other columns the file has.
        df = pd.read_parquet(csv_path, columns=all_cols)
    else:
        df = pd.read_csv(csv_path, usecols=all_cols, dtype=np.float64)
    parameters = df[x_col_names].to_numpy(dtype=np.float64)
    observations = df[y_col_names].to_numpy(dtype=np.float64)
    del df
    print(f"data: loaded and extracted columns from {csv_path} in {time() - t0:.1f}s", flush=True)

    np.save(params_path, parameters)
    np.save(obs_path, observations)
    return parameters, observations


def shuffle_like_cinn(parameters: np.ndarray, observations: np.ndarray, seed: int) -> None:
    """In-place joint shuffle, bit-for-bit matching cINN_SCOOP/data.py:389-399."""
    np.random.seed(seed)
    np.random.shuffle(parameters)
    np.random.seed(seed)
    np.random.shuffle(observations)


def make_splits(
    parameters: np.ndarray,
    observations: np.ndarray,
    test_split: int,
    val_size: int,
    seed: int,
) -> Dict[str, np.ndarray]:
    shuffle_like_cinn(parameters, observations, seed)

    test_p = parameters[:test_split]
    test_o = observations[:test_split]

    val_p = parameters[test_split:test_split + val_size]
    val_o = observations[test_split:test_split + val_size]

    train_p = parameters[test_split + val_size:]
    train_o = observations[test_split + val_size:]

    return {
        "train_x": train_p, "train_y": train_o,
        "val_x": val_p, "val_y": val_o,
        "test_x": test_p, "test_y": test_o,
    }


def compute_bounds(train_x: np.ndarray) -> Dict[str, np.ndarray]:
    lower = np.min(train_x, axis=0)
    upper = np.max(train_x, axis=0)
    return {"lower": lower, "upper": upper, "range": upper - lower}


def build_datasets(
    csv_path: str,
    x_col_names: List[str],
    y_col_names: List[str],
    test_split: int,
    val_size: int,
    seed: int,
    cache_dir: str,
) -> Dict:
    """Load, split, and scale the SLoS dataset.

    Returns unscaled `TensorDataset`s (matching the cINN convention of
    scaling outside the loader/dataset) plus fitted scalers and training-set
    parameter bounds needed for NRMSE / posterior-width normalization.
    """
    parameters, observations = load_raw_arrays(csv_path, x_col_names, y_col_names, cache_dir)
    splits = make_splits(parameters, observations, test_split, val_size, seed)

    x_scaler = Standardize().fit(splits["train_x"])
    y_scaler = Standardize().fit(splits["train_y"])
    ts_bounds = compute_bounds(splits["train_x"])

    def to_dataset(x: np.ndarray, y: np.ndarray) -> TensorDataset:
        return TensorDataset(
            torch.as_tensor(x, dtype=torch.float32),
            torch.as_tensor(y, dtype=torch.float32),
        )

    return {
        "train_ds": to_dataset(splits["train_x"], splits["train_y"]),
        "val_ds": to_dataset(splits["val_x"], splits["val_y"]),
        "test_ds": to_dataset(splits["test_x"], splits["test_y"]),
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "ts_bounds": ts_bounds,
    }


# ---------------------------------------------------------------------------
# STARFORGE + POLARIS sightline dataset (Parquet, family-level splits)
# ---------------------------------------------------------------------------
def _column(table, name: str) -> np.ndarray:
    """A dataset column, or the ratio "A/B" of two columns (e.g. "<band>_Q/<band>_I"), as float32."""
    if "/" in name:
        a, b = name.split("/")
        return (table[a].to_numpy().astype(np.float64) / table[b].to_numpy().astype(np.float64)).astype(np.float32)
    return table[name].to_numpy().astype(np.float32)


def fit_standardize(arr: np.ndarray, col_names: List[str] = (), spin2_pairs=(), chunk: int = 1 << 20) -> Standardize:
    """Per-column mean/std (float64, chunked so a float32 array of any size never gets copied whole).

    Columns in a spin-2 pair (c, s), e.g. (cos 2psi, sin 2psi) or (Q/I, U/I), are scaled by one common rms
    with no mean subtracted, so a rotation of the sky frame (which rotates each pair by 2 alpha) or a mirror
    (which flips the sign of s) acts on the scaled values exactly as on the physical ones.
    """
    n = len(arr)
    s1 = np.zeros(arr.shape[1]); s2 = np.zeros(arr.shape[1])
    for i in range(0, n, chunk):
        c = arr[i:i + chunk].astype(np.float64)
        s1 += c.sum(0); s2 += (c * c).sum(0)
    mu = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mu ** 2, 0.0))
    index = {c: i for i, c in enumerate(col_names)}
    for a, b in spin2_pairs:
        i, j = index[a], index[b]
        rms = np.sqrt(0.5 * (s2[i] + s2[j]) / n)
        mu[i] = mu[j] = 0.0
        std[i] = std[j] = rms
    sc = Standardize()
    sc.coeffs = {"mu": mu, "w": 1.0 / std, "w_inv": std}
    return sc


def scale_to_tensor(scaler: Standardize, arr: np.ndarray, device="cpu", chunk: int = 1 << 20) -> torch.Tensor:
    """scaler.transform(arr) as a float32 tensor on `device`, built chunk by chunk (no float64 copy of arr)."""
    out = torch.empty(arr.shape, dtype=torch.float32, device=device)
    mu = scaler.coeffs["mu"]; w = scaler.coeffs["w"]
    for i in range(0, len(arr), chunk):
        out[i:i + chunk] = torch.from_numpy(((arr[i:i + chunk] - mu) * w).astype(np.float32)).to(device)
    return out


def spin2_index_pairs(col_names: List[str], pairs) -> List[Tuple[int, int]]:
    index = {c: i for i, c in enumerate(col_names)}
    return [(index[a], index[b]) for a, b in pairs]


def load_starforge_split(
    root: str, split: str, x_col_names: List[str], y_col_names: List[str], cache_dir: str,
    exclude_star_boxes: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """All rows of one split (data/<split>/*.parquet) as float32 arrays, cached as .npy.

    The dataset's own `split` assignment is used (whole cross-snapshot families per split),
    so no sightline of a test family has a neighbour or a later copy in training.
    exclude_star_boxes: drop every box that contains a star (n_stars > 0), i.e. train/evaluate on
    externally heated boxes only. Other boxes of the same families are kept.
    """
    import pyarrow.parquet as pq

    os.makedirs(cache_dir, exist_ok=True)
    files = sorted(os.path.join(root, "data", split, f) for f in os.listdir(os.path.join(root, "data", split))
                   if f.endswith(".parquet"))
    sig = {"files": [(f, os.stat(f).st_size, os.stat(f).st_mtime_ns) for f in files],
           "x": list(x_col_names), "y": list(y_col_names)}
    if exclude_star_boxes:
        sig["exclude_star_boxes"] = True
    tag = hashlib.sha256(json.dumps(sig).encode()).hexdigest()[:16]
    xp = os.path.join(cache_dir, f"starforge_{split}_{tag}_x.npy")
    yp = os.path.join(cache_dir, f"starforge_{split}_{tag}_y.npy")
    if os.path.exists(xp) and os.path.exists(yp):
        return np.load(xp), np.load(yp)

    t0 = time()
    names = list(x_col_names) + list(y_col_names)
    raw = sorted({part for c in names for part in c.split("/")})
    xs, ys = [], []
    n_dropped = 0
    for f in files:
        t = pq.read_table(f, columns=raw + (["n_stars"] if exclude_star_boxes else []))
        if exclude_star_boxes:
            keep = np.asarray(t.column("n_stars")) == 0
            n_dropped += int((~keep).sum())
            t = t.filter(keep)
        xs.append(np.column_stack([_column(t, c) for c in x_col_names]))
        ys.append(np.column_stack([_column(t, c) for c in y_col_names]))
    x, y = np.concatenate(xs), np.concatenate(ys)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError(f"{split}: non-finite values in the requested columns")
    print(f"data: {split}: {len(x):,} sightlines from {len(files)} files in {time() - t0:.0f}s"
          + (f" ({n_dropped:,} sightlines of star boxes dropped)" if exclude_star_boxes else ""), flush=True)
    np.save(xp, x)
    np.save(yp, y)
    return x, y


def build_starforge_datasets(
    root: str, x_col_names: List[str], y_col_names: List[str], val_size: int, seed: int, cache_dir: str,
    x_spin2_pairs=(), y_spin2_pairs=(), exclude_star_boxes: bool = False, x_transform_cfg=None,
) -> Dict:
    """Same return structure as build_datasets, from the STARFORGE Parquet dataset.

    train/test = the dataset's train/test splits; val = a fixed random subset of `val_size`
    sightlines of the dataset's val split (whole val families are disjoint from train).
    Scalers and bounds are fitted on the training split only.
    """
    train_x, train_y = load_starforge_split(root, "train", x_col_names, y_col_names, cache_dir,
                                            exclude_star_boxes)
    val_x, val_y = load_starforge_split(root, "val", x_col_names, y_col_names, cache_dir,
                                            exclude_star_boxes)
    test_x, test_y = load_starforge_split(root, "test", x_col_names, y_col_names, cache_dir,
                                            exclude_star_boxes)
    if val_size and val_size < len(val_x):
        pick = np.sort(np.random.default_rng(seed).choice(len(val_x), val_size, replace=False))
        val_x, val_y = val_x[pick], val_y[pick]
    if x_transform_cfg is not None:      # optional reparametrisation of the target (target_transforms.py)
        import target_transforms as tt
        train_x, val_x, test_x = (tt.forward(x_transform_cfg, a) for a in (train_x, val_x, test_x))
        x_col_names = tt.model_col_names(x_transform_cfg)
        print(f"data: target transform {x_transform_cfg.x_target_transform!r}: x_dim {train_x.shape[1]}", flush=True)

    x_scaler = fit_standardize(train_x, x_col_names, x_spin2_pairs)
    y_scaler = fit_standardize(train_y, y_col_names, y_spin2_pairs)
    lo, hi = train_x.min(0).astype(np.float64), train_x.max(0).astype(np.float64)
    ts_bounds = {"lower": lo, "upper": hi, "range": hi - lo}
    ds = lambda x, y: TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return {"train_ds": ds(train_x, train_y), "val_ds": ds(val_x, val_y), "test_ds": ds(test_x, test_y),
            "x_scaler": x_scaler, "y_scaler": y_scaler, "ts_bounds": ts_bounds}


def load_datasets(cfg) -> Dict:
    """Dispatch on the config: `starforge_root` -> STARFORGE Parquet dataset, else the original CSV."""
    if getattr(cfg, "starforge_root", None):
        return build_starforge_datasets(cfg.starforge_root, cfg.x_col_names, cfg.y_col_names,
                                        cfg.val_size, cfg.seed_ts_split, cfg.data_temp_dir,
                                        getattr(cfg, "x_spin2_pairs", ()), getattr(cfg, "y_spin2_pairs", ()),
                                        bool(getattr(cfg, "exclude_star_boxes", False)),
                                        cfg if getattr(cfg, "x_target_transform", None) else None)
    return build_datasets(csv_path=cfg.data_dir, x_col_names=cfg.x_col_names, y_col_names=cfg.y_col_names,
                          test_split=cfg.testsplit, val_size=cfg.val_size, seed=cfg.seed_ts_split,
                          cache_dir=cfg.data_temp_dir)


def y_noise_std_phys(cfg) -> np.ndarray:
    """Per-column std of the observational noise on y, in the columns' physical units (0 = noise-free).

    cfg.y_noise_std (one value per y column) takes precedence; otherwise cfg.y_noise_log10_std is used for
    every column, e.g. 5% multiplicative noise on I is log10(1 + 0.05 N) ~ N(0, 0.05 / ln 10) on log10 I.
    """
    if getattr(cfg, "y_noise_std", None) is not None:
        s = np.asarray(cfg.y_noise_std, dtype=np.float64)
        if s.shape != (len(cfg.y_col_names),):
            raise ValueError(f"y_noise_std has shape {s.shape}, expected ({len(cfg.y_col_names)},)")
        return s
    return np.full(len(cfg.y_col_names), float(getattr(cfg, "y_noise_log10_std", 0.0)))


def y_noise_std_scaled(cfg, y_scaler: Standardize) -> np.ndarray:
    """y_noise_std_phys in *scaled* y units."""
    return (y_noise_std_phys(cfg) * y_scaler.coeffs["w"]).astype(np.float32)


def add_obs_noise(cfg, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """y (physical units) plus one draw of the configured observational noise (unchanged if noise-free)."""
    s = y_noise_std_phys(cfg)
    return y + rng.normal(0.0, 1.0, size=y.shape) * s if (s > 0).any() else y
