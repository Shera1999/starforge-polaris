"""Cloud-grouped data loading for the spatial (patch-joint) EDM prototype.

Unlike data.py's fully-shuffled, row-level i.i.d. split (correct for the
per-pixel SLoS model, since every row is a valid independent example there),
a joint spatial model needs whole clouds: each cloud's 1024 sightline rows
are contiguous in the source CSV (see cINN_SCOOP/dataset_creation/
unravel_training_data_20220816.py, `ctr = i*32+j` raster order) and must be
reshaped back into a (32, 32, dim) grid, then split at the *cloud* level so
a patch never straddles the train/val boundary.

For prototyping, only the first `n_clouds` clouds of the training CSV are
read (contiguous cloud blocks, so this is just `nrows = n_clouds * 1024`) --
cheap and fast to iterate on. Raise `n_clouds` once the prototype is
validated and you want to scale up to the full ~11k clouds.
"""
import hashlib
import json
import os
from time import time
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch

CLOUD_SIDE = 32
CLOUD_PIXELS = CLOUD_SIDE * CLOUD_SIDE


def _cache_tag(csv_path: str, x_cols: List[str], y_cols: List[str], n_clouds: int) -> str:
    stat = os.stat(csv_path)
    signature = {
        "path": os.path.abspath(csv_path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
        "x_cols": list(x_cols), "y_cols": list(y_cols), "n_clouds": n_clouds,
    }
    return hashlib.sha256(json.dumps(signature, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def load_cloud_grids(
    csv_path: str, x_col_names: List[str], y_col_names: List[str], n_clouds: int, cache_dir: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (x_grids, y_grids, cloud_ids):
      x_grids: (n_clouds_actual, 32, 32, x_dim) float32, physical units
      y_grids: (n_clouds_actual, 32, 32, y_dim) float32, physical units
      cloud_ids: (n_clouds_actual,)
    Any 1024-row block that isn't a single constant ID (i.e. misaligned with
    a cloud boundary) is dropped with a warning rather than crashing.
    """
    os.makedirs(cache_dir, exist_ok=True)
    tag = _cache_tag(csv_path, x_col_names, y_col_names, n_clouds)
    base = os.path.basename(csv_path).split(".")[0]
    x_path = os.path.join(cache_dir, f"{base}_{tag}_cloudgrid_x.npy")
    y_path = os.path.join(cache_dir, f"{base}_{tag}_cloudgrid_y.npy")
    id_path = os.path.join(cache_dir, f"{base}_{tag}_cloudgrid_ids.npy")

    if os.path.exists(x_path) and os.path.exists(y_path) and os.path.exists(id_path):
        return np.load(x_path), np.load(y_path), np.load(id_path)

    t0 = time()
    all_cols = ["ID"] + list(x_col_names) + list(y_col_names)
    nrows = n_clouds * CLOUD_PIXELS
    dtype_map = {c: np.float64 for c in all_cols if c != "ID"}
    df = pd.read_csv(csv_path, usecols=all_cols, nrows=nrows, dtype=dtype_map)
    print(f"spatial_data: loaded {len(df)} rows in {time() - t0:.1f}s", flush=True)

    ids = df["ID"].to_numpy()
    x_all = df[x_col_names].to_numpy(dtype=np.float64)
    y_all = df[y_col_names].to_numpy(dtype=np.float64)
    del df

    n_full_clouds = len(ids) // CLOUD_PIXELS
    x_grids, y_grids, cloud_ids = [], [], []
    dropped = 0
    for c in range(n_full_clouds):
        sl = slice(c * CLOUD_PIXELS, (c + 1) * CLOUD_PIXELS)
        block_ids = ids[sl]
        if not np.all(block_ids == block_ids[0]):
            dropped += 1
            continue
        x_grids.append(x_all[sl].reshape(CLOUD_SIDE, CLOUD_SIDE, -1))
        y_grids.append(y_all[sl].reshape(CLOUD_SIDE, CLOUD_SIDE, -1))
        cloud_ids.append(block_ids[0])

    if dropped:
        print(f"spatial_data: WARNING dropped {dropped} misaligned 1024-row block(s)", flush=True)

    x_grids = np.stack(x_grids).astype(np.float32)
    y_grids = np.stack(y_grids).astype(np.float32)
    cloud_ids = np.array(cloud_ids)
    print(f"spatial_data: assembled {len(cloud_ids)} clouds", flush=True)

    np.save(x_path, x_grids)
    np.save(y_path, y_grids)
    np.save(id_path, cloud_ids)
    return x_grids, y_grids, cloud_ids


def split_clouds(n_clouds: int, n_val: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Seeded cloud-index permutation split. Returns (train_idx, val_idx)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_clouds)
    return perm[n_val:], perm[:n_val]


@torch.no_grad()
def sample_patches(
    x_grids: torch.Tensor, y_grids: torch.Tensor, batch_size: int, patch_size: int,
    cloud_idx_pool: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """x_grids/y_grids: (n_clouds, 32, 32, dim), already scaled and resident
    on the target device. cloud_idx_pool: 1D long tensor (on the same device)
    of allowed cloud indices (the train or val subset).
    Returns (x_patch, y_patch), each (batch_size, patch_size, patch_size, dim).
    """
    device = x_grids.device       # the grids may live on the CPU; the caller moves the patches
    n_pool = cloud_idx_pool.shape[0]
    side = x_grids.shape[1]
    max_offset = side - patch_size

    pick = torch.randint(0, n_pool, (batch_size,), device=device)
    cloud_idx = cloud_idx_pool[pick]
    i0 = torch.randint(0, max_offset + 1, (batch_size,), device=device)
    j0 = torch.randint(0, max_offset + 1, (batch_size,), device=device)

    offsets = torch.arange(patch_size, device=device)
    idx_i = (i0[:, None, None] + offsets[None, :, None]).expand(batch_size, patch_size, patch_size)
    idx_j = (j0[:, None, None] + offsets[None, None, :]).expand(batch_size, patch_size, patch_size)
    idx_c = cloud_idx[:, None, None].expand(batch_size, patch_size, patch_size)

    x_patch = x_grids[idx_c, idx_i, idx_j]
    y_patch = y_grids[idx_c, idx_i, idx_j]
    return x_patch, y_patch


# ---------------------------------------------------------------------------
# STARFORGE + POLARIS dataset: 64x64 maps (one per box and view), family-level splits
# ---------------------------------------------------------------------------
def load_starforge_maps(root: str, split: str, x_col_names: List[str], y_col_names: List[str], cache_dir: str):
    """All maps of one split as (n_maps, 64, 64, dim) float32 arrays (views of the row-level cache, no copy).

    Each (box, view) is 4096 contiguous rows in raster order (pix_row major, pix_col minor); this is checked
    for every map. Returns (x_maps, y_maps, meta) with meta a dict of per-map arrays
    (box_id, view, family_id, snapshot).
    """
    import pyarrow.parquet as pq

    from data import load_starforge_split

    x, y = load_starforge_split(root, split, x_col_names, y_col_names, cache_dir)
    files = sorted(os.path.join(root, "data", split, f) for f in os.listdir(os.path.join(root, "data", split))
                   if f.endswith(".parquet"))
    sig = hashlib.sha256(json.dumps([(f, os.stat(f).st_size, os.stat(f).st_mtime_ns) for f in files]).encode()).hexdigest()[:16]
    mp = os.path.join(cache_dir, f"starforge_{split}_{sig}_mapmeta.npz")
    if os.path.exists(mp):
        meta = dict(np.load(mp))
    else:
        cols = ["box_id", "view", "family_id", "snapshot", "pix_row", "pix_col"]
        parts = [pq.read_table(f, columns=cols).to_pandas() for f in files]
        import pandas as _pd
        t = _pd.concat(parts, ignore_index=True)
        side = int(t.pix_row.max()) + 1
        n_pix = side * side
        if len(t) % n_pix:
            raise ValueError(f"{split}: {len(t)} rows is not a whole number of {side}x{side} maps")
        r = t.pix_row.to_numpy().reshape(-1, n_pix)
        c = t.pix_col.to_numpy().reshape(-1, n_pix)
        ref_r, ref_c = np.divmod(np.arange(n_pix), side)
        if not ((r == ref_r).all() and (c == ref_c).all()):
            raise ValueError(f"{split}: rows are not in per-map raster order")
        meta = {}
        for k in ("box_id", "view", "family_id", "snapshot"):
            v = t[k].to_numpy().reshape(-1, n_pix)
            if not (v == v[:, :1]).all():
                raise ValueError(f"{split}: {k} changes inside a map block")
            meta[k] = v[:, 0]
        meta["side"] = np.array(side)
        np.savez(mp, **meta)
    side = int(meta["side"])
    if len(x) != len(meta["box_id"]) * side * side:
        raise ValueError(f"{split}: row cache and map metadata disagree")
    return x.reshape(-1, side, side, x.shape[1]), y.reshape(-1, side, side, y.shape[1]), meta


@torch.no_grad()
def dihedral_augment(x_patch: torch.Tensor, y_patch: torch.Tensor, x_pairs, y_pairs):
    """Random rotation by k*90 deg and mirror per patch, applied to the grid AND the spin-2 values.

    x_patch/y_patch: (B, H, W, dim) scaled. Spin-2 pairs (c, s) ~ (cos 2psi, sin 2psi) or (Q/I, U/I) are measured
    from a grid axis, so a 90-deg rotation turns 2psi by 180 deg (c, s -> -c, -s) and a mirror about a grid axis
    sends psi -> -psi (s -> -s). Continuous rotations are not possible on the pixel grid, and rotating only the
    values would break the field-structure correlation between pixels that the spatial model is meant to learn.
    """
    b = x_patch.shape[0]
    k = torch.randint(0, 4, (b,))
    m = torch.randint(0, 2, (b,))
    xo, yo = x_patch.clone(), y_patch.clone()
    xi = torch.as_tensor([p[0] for p in x_pairs], dtype=torch.long) if x_pairs else None
    xj = torch.as_tensor([p[1] for p in x_pairs], dtype=torch.long) if x_pairs else None
    yi = torch.as_tensor([p[0] for p in y_pairs], dtype=torch.long) if y_pairs else None
    yj = torch.as_tensor([p[1] for p in y_pairs], dtype=torch.long) if y_pairs else None
    for kk in range(4):
        for mm in range(2):
            sel = ((k == kk) & (m == mm)).nonzero().flatten().to(x_patch.device)
            if len(sel) == 0 or (kk == 0 and mm == 0):
                continue
            for t, out, i, j in ((x_patch, xo, xi, xj), (y_patch, yo, yi, yj)):
                v = t[sel]
                if mm:
                    v = torch.flip(v, dims=(2,))                    # mirror the columns
                    if j is not None:
                        v[..., j.to(v.device)] = -v[..., j.to(v.device)]
                if kk:
                    v = torch.rot90(v, kk, dims=(1, 2))
                    if kk % 2 and i is not None:
                        ij = torch.cat([i, j]).to(v.device)
                        v[..., ij] = -v[..., ij]
                out[sel] = v
    return xo, yo
