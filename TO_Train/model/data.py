"""Bracket FEM data on the CPU: manifests, target scales and per-design loading.

Kept free of PhysicsNeMo and Warp imports so DataLoader workers start fast.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch

LOADS = ("ver", "hor", "dia", "tor")
GEO_VOXEL_MM = 2.0  # geometry context: all nodes, voxel-downsampled at 2 mm
POOL_VOXEL_MM = (1.5, 6.0)  # candidates of the 5 mm and 20 mm radius pooling


def read_manifest(root, family):
    """One row per design with `key`, `path` and the manifest columns.

    family is "deepjebpp" or "simjeb". While the dataset is still being written there is no
    manifest; then every file present is listed with a provisional split (design i: i % 10 == 0
    val, == 1 test, else train) and all flags 0. That fallback is for smoke tests only.
    """
    root = Path(root)
    folder = root / family
    man = root / f"manifest_{family}.csv"
    if man.exists():
        df = pd.read_csv(man)
        df["key"] = df["case" if family == "deepjebpp" else "id"].astype(str)
    else:
        df = pd.DataFrame({"key": sorted(p.stem for p in folder.glob("*.npz"))})
        df["split"] = ["val" if i % 10 == 0 else "test" if i % 10 == 1 else "train" for i in range(len(df))]
        for col in ("unstable", "excluded_in_paper", "deepjebpp_parent", "test_split_0"):
            df[col] = 0
        print(f"WARNING: {man.name} not found, using {len(df)} files with a provisional split (smoke tests only)")
    df["path"] = [str(folder / f"{k}.npz") for k in df["key"]]
    present = np.array([Path(p).exists() for p in df["path"]])
    if not present.all():
        print(f"WARNING: {(~present).sum()} files of {man.name} are missing and skipped")
    return df[present].reset_index(drop=True)


def target_scales(root, train_paths):
    """RMS target scales per load case, array (4, 2): [disp per component (mm), von Mises (MPa)].

    Read from stats.json; if it does not exist yet, computed from `train_paths` the same way
    (each case weighted equally, no mean subtracted).
    """
    f = Path(root) / "stats.json"
    if f.exists():
        s = json.loads(f.read_text())
        return np.array([[s["disp_rms_mm"][l], s["vm_rms_mpa"][l]] for l in LOADS])
    print(f"WARNING: stats.json not found, computing scales from {len(train_paths)} training files")
    ms = np.zeros((4, 2))
    for p in train_paths:
        z = np.load(p)
        d, v = z["disp"].astype(np.float64), z["vm"].astype(np.float64)
        ms[:, 0] += (d**2).sum(2).mean(1) / 3
        ms[:, 1] += (v**2).mean(1)
    return np.sqrt(ms / len(train_paths))


def voxel_downsample(points, h):
    """Sorted indices of one point (the first) in every occupied voxel of size h mm."""
    k = np.floor(points / h).astype(np.int64) + (1 << 20)
    key = (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]
    return np.sort(np.unique(key, return_index=True)[1])


def sdf_paths(cache, family, paths):
    """Cache files of the signed-distance stencil (see sdf_cache.py), or None without a cache."""
    if not cache:
        return None
    return [str(Path(cache) / family / f"{Path(p).stem}.npy") for p in paths]


def load_design(path, sdf_path=None):
    """All arrays of one design as tensors, plus the voxel-downsampled index sets and, when its
    cache file exists and matches, the signed-distance stencil of every node (N, 81)."""
    z = np.load(path)
    p = z["points"]
    out = {k: torch.from_numpy(z[k]) for k in ("points", "faces", "disp", "vm")}
    out["region"] = torch.from_numpy(z["region"].astype(np.int64))
    out["geo"] = torch.from_numpy(voxel_downsample(p, GEO_VOXEL_MM))
    for i, h in enumerate(POOL_VOXEL_MM):
        out[f"cand{i}"] = torch.from_numpy(voxel_downsample(p, h))
    if sdf_path and Path(sdf_path).exists():
        st = np.load(sdf_path)
        if st.shape == (len(p), 81):
            out["stencil"] = torch.from_numpy(st)
    return out


class DesignSet(torch.utils.data.Dataset):
    """Whole designs (all four load cases), for evaluation."""

    def __init__(self, paths, sdf_paths=None):
        self.paths = list(paths)
        self.sdf_paths = sdf_paths or [None] * len(self.paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        d = load_design(self.paths[i], self.sdf_paths[i])
        d["index"] = i
        return d


class CaseSet(torch.utils.data.Dataset):
    """One design under one load case, for training. Items are (design, load, seed) tuples.

    With 0 < n_query < N, n_query query nodes are drawn at random (seeded by the item);
    otherwise every node is a query node. Targets are divided by the scale of their load case.
    """

    def __init__(self, paths, scales, n_query, sdf_paths=None):
        self.paths = list(paths)
        self.sdf_paths = sdf_paths or [None] * len(self.paths)
        self.scales = np.asarray(scales, np.float32)
        self.n_query = n_query

    def __len__(self):
        return 4 * len(self.paths)

    def __getitem__(self, item):
        di, load, seed = item
        d = load_design(self.paths[di], self.sdf_paths[di])
        n = len(d["points"])
        if 0 < self.n_query < n:
            q = np.sort(np.random.default_rng(seed).choice(n, self.n_query, replace=False))
            q = torch.from_numpy(q)
        else:
            q = torch.arange(n)
        s = self.scales[load]
        d["target"] = torch.cat([d["disp"][load][q] / s[0], d["vm"][load][q, None] / s[1]], 1)
        d["query"], d["load"] = q, load
        del d["disp"], d["vm"]
        return d


class EpochSampler(torch.utils.data.Sampler):
    """All (design, load) cases of the training set in a fresh random order every epoch."""

    def __init__(self, n_designs, seed):
        self.n, self.seed, self.epoch = n_designs, seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return 4 * self.n

    def __iter__(self):
        rng = np.random.default_rng((self.seed, self.epoch))
        order = rng.permutation(4 * self.n)
        seeds = rng.integers(0, 2**31, 4 * self.n)
        return iter((int(o // 4), int(o % 4), int(s)) for o, s in zip(order, seeds))


def check_ram(min_free_gb):
    """Stop the run before system memory runs out (this PC froze once when it did)."""
    free = psutil.virtual_memory().available / 2**30
    if free < min_free_gb:
        raise MemoryError(f"only {free:.1f} GB of system RAM free (limit {min_free_gb} GB), stopping")
