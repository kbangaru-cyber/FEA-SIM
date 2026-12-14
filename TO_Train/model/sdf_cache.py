"""Precompute the signed-distance stencil of every node of every design and cache it on disk.

One float16 file (N, 81) per design: cache/sdf/<family>/<design>.npy. Resumable: existing files
are kept. train.py and test.py read the cache when it is there and otherwise compute the stencil
on the GPU at every step (about 0.5 s per 25k-node design on an RTX 5080 Laptop).

    python sdf_cache.py --data ../dataset --cache cache/sdf
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from data import DesignSet, check_ram, read_manifest
from net import sdf_stencil

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE.parent / "dataset"))
    ap.add_argument("--cache", default=str(HERE / "cache" / "sdf"))
    ap.add_argument("--families", nargs="+", default=["deepjebpp", "simjeb"])
    ap.add_argument("--max-designs", type=int, default=0, help="only the first N designs of each family (tests)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=50000, help="nodes per SDF query batch")
    ap.add_argument("--gpu-mem-frac", type=float, default=0.9)
    ap.add_argument("--min-free-ram-gb", type=float, default=3.0)
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(args.gpu_mem_frac)

    for family in args.families:
        df = read_manifest(args.data, family)
        if args.max_designs:
            df = df.iloc[: args.max_designs]
        out_dir = Path(args.cache) / family
        out_dir.mkdir(parents=True, exist_ok=True)
        todo = [p for p in df["path"] if not (out_dir / f"{Path(p).stem}.npy").exists()]
        print(f"{family}: {len(df) - len(todo)} cached, {len(todo)} to compute", flush=True)
        loader = torch.utils.data.DataLoader(DesignSet(todo), batch_size=None, num_workers=args.workers)
        t0 = time.time()
        for i, d in enumerate(loader, 1):
            check_ram(args.min_free_ram_gb)
            pts, faces = d["points"].cuda(), d["faces"].cuda()
            st = torch.cat([sdf_stencil(pts, faces, q) for q in pts.split(args.chunk)])
            out = out_dir / f"{Path(todo[d['index']]).stem}.npy"
            tmp = out.with_suffix(".tmp.npy")
            np.save(tmp, st.half().cpu().numpy())
            os.replace(tmp, out)
            if i % 200 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"{family}: {i}/{len(todo)} in {el:.0f} s ({el / i:.2f} s per design)", flush=True)


if __name__ == "__main__":
    main()
