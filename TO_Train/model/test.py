"""Evaluate a trained surrogate on DeepJEB++ test and on SimJEB without retraining.

Relative L2 error per case (design and load case) over all nodes, in percent, averaged over the
cases: displacement magnitude (the paper's u), displacement vector and von Mises stress.
Writes <out>/results.json and <out>/per_case.csv.

    python test.py --run runs/geo1_sdf_q4096_s20261003
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data import LOADS, DesignSet, check_ram, read_manifest, sdf_paths
from net import build_model, case_errors, predict_design, to_device

HERE = Path(__file__).resolve().parent
METRICS = ("u_mag", "u_vec", "vm")
# report sets: (family, name, row filter on the manifest)
SETS = {
    "deepjebpp_test": ("deepjebpp", lambda m: (m["split"] == "test") & (m["unstable"] == 0)),
    "simjeb_all": ("simjeb", lambda m: m["excluded_in_paper"] == 0),
    "simjeb_clean": ("simjeb", lambda m: (m["excluded_in_paper"] == 0) & (m["deepjebpp_parent"] == 0)),
    "simjeb_split0": ("simjeb", lambda m: (m["excluded_in_paper"] == 0) & (m["test_split_0"] == 1)),
}
PAPER = {
    "deepjebpp_test": "arXiv 2612.12282, full mesh + SDF trained and tested on DeepJEB: u 3.1 %, vm 6.6 %",
    "simjeb_split0": "arXiv 2612.12282, full mesh + SDF trained on DeepJEB, zero-shot on SimJEB test split 0: u 37.4 %, vm 38.3 %",
}
NOTE = ("Errors are over the surface nodes only (the dataset releases no interior nodes); the paper scores every "
        "node of the volume mesh. Predictions are in the DeepJEB++ output scales, as in the paper's zero-shot test.")


def summarize(df):
    out = {"n_designs": int(df["design"].nunique()), "n_cases": len(df),
           "overall": {m: float(df[m].mean()) for m in METRICS}, "per_load": {}}
    for load in LOADS:
        sub = df[df["load"] == load]
        out["per_load"][load] = {m: float(sub[m].mean()) for m in METRICS}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run folder of train.py")
    ap.add_argument("--which", default="best", choices=["best", "last"])
    ap.add_argument("--data", default=str(HERE.parent / "dataset"))
    ap.add_argument("--sdf-cache", default=str(HERE / "cache" / "sdf"))
    ap.add_argument("--out", default="", help="output folder (default <run>/test_<which>)")
    ap.add_argument("--chunk", type=int, default=0,
                    help="nodes per prediction; 0 = every node of a design at once, as in the paper")
    ap.add_argument("--feat-chunk", type=int, default=50000, help="nodes per piece of the node-feature computation")
    ap.add_argument("--max-designs", type=int, default=0, help="only the first N designs per family (smoke tests)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--gpu-mem-frac", type=float, default=0.9)
    ap.add_argument("--min-free-ram-gb", type=float, default=3.0)
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(args.gpu_mem_frac)

    run = Path(args.run)
    ckpt = torch.load(run / f"{args.which}.pt", map_location="cpu", weights_only=False)
    cfg, scales = ckpt["args"], np.array(ckpt["scales"])
    model = build_model(cfg).cuda().eval()
    model.load_state_dict(ckpt["model"])
    use_sdf, bf16 = not cfg["no_sdf"], not cfg["no_bf16"]
    out_dir = Path(args.out or run / f"test_{args.which}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{run / (args.which + '.pt')}: epoch {ckpt['epoch']}, variant {cfg['variant']}, "
          f"stencil {'on' if use_sdf else 'off'}, chunk {args.chunk or 'all nodes'}")

    rows = []
    for family in ("deepjebpp", "simjeb"):
        man = read_manifest(args.data, family)
        names = [s for s, (fam, _) in SETS.items() if fam == family]
        for s in names:
            man[s] = SETS[s][1](man)
        man = man[man[names].any(axis=1)].reset_index(drop=True)
        if args.max_designs:
            man = man.iloc[: args.max_designs]
        cache = sdf_paths(args.sdf_cache if use_sdf else "", family, man["path"])
        loader = torch.utils.data.DataLoader(DesignSet(man["path"], cache), batch_size=None,
                                             num_workers=args.workers, pin_memory=True)
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        for i, d in enumerate(loader, 1):
            check_ram(args.min_free_ram_gb)
            r = man.iloc[d["index"]]
            d = to_device(d, "cuda")
            pred = predict_design(model, d, args.chunk, use_sdf, seed=int(d["index"]), bf16=bf16,
                                  feat_chunk=args.feat_chunk)
            err = case_errors(pred, d, scales)
            for li, load in enumerate(LOADS):
                rows.append({"family": family, "design": r["key"], "load": load, "n_nodes": len(d["points"]),
                             **{m: err[m][li] for m in METRICS},
                             **{s: bool(r[s]) for s in names}})
            if i % 50 == 0 or i == len(man):
                print(f"{family}: {i}/{len(man)} designs, {time.time() - t0:.0f} s, "
                      f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)

    per_case = pd.DataFrame(rows)
    per_case.to_csv(out_dir / "per_case.csv", index=False)
    results = {"checkpoint": str(run / f"{args.which}.pt"), "epoch": ckpt["epoch"], "variant": cfg["variant"],
               "stencil": use_sdf, "chunk": args.chunk, "note": NOTE, "paper_reference": PAPER, "sets": {}}
    for name in SETS:
        if name in per_case and per_case[name].fillna(False).astype(bool).any():
            results["sets"][name] = summarize(per_case[per_case[name].fillna(False).astype(bool)])
    (out_dir / "results.json").write_text(json.dumps(results, indent=1))

    print(f"\nrelative L2 error, mean over cases (%)   [{out_dir}]")
    print(f"{'set':16s} {'designs':>7s} {'cases':>6s} {'|u|':>7s} {'u vec':>7s} {'vm':>7s}")
    for name, s in results["sets"].items():
        o = s["overall"]
        print(f"{name:16s} {s['n_designs']:7d} {s['n_cases']:6d} {o['u_mag']:7.2f} {o['u_vec']:7.2f} {o['vm']:7.2f}")
    for name, ref in PAPER.items():
        print(f"reference {name}: {ref}")


if __name__ == "__main__":
    main()
