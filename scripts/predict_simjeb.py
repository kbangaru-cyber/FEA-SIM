"""Predict every surface node of a few SimJEB designs with a trained surrogate, for pictures.

Without ids it takes, for each SimJEB category, the design with the median stress error under the
vertical load, among the designs that are not DeepJEB++ parents: typical results, not the best ones.
Run test.py first (its per_case.csv is read here).

Usage (TO_Train/model/.venv):  python predict_simjeb.py <run_dir> [id ...]
Output: <run_dir>/test_epochNN/simjeb_predictions.npz with <id>_vm (4, N) in MPa and <id>_u (4, N, 3) in mm
        <run_dir>/test_epochNN/simjeb_times.json with the seconds one load case takes, from the mesh file to the
        stress at every node: loading, all node features (distance stencil included, no cache) and the network
        NN is the epoch of best.pt, so the pictures sit next to that checkpoint's test.py results
        (test.py --out <run_dir>/test_epochNN).
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "..", "TO_Train")
sys.path.insert(0, os.path.join(TRAIN, "model"))
from data import load_design  # noqa: E402
from net import build_model, node_inputs, predict_design, to_device  # noqa: E402


def typical_designs(test_dir):
    err = pd.read_csv(os.path.join(test_dir, "per_case.csv"))
    err = err[(err.family == "simjeb") & (err.load == "ver")].astype({"design": int})
    man = pd.read_csv(os.path.join(TRAIN, "dataset", "manifest_simjeb.csv"))
    man = man[(man.deepjebpp_parent == 0) & (man.excluded_in_paper == 0)]
    m = err.merge(man[["id", "category"]], left_on="design", right_on="id")
    return [int(g.sort_values("vm").design.iloc[len(g) // 2]) for _, g in m.groupby("category")]


@torch.no_grad()
def one_load_seconds(model, path, repeats=5):
    """Median wall time of one load case, mesh file to stress; the first two runs only warm the GPU up."""
    gen, secs = torch.Generator(device="cuda").manual_seed(0), []
    for _ in range(repeats + 2):
        t0 = time.perf_counter()
        d = to_device(load_design(path), "cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            q = torch.arange(len(d["points"]), device="cuda")
            x = torch.cat([model.encode(node_inputs(d, part, gen, True)) for part in q.split(50000)])
            model.decode(x, d["points"][d["geo"]], 0).float().cpu()
        secs.append(time.perf_counter() - t0)
    return float(np.median(secs[2:]))


def main():
    run = sys.argv[1]
    torch.cuda.set_per_process_memory_fraction(0.9)
    ck = torch.load(os.path.join(run, "best.pt"), map_location="cpu", weights_only=False)
    test_dir = os.path.join(run, f"test_epoch{ck['epoch'] + 1:02d}")
    ids = [int(i) for i in sys.argv[2:]] or typical_designs(test_dir)
    model = build_model(ck["args"]).cuda().eval()
    model.load_state_dict(ck["model"])
    s = torch.tensor(ck["scales"], dtype=torch.float32).cuda()  # (4, 2): mm, MPa
    out, secs = {}, {}
    for i in ids:
        d = to_device(load_design(os.path.join(TRAIN, "dataset", "simjeb", f"{i}.npz"),
                                  os.path.join(TRAIN, "model", "cache", "sdf", "simjeb", f"{i}.npy")), "cuda")
        p = predict_design(model, d, 0, not ck["args"]["no_sdf"], seed=0)
        out[f"{i}_vm"] = (p[..., 3] * s[:, 1, None]).cpu().numpy()
        out[f"{i}_u"] = (p[..., :3] * s[:, 0, None, None]).cpu().numpy()
        secs[i] = one_load_seconds(model, os.path.join(TRAIN, "dataset", "simjeb", f"{i}.npz"))
        print("predicted", i, f"{p.shape[1]} nodes, one load case {secs[i]:.2f} s", flush=True)
    os.makedirs(test_dir, exist_ok=True)
    np.savez_compressed(os.path.join(test_dir, "simjeb_predictions.npz"), **out)
    json.dump(secs, open(os.path.join(test_dir, "simjeb_times.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
