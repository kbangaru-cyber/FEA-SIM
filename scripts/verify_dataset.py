"""Check the prepared dataset against the raw downloads before the raw data is deleted.

- every design present, manifests complete
- DeepJEB++ sample: points, fields and supports identical to the raw files
- SimJEB sample: each surface node matched to its CSV row by position; fields identical; supports
  identical to the solver deck's rigid elements
- surfaces closed, consistently oriented, positive volume

Usage:  python -I verify_dataset.py [--n 40]
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_dataset import LOADS, OUT, RAW, fem_rigid_nodes, signed_volume  # noqa: E402

FAIL = []


def check(ok, msg):
    if not ok:
        FAIL.append(msg)
        print("FAIL", msg, flush=True)


def surface_ok(name, P, F):
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    n = len(P)
    directed = e[:, 0].astype(np.int64) * n + e[:, 1]
    undirected = np.sort(e, 1)[:, 0].astype(np.int64) * n + np.sort(e, 1)[:, 1]
    _, cu = np.unique(undirected, return_counts=True)
    _, cd = np.unique(directed, return_counts=True)
    check((cu == 2).all(), f"{name}: surface not closed ({(cu != 2).sum()} edges not shared by 2 faces)")
    check((cd == 1).all(), f"{name}: orientation not consistent ({(cd != 1).sum()} repeated directed edges)")
    check(signed_volume(P.astype(np.float64), F) > 0, f"{name}: volume not positive")


def main(n):
    rng = np.random.default_rng(1)
    md = pd.read_csv(os.path.join(OUT, "manifest_deepjebpp.csv"))
    ms = pd.read_csv(os.path.join(OUT, "manifest_simjeb.csv"))
    check(len(md) == 15360 and md.case.is_unique, f"DeepJEB++ manifest rows {len(md)}")
    check(len(ms) == 381 and ms.id.is_unique, f"SimJEB manifest rows {len(ms)}")
    have_d = {f[:-4] for f in os.listdir(os.path.join(OUT, "deepjebpp")) if f.endswith(".npz")}
    have_s = {f[:-4] for f in os.listdir(os.path.join(OUT, "simjeb")) if f.endswith(".npz")}
    check(set(md.case) == have_d, f"DeepJEB++ files {len(have_d)} vs manifest {len(md)}")
    check(set(ms.id.astype(str)) == have_s, f"SimJEB files {len(have_s)} vs manifest {len(ms)}")
    print("splits", md.split.value_counts().to_dict(), "unstable", int(md.unstable.sum()),
          "| SimJEB parents", int(ms.deepjebpp_parent.sum()), "split0", int(ms.test_split_0.sum()))

    for case in rng.choice(md.case, n, replace=False):
        z = np.load(os.path.join(OUT, "deepjebpp", case + ".npz"))
        f = np.load(os.path.join(RAW, "DeepJEB-PP", "3_fea_fields", case + ".npz"))
        bc = np.load(os.path.join(RAW, "DeepJEB-PP", "2_boundary_conditions", case + ".npz"))
        check(np.array_equal(z["points"], f["surface_points"].astype(np.float32)), f"{case}: points")
        for i, l in enumerate(LOADS):
            check(np.array_equal(z["disp"][i], f[l + "_U"].astype(np.float32)), f"{case}: disp {l}")
            check(np.array_equal(z["vm"][i], f[l + "_vm"].astype(np.float32)), f"{case}: vm {l}")
        check(set(np.flatnonzero(z["region"] == 1)) == set(bc["bolt_idx"]) - set(bc["lug_idx"]), f"{case}: bolts")
        check(set(np.flatnonzero(z["region"] == 2)) == set(bc["lug_idx"]), f"{case}: lug")
        raw_faces = {tuple(sorted(t)) for t in f["surface_faces"].tolist()}
        check(raw_faces == {tuple(sorted(t)) for t in z["faces"].tolist()}, f"{case}: faces")
        surface_ok(case, z["points"], z["faces"])
    print(f"DeepJEB++: checked {n} cases", flush=True)

    for design in rng.choice(ms.id.astype(str), max(5, n // 4), replace=False):
        z = np.load(os.path.join(OUT, "simjeb", design + ".npz"))
        tab = pd.read_csv(os.path.join(RAW, "SimJEB", "simresults_csv", f"{design}field.csv"))
        d, j = cKDTree(tab[["x", "y", "z"]].to_numpy()).query(z["points"])
        check(d.max() < 1e-3, f"SimJEB {design}: node positions off by {d.max():.2e}")
        check(tab["surf"].to_numpy()[j].min() == 1, f"SimJEB {design}: a node is not flagged as surface in the CSV")
        for i, l in enumerate(LOADS):
            ref = tab[[f"{l}_xdisp", f"{l}_ydisp", f"{l}_zdisp"]].to_numpy()[j].astype(np.float32)
            check(np.array_equal(z["disp"][i], ref), f"SimJEB {design}: disp {l}")
            check(np.array_equal(z["vm"][i], tab[f"{l}_stress"].to_numpy()[j].astype(np.float32)), f"SimJEB {design}: vm {l}")
        ids = tab["id"].to_numpy()[j]
        bolts, lug = fem_rigid_nodes(os.path.join(RAW, "SimJEB", "fea_fem", f"{design}.fem"))
        check(set(ids[z["region"] == 1]) == set(bolts) - set(lug), f"SimJEB {design}: bolts")
        check(set(ids[z["region"] == 2]) == set(lug), f"SimJEB {design}: lug")
        surface_ok(f"SimJEB {design}", z["points"], z["faces"])
    print(f"SimJEB: checked {max(5, n // 4)} designs", flush=True)
    print("ALL CHECKS PASSED" if not FAIL else f"{len(FAIL)} CHECKS FAILED")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 40)
