"""Build the portable dataset from the raw downloads in data/.

Output (FEM_Surrogate/TO_Train/dataset/):
  deepjebpp/<case>.npz      DeepJEB++ designs (training family), surface FEM nodes
  simjeb/<id>.npz           SimJEB designs (benchmark), surface nodes of the tet mesh
  manifest_deepjebpp.csv    one row per case: split, flags, sizes
  manifest_simjeb.csv       one row per design: flags, official test splits, sizes
  stats.json                RMS target scales per field and load case (training split)
  sources/                  the original readmes, licenses, labels and split files

Every .npz has the same keys:
  points  (N,3)   float32  mm
  faces   (M,3)   int32    surface triangles, oriented outward
  normals (N,3)   float32  unit outward vertex normals (area weighted)
  region  (N,)    uint8    0 free surface, 1 bolt hole (clamped), 2 clevis bore (loaded)
  disp    (4,N,3) float32  mm, load order ver, hor, dia, tor
  vm      (4,N)   float32  MPa, von Mises

Resumable: finished files are kept and only read back for the manifest.
Usage:  python -I prepare_dataset.py [deepjebpp|simjeb|all] [--workers 8]
"""
import csv
import json
import os
import re
import shutil
import sys
import threading
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "TO_Train", "dataset")
LOADS = ("ver", "hor", "dia", "tor")
SIMJEB_PAPER_EXCLUDED = {124, 153, 551, 293}  # arXiv 2612.12282 drops these 4 designs
VAL_FRACTION, SEED = 0.10, 0


# ---------- geometry helpers ----------

def vertex_normals(P, F):
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])  # length = 2 x area
    vn = np.zeros_like(P)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    return (vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-20)).astype(np.float32)


def signed_volume(P, F):
    return float(np.einsum("ij,ij->i", P[F[:, 0]], np.cross(P[F[:, 1]], P[F[:, 2]])).sum() / 6)


def save(path, **arrays):
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def summary(path):
    """Sizes and per-load mean squares, read back from a finished file."""
    z = np.load(path)
    disp, vm, region = z["disp"], z["vm"], z["region"]
    return {"n_nodes": len(region), "n_faces": len(z["faces"]),
            "n_bolt": int((region == 1).sum()), "n_lug": int((region == 2).sum()),
            "volume_mm3": round(signed_volume(z["points"].astype(np.float64), z["faces"]), 1),
            **{f"ms_disp_{l}": float((disp[i] ** 2).sum(1).mean() / 3) for i, l in enumerate(LOADS)},
            **{f"ms_vm_{l}": float((vm[i] ** 2).mean()) for i, l in enumerate(LOADS)}}


# ---------- DeepJEB++ ----------

def deepjebpp_case(case):
    out = os.path.join(OUT, "deepjebpp", case + ".npz")
    if not os.path.exists(out):
        f = np.load(os.path.join(RAW, "DeepJEB-PP", "3_fea_fields", case + ".npz"))
        bc = np.load(os.path.join(RAW, "DeepJEB-PP", "2_boundary_conditions", case + ".npz"))
        P = f["surface_points"].astype(np.float64)
        F = f["surface_faces"].astype(np.int32)
        if signed_volume(P, F) < 0:
            F = F[:, [0, 2, 1]]
        region = np.zeros(len(P), np.uint8)
        region[bc["bolt_idx"]] = 1
        region[bc["lug_idx"]] = 2
        save(out, points=P.astype(np.float32), faces=F, normals=vertex_normals(P, F), region=region,
             disp=np.stack([f[l + "_U"] for l in LOADS]).astype(np.float32),
             vm=np.stack([f[l + "_vm"] for l in LOADS]).astype(np.float32))
    return case, summary(out)


# ---------- SimJEB ----------

def read_vtk_tets(path):
    raw = open(path, "rb").read()

    def block(key):
        i = raw.index(key)
        j = raw.index(b"\n", i)
        return raw[i:j].split(), j + 1

    head, s = block(b"POINTS")
    pts = np.frombuffer(raw, ">f8", int(head[1]) * 3, s).reshape(-1, 3)
    head, s = block(b"CELLS")
    cells = np.frombuffer(raw, ">i4", int(head[2]), s).astype(np.int64)
    head, s = block(b"CELL_TYPES")
    types = np.frombuffer(raw, ">i4", int(head[1]), s)
    if not (types == 10).all():  # mixed cells: walk the list
        tets, k = [], 0
        for t in types:
            if t == 10:
                tets.append(cells[k + 1:k + 5])
            k += cells[k] + 1
        return pts, np.array(tets)
    return pts, cells.reshape(-1, 5)[:, 1:]


def boundary_faces(P, tets):
    """Faces used by one tet only, oriented away from that tet's fourth node."""
    faces = np.concatenate([tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]])
    opp = np.concatenate([tets[:, 3], tets[:, 2], tets[:, 1], tets[:, 0]])
    s = np.sort(faces, axis=1)
    n = int(tets.max()) + 1
    key = (s[:, 0] * n + s[:, 1]) * n + s[:, 2]
    _, idx, cnt = np.unique(key, return_index=True, return_counts=True)
    keep = idx[cnt == 1]
    F, O = faces[keep], opp[keep]
    normal = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    flip = np.einsum("ij,ij->i", normal, P[F].mean(1) - P[O]) < 0
    F[flip] = F[flip][:, [0, 2, 1]]
    return F


def fem_rigid_nodes(path):
    bolts, lug, cur = [], [], None
    for line in open(path, encoding="latin-1"):  # some decks carry non-ASCII bytes in comments
        if line.startswith("RBE2"):
            cur, fields = bolts, [line[i:i + 8] for i in range(32, 72, 8)]
        elif line.startswith("RBE3"):
            cur, fields = lug, [line[i:i + 8] for i in range(56, 72, 8)]
        elif line.startswith("+") and cur is not None:
            fields = [line[i:i + 8] for i in range(8, 72, 8)]
        else:
            cur = None
            continue
        cur.extend(int(x) for x in fields if re.fullmatch(r"\s*\d+\s*", x))
    return np.array(bolts), np.array(lug)


def simjeb_design(design):
    out = os.path.join(OUT, "simjeb", f"{design}.npz")
    extra = {}
    if not os.path.exists(out):
        d = os.path.join(RAW, "SimJEB")
        tab = pd.read_csv(os.path.join(d, "simresults_csv", f"{design}field.csv"))
        pts, tets = read_vtk_tets(os.path.join(d, "volmesh_vtk", f"{design}.vtk"))
        xyz = tab[["x", "y", "z"]].to_numpy()
        assert len(pts) == len(tab) and np.abs(pts - xyz).max() < 1e-3, "VTK points and CSV rows differ"
        F = boundary_faces(pts, tets)
        used = np.unique(F)
        remap = np.full(len(pts), -1, np.int64)
        remap[used] = np.arange(len(used))
        P, F = pts[used], remap[F].astype(np.int32)
        row = pd.Series(np.arange(len(tab)), index=tab["id"].to_numpy())
        bolts, lug = fem_rigid_nodes(os.path.join(d, "fea_fem", f"{design}.fem"))
        region = np.zeros(len(P), np.uint8)
        for code, ids in ((1, bolts), (2, lug)):
            s = remap[row.reindex(ids).dropna().astype(int).to_numpy()]
            extra[f"bc_off_surface_{code}"] = int((s < 0).sum())
            region[s[s >= 0]] = code
        disp = np.stack([tab[[f"{l}_xdisp", f"{l}_ydisp", f"{l}_zdisp"]].to_numpy()[used] for l in LOADS])
        vm = np.stack([tab[f"{l}_stress"].to_numpy()[used] for l in LOADS])
        save(out, points=P.astype(np.float32), faces=F, normals=vertex_normals(P, F), region=region,
             disp=disp.astype(np.float32), vm=vm.astype(np.float32))
    return design, {**summary(out), **extra}


# ---------- driver ----------

def memory_guard(pool, min_free_gb=3.0):
    """Stop the workers if the machine runs low on memory."""
    try:
        import psutil
    except ImportError:
        return
    while True:
        if psutil.virtual_memory().available < min_free_gb * 1e9:
            print(f"memory below {min_free_gb} GB, stopping", flush=True)
            pool.terminate()
            os._exit(1)
        time.sleep(2)


def run(fn, items, workers, label):
    rows, t0 = {}, time.time()
    with Pool(workers) as pool:
        threading.Thread(target=memory_guard, args=(pool,), daemon=True).start()
        for i, (key, info) in enumerate(pool.imap_unordered(fn, items, chunksize=4), 1):
            rows[key] = info
            if i % 500 == 0 or i == len(items):
                print(f"{label}: {i}/{len(items)} in {time.time() - t0:.0f} s", flush=True)
    return rows


def deepjebpp(workers):
    src = os.path.join(RAW, "DeepJEB-PP")
    os.makedirs(os.path.join(OUT, "deepjebpp"), exist_ok=True)
    split = pd.read_csv(os.path.join(src, "reproducibility", "data_splits.csv"))
    unstable = set(pd.read_csv(os.path.join(src, "reproducibility", "unstable_cases.csv"))["case"])
    rows = run(deepjebpp_case, list(split["case"]), workers, "deepjebpp")
    # validation: 10% of the training source designs (pair_key), so variants never straddle train and val
    train_keys = np.array(sorted(split.loc[split.split_pairgrouped == "train", "pair_key"].unique()))
    val_keys = set(np.random.default_rng(SEED).choice(train_keys, int(len(train_keys) * VAL_FRACTION), replace=False))
    man = []
    for r in split.itertuples():
        s = "test" if r.split_pairgrouped == "test" else ("val" if r.pair_key in val_keys else "train")
        # case "012-015-diag_xz_mm_IS04": blend of SimJEB designs 12 and 15, step 4 of 0..18
        man.append({"case": r.case, "pair_key": r.pair_key, "seed_a": int(r.case[:3]), "seed_b": int(r.case[4:7]),
                    "interp_step": int(r.case[-2:]), "split": s, "split_official": r.split_pairgrouped,
                    "split_random_official": r.split_random, "unstable": int(r.case in unstable), **rows[r.case]})
    write_manifest("manifest_deepjebpp.csv", man)
    train = [m for m in man if m["split"] == "train" and not m["unstable"]]
    stats = {"note": "RMS over training cases (split=train, unstable=0), each case weighted equally. "
                     "disp RMS is per component (sqrt of mean |u|^2 / 3). Divide targets by these.",
             "n_cases": len(train),
             "disp_rms_mm": {l: float(np.sqrt(np.mean([m[f"ms_disp_{l}"] for m in train]))) for l in LOADS},
             "vm_rms_mpa": {l: float(np.sqrt(np.mean([m[f"ms_vm_{l}"] for m in train]))) for l in LOADS}}
    with open(os.path.join(OUT, "stats.json"), "w") as fh:
        json.dump(stats, fh, indent=1)
    print(json.dumps(stats, indent=1))


def simjeb(workers):
    src = os.path.join(RAW, "SimJEB")
    os.makedirs(os.path.join(OUT, "simjeb"), exist_ok=True)
    meta = pd.read_csv(os.path.join(src, "all_bracket_metadata.csv"), encoding="utf-8", encoding_errors="replace")
    rows = run(simjeb_design, [str(i) for i in meta["id"]], workers, "simjeb")
    # SimJEB designs used as parents of DeepJEB++ cases: not a clean test for a DeepJEB++-trained model
    cases = pd.read_csv(os.path.join(RAW, "DeepJEB-PP", "reproducibility", "data_splits.csv"))["case"]
    parents = pd.concat([cases.str[:3], cases.str[4:7]]).astype(int).value_counts()
    man = []
    for r in meta.itertuples():
        man.append({"id": r.id, "category": r.category, "excluded_in_paper": int(r.id in SIMJEB_PAPER_EXCLUDED),
                    "deepjebpp_parent": int(r.id in parents.index),
                    "deepjebpp_children": int(parents.get(r.id, 0)),
                    "test_split_0": int(r.test_split_0), "test_split_1": int(r.test_split_1),
                    "test_split_2": int(r.test_split_2), "mass": r.mass, **rows[str(r.id)]})
    write_manifest("manifest_simjeb.csv", man)


def write_manifest(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(OUT, name), "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {name}: {len(rows)} rows", flush=True)


def copy_sources():
    dst = os.path.join(OUT, "sources")
    for sub, names in (("DeepJEB-PP", ["README.md", "README.txt", "LICENSE", "metadata.json", "deepjebpp_labels.csv",
                                       "REVISION.txt", "reproducibility"]),
                       ("SimJEB", ["README.txt", "all_bracket_metadata.csv"])):
        os.makedirs(os.path.join(dst, sub), exist_ok=True)
        for n in names:
            s = os.path.join(RAW, sub, n)
            if os.path.isdir(s):
                shutil.copytree(s, os.path.join(dst, sub, n), dirs_exist_ok=True)
            elif os.path.exists(s):
                shutil.copy2(s, os.path.join(dst, sub, n))
    for sub in ("SimJEB/simresults_csv/README_simresults.txt", "SimJEB/volmesh_vtk/README_volmesh.txt",
                "SimJEB/sample_files/README_sample_files.txt"):
        if os.path.exists(os.path.join(RAW, sub)):
            shutil.copy2(os.path.join(RAW, sub), os.path.join(dst, "SimJEB"))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8
    os.makedirs(OUT, exist_ok=True)
    copy_sources()
    if which in ("simjeb", "all"):
        simjeb(min(workers, 6))
    if which in ("deepjebpp", "all"):
        deepjebpp(workers)
