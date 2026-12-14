"""Gather the one-load Code_Aster runs of some SimJEB designs for the comparison picture: nodal von Mises stress
on the surface nodes of the dataset, the time of each run, and a check against the dataset's own stress.

Usage (TripoSG conda env):  python -I collect_aster.py ver 228 9 165 148 383 413
Output: solver_check/compare_<load>.npz (<id>_vm) and compare_<load>.json
Time: every Code_Aster step from reading the mesh to the nodal stress (export of the results left out).
"""
import json
import os
import re
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
CHECK, DATASET = os.path.join(HERE, "..", "solver_check"), os.path.join(HERE, "..", "TO_Train", "dataset", "simjeb")
LOADS = ("ver", "hor", "dia", "tor")
STEPS = ("LIRE_MAILLAGE", "AFFE_MODELE", "DEFI_MATERIAU", "AFFE_MATERIAU", "AFFE_CHAR_MECA", "MECA_STATIQUE", "CALC_CHAMP")


def step_seconds(message):
    lines, name, secs = open(message, encoding="utf-8", errors="replace").read().splitlines(), {}, dict.fromkeys(STEPS, 0.0)
    for i, line in enumerate(lines):
        if m := re.match(r"# Commande #(\d+)", line):
            name[m[1]] = next((k[1] for l in lines[i + 1:i + 6] if (k := re.search(r"\b([A-Z][A-Z_]{3,})\s*\(", l))), None)
        if (m := re.match(r"# Fin commande #(\d+).*elaps:\s*([\d.]+)s", line)) and name.get(m[1]) in secs:
            secs[name[m[1]]] += float(m[2])
    return secs


def mesh_nodes(mail):
    ids, xyz = [], []
    for line in open(mail):
        if line.startswith("N") and len(f := line.split()) == 4:
            ids.append(int(f[0][1:])), xyz.append([float(v) for v in f[1:]])
        elif line.startswith("TETRA4"):
            break
    return np.array(ids), np.array(xyz)


def main(load, designs):
    vm_out, info = {}, {}
    for k in designs:
        d = os.path.join(CHECK, f"simjeb_{k}_{load}")
        a, z = np.load(os.path.join(d, "aster_results.npz")), np.load(os.path.join(DATASET, f"{k}.npz"))
        ids, xyz = mesh_nodes(os.path.join(d, "mesh.mail"))
        dist, row = cKDTree(xyz).query(z["points"])
        assert dist.max() < 1e-2, f"{k}: surface nodes do not match the mesh ({dist.max():.3g} mm)"
        xx, yy, zz, xy, xz, yz = (a[f"{load}_{c}"] for c in ("SIXX", "SIYY", "SIZZ", "SIXY", "SIXZ", "SIYZ"))
        vm = np.sqrt(0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) + 3 * (xy ** 2 + xz ** 2 + yz ** 2))
        at = np.zeros(ids.max() + 1)
        at[a[f"{load}_node"]] = vm
        vm_out[f"{k}_vm"] = s = at[ids[row]].astype(np.float32)
        ref, secs = z["vm"][LOADS.index(load)], step_seconds(os.path.join(d, "message"))
        info[k] = {"seconds": round(sum(secs.values()), 2), "steps": secs, "mesh_nodes": len(ids), "surface_nodes": len(s),
                   "stress_vs_dataset_percent": float(100 * np.linalg.norm(s - ref) / np.linalg.norm(ref))}
        print(k, {**info[k], "steps": {n: round(v, 1) for n, v in secs.items()}}, flush=True)
    np.savez_compressed(os.path.join(CHECK, f"compare_{load}.npz"), **vm_out)
    json.dump(info, open(os.path.join(CHECK, f"compare_{load}.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
