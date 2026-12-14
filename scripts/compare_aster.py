"""Compare a Code_Aster run with the SimJEB dataset values, node by node.

Two von Mises versions from Code_Aster, since the dataset does not say how its nodal stress was averaged:
  vm_elem: von Mises per element, then averaged at each node (Code_Aster SIEQ_NOEU)
  vm_tens: stress tensor averaged at each node, then von Mises (from SIGM_NOEU)

Usage:  python -I compare_aster.py 148
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = [("ver", "Vertical"), ("hor", "Horizontal"), ("dia", "Diagonal"), ("tor", "Torsion")]


def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def von_mises(xx, yy, zz, xy, xz, yz):
    return np.sqrt(0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) + 3 * (xy ** 2 + xz ** 2 + yz ** 2))


def main(design):
    d = os.path.join(HERE, "..", "solver_check", f"simjeb_{design}")
    csv = np.loadtxt(os.path.join(HERE, "..", "data", "SimJEB", "simresults_csv", f"{design}field.csv"),
                     delimiter=",", skiprows=1)
    ids, surf = csv[:, 0].astype(int), csv[:, 1] == 1
    row = np.full(ids.max() + 1, -1)
    row[ids] = np.arange(len(ids))
    a = np.load(os.path.join(d, "aster_results.npz"))
    report, fig, axes = {}, *plt.subplots(2, 4, figsize=(18, 8.5))
    for j, (k, label) in enumerate(CASES):
        c = 5 + 5 * j
        U_d, vm_d = csv[:, c:c + 3], csv[:, c + 4]
        r = row[a[k + "_node"]]
        U_a = np.zeros_like(U_d)
        U_a[r] = np.stack([a[k + "_DX"], a[k + "_DY"], a[k + "_DZ"]], 1)
        vm_elem, vm_tens = np.zeros(len(ids)), np.zeros(len(ids))
        vm_elem[r] = a[k + "_VMIS"]
        vm_tens[r] = von_mises(*(a[k + "_" + s] for s in ("SIXX", "SIYY", "SIZZ", "SIXY", "SIXZ", "SIYZ")))
        m_d, m_a = np.linalg.norm(U_d, axis=1), np.linalg.norm(U_a, axis=1)
        report[label] = {
            "nodes compared": int(len(set(r))),
            "displacement rel L2 %": 100 * rel_l2(U_a, U_d),
            "max |U| mm (dataset, aster)": [float(m_d.max()), float(m_a.max())],
            "vm (element avg) rel L2 % all nodes": 100 * rel_l2(vm_elem, vm_d),
            "vm (element avg) rel L2 % surface": 100 * rel_l2(vm_elem[surf], vm_d[surf]),
            "vm (tensor avg) rel L2 % all nodes": 100 * rel_l2(vm_tens, vm_d),
            "vm (tensor avg) rel L2 % surface": 100 * rel_l2(vm_tens[surf], vm_d[surf]),
            "p95 vm MPa (dataset, elem, tensor)": [float(np.percentile(v, 95)) for v in (vm_d, vm_elem, vm_tens)],
            "max vm MPa (dataset, elem, tensor)": [float(v.max()) for v in (vm_d, vm_elem, vm_tens)],
        }
        best = vm_elem if report[label]["vm (element avg) rel L2 % all nodes"] < report[label]["vm (tensor avg) rel L2 % all nodes"] else vm_tens
        for ax, x, y, unit, name in ((axes[0, j], m_d, m_a, "mm", "|displacement|"), (axes[1, j], vm_d, best, "MPa", "von Mises")):
            hi = np.percentile(x, 99.9)
            ax.hexbin(x, y, gridsize=120, bins="log", extent=(0, hi, 0, hi), cmap="Blues", mincnt=1)
            ax.plot([0, hi], [0, hi], "r-", lw=0.8)
            ax.set_xlim(0, hi), ax.set_ylim(0, hi), ax.set_aspect("equal")
            ax.set_xlabel(f"SimJEB dataset ({unit})", fontsize=8)
            ax.set_ylabel(f"Code_Aster ({unit})", fontsize=8)
            err = rel_l2(U_a, U_d) if name == "|displacement|" else rel_l2(best, vm_d)
            ax.set_title(f"{label}: {name}, rel L2 {100 * err:.2f}%", fontsize=9)
            ax.tick_params(labelsize=7)
    fig.suptitle(f"SimJEB design {design}: Code_Aster vs dataset (OptiStruct), every node", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "..", "viz", f"aster_vs_simjeb_{design}.png"), dpi=110)
    with open(os.path.join(d, "comparison.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
