"""Plot one design from the prepared dataset: geometry with bolts and loaded clevis, then von Mises
stress (top row) and displacement magnitude (bottom row) for the 4 load cases, on the surface.

Usage:  python -I plot_sample.py deepjebpp 187-142-diag_xz_mm_IS04
        python -I plot_sample.py simjeb 148
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(HERE, "..", "TO_Train", "dataset")
VIZ = os.path.join(HERE, "..", "viz")
LOADS = [("ver", "Vertical 35.6 kN"), ("hor", "Horizontal 37.8 kN"),
         ("dia", "Diagonal 42.3 kN"), ("tor", "Torsion 565 N m")]


def load(which, name):
    z = np.load(os.path.join(DATASET, which, name + ".npz"))
    vm = {k: z["vm"][i] for i, (k, _) in enumerate(LOADS)}
    um = {k: np.linalg.norm(z["disp"][i], axis=1) for i, (k, _) in enumerate(LOADS)}
    region = z["region"]
    return z["points"].astype(float), z["faces"], vm, um, np.flatnonzero(region == 1), np.flatnonzero(region == 2)


# ---------- drawing ----------

def view_basis(az, el):
    az, el = np.radians(az), np.radians(el)
    d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])  # towards the camera
    right = np.cross(-d, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, -d)
    return d, right, up


def draw(ax, P, T, face_rgb, az, el):
    d, r, u = view_basis(az, el)
    xy = np.stack([P @ r, P @ u], 1)
    depth = (P @ d)[T].mean(1)
    n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    light = 0.6 * d + 0.4 * u
    light /= np.linalg.norm(light)
    shade = 0.45 + 0.55 * np.abs(n @ light)
    order = np.argsort(depth)
    col = np.clip(face_rgb[order] * shade[order, None], 0, 1)
    ax.add_collection(PolyCollection(xy[T[order]], facecolors=col, edgecolors=col, linewidths=0.1))
    ax.set_xlim(xy[:, 0].min(), xy[:, 0].max())
    ax.set_ylim(xy[:, 1].min(), xy[:, 1].max())
    ax.set_aspect("equal")
    ax.axis("off")


def field_panel(fig, ax, P, T, values, title, unit, az, el, cmap):
    vf = values[T].mean(1)
    hi = np.percentile(values, 99)
    rgb = cmap(np.clip(vf / hi, 0, 1))[:, :3]
    draw(ax, P, T, rgb, az, el)
    ax.set_title(f"{title}\nmax {values.max():.3g} {unit}", fontsize=9)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, hi))
    fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.02, shrink=0.8).ax.tick_params(labelsize=7)


def main(which, name):
    P, T, vm, um, bolts, lug = load(which, name)
    az, el = -55, 28
    fig, axes = plt.subplots(2, 5, figsize=(22, 8.5))
    for row, (az_g, el_g) in enumerate([(az, el), (az + 180, el)]):
        rgb = np.tile([0.75, 0.75, 0.75], (len(T), 1))
        rgb[np.isin(T, bolts).all(1)] = [0.2, 0.4, 0.9]
        rgb[np.isin(T, lug).all(1)] = [0.9, 0.25, 0.2]
        draw(axes[row, 0], P, T, rgb, az_g, el_g)
        axes[row, 0].set_title("Bolts held (blue), load applied (red)" if row == 0 else "Back view", fontsize=9)
    for j, (k, label) in enumerate(LOADS):
        field_panel(fig, axes[0, j + 1], P, T, vm[k], f"{label}: von Mises", "MPa", az, el, plt.cm.turbo)
        field_panel(fig, axes[1, j + 1], P, T, um[k], f"{label}: |displacement|", "mm", az, el, plt.cm.viridis)
    title = {"deepjebpp": "DeepJEB++", "simjeb": "SimJEB"}[which]
    fig.suptitle(f"{title} design {name}: {len(P):,} surface nodes, {len(T):,} triangles", fontsize=12)
    fig.tight_layout()
    os.makedirs(VIZ, exist_ok=True)
    out = os.path.join(VIZ, f"{which}_{name}.png")
    fig.savefig(out, dpi=110)
    print(out, f"bolt nodes {len(bolts)}, load nodes {len(lug)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
