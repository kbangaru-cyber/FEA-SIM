"""Training curves of the bracket surrogates: loss, then validation displacement and stress error.
Draws geo1, and geo8 beside it once that run exists. Only epochs saved in a checkpoint are shown.

Usage (TripoSG conda env):  python -I plot_training.py
Output: viz/training_curves.png
"""
import csv
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "TO_Train", "model", "runs")
OUT = os.path.join(HERE, "..", "viz", "training_curves.png")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MODELS = {"geo1": "#257de0", "geo8": "#f47230"}


def read(name):
    """Per-epoch rows, and (epoch, loss) for every 200 updates of the saved epochs."""
    path = os.path.join(RUNS, f"{name}_sdf_q4096_s20261003", "metrics.csv")
    if not os.path.exists(path):
        return None
    rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(path))]
    per_epoch, last = rows[0]["step"] / (rows[0]["epoch"] + 1), rows[-1]["step"]
    fine = {}  # a resumed run repeats updates in the log: the later line replaces the earlier
    for line in open(os.path.join(RUNS, f"{name}_train.log"), errors="replace"):
        m = re.match(r"ep \d+ update (\d+) .*? loss ([\d.]+)", line)
        if m and int(m[1]) <= last:
            fine[int(m[1])] = float(m[2])
    return rows, sorted((u / per_epoch, v) for u, v in fine.items())


def main():
    runs = {n: r for n in MODELS if (r := read(n))}
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9.5, "axes.edgecolor": INK2, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), dpi=150)
    for name, (rows, fine) in runs.items():
        c, tag = MODELS[name], f"{name} " if len(runs) > 1 else ""
        x = [r["epoch"] + 1 for r in rows]
        axes[0].plot(*zip(*fine), color=c, lw=0.8, alpha=0.3)
        axes[0].plot(x, [r["train_loss"] for r in rows], color=c, lw=2, marker="o", ms=5, label=f"{tag}training designs")
        axes[0].plot(x, [r["val_loss"] for r in rows], color=c, lw=2, ls=(0, (4, 2)), marker="o", ms=5, mfc="white",
                     label=f"{tag}unseen designs")
        for ax, key in ((axes[1], "val_u_mag"), (axes[2], "val_vm")):
            y = [r[key] for r in rows]
            ax.plot(x, y, color=c, lw=2, marker="o", ms=5, label=name)
            for i in {0, y.index(min(y))} if len(runs) == 1 else {y.index(min(y))}:  # first and best epoch (best only for two runs: the first ones collide)
                ax.annotate(f"{y[i]:.1f}%", (x[i], y[i]), (0, -17 if y[i] == min(y) or y[i + 1] > y[i] else 8),
                            textcoords="offset points", ha="center", color=INK)
    axes[0].set_yscale("log")
    axes[0].set_yticks([0.15, 0.2, 0.3, 0.5, 1, 2], ["0.15", "0.2", "0.3", "0.5", "1", "2"])
    axes[0].minorticks_off()
    axes[0].legend(frameon=False, loc="upper right")
    if len(runs) > 1:
        axes[1].legend(frameon=False, loc="upper right")
    for ax, title in zip(axes, ("Loss (log scale)", "Displacement error, unseen designs (%)",
                                "Von Mises stress error, unseen designs (%)")):
        ax.set_title(title, loc="left", fontsize=10.5, pad=8)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.margins(x=0.08, y=0.14)
        ax.set_xlabel("epoch")
    axes[0].set_xlim(left=0)
    fig.suptitle(" and ".join(f"{n}: {int(r[0][-1]['epoch']) + 1} epochs" for n, r in runs.items()), x=0.04, y=0.98,
                 ha="left", fontsize=14, fontweight="bold")
    fig.subplots_adjust(left=0.04, right=0.98, top=0.82, bottom=0.12, wspace=0.18)
    fig.savefig(OUT, facecolor="white")
    print("wrote", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
