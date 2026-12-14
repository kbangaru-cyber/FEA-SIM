"""Result figures for the write-up: geo1 against geo8 and the paper, and network against Code_Aster speed.

Usage (any Python with matplotlib):  python -I plot_results.py
Outputs in viz/:
  test_error_by_epoch.png    SimJEB split 0 test error per tested epoch, with the paper's zero-shot result
  equal_epoch_11.png         geo1 and geo8 after the same 11 epochs, on every test set
  speed_vs_code_aster.png    time for one load case on six SimJEB brackets
  architecture_geo1_geo8.png where the geometry enters the network in each variant
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
RUNS = os.path.join(ROOT, "TO_Train", "model", "runs")
VIZ = os.path.join(ROOT, "viz")
INK, INK2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
MODELS = {"geo1": "#257de0", "geo8": "#f47230"}
LABELS = {"geo1": "geo1: geometry in block 1 only", "geo8": "geo8: geometry in all 8 blocks"}
PAPER = {"u_mag": 37.4, "vm": 38.3}  # arXiv 2612.12282, trained on DeepJEB, zero-shot on SimJEB split 0
TESTS = {"geo1": {11: "test_best", 20: "test_epoch20"},
         "geo8": {5: "test_epoch05", 8: "test_epoch08", 11: "test_epoch11", 14: "test_epoch14"}}
SETS = {"deepjebpp_test": "DeepJEB++ test\n(1,994 generated)", "simjeb_split0": "SimJEB split 0\n(77 real)",
        "simjeb_clean": "SimJEB clean\n(327 real)"}
FIELDS = {"u_mag": "Displacement error (%)", "vm": "Von Mises stress error (%)"}


def results(model, epoch):
    path = os.path.join(RUNS, f"{model}_sdf_q4096_s20261003", TESTS[model][epoch], "results.json")
    r = json.load(open(path))
    assert r["epoch"] + 1 == epoch, (path, r["epoch"])
    return r["sets"]


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=10.5, pad=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)


def test_by_epoch():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), dpi=150)
    for ax, (key, title) in zip(axes, FIELDS.items()):
        for m, c in MODELS.items():
            ep = sorted(TESTS[m])
            y = [results(m, e)["simjeb_split0"]["overall"][key] for e in ep]
            ax.plot(ep, y, color=c, lw=2, marker="o", ms=6, label=LABELS[m])
            ax.annotate(f"{y[-1]:.1f}", (ep[-1], y[-1]), (7, 0), textcoords="offset points", va="center", color=INK)
        ax.axhline(PAPER[key], color=REF, lw=1.5, ls=(0, (4, 3)))
        ax.annotate(f"paper {PAPER[key]}", (4.6, PAPER[key]), (0, 4), textcoords="offset points", color=INK2,
                    va="bottom")
        ax.set_xticks([5, 8, 11, 14, 17, 20])
        ax.set_xlim(4, 22.5)
        ax.set_xlabel("training epoch", color=INK2)
        style(ax, title)
    axes[0].set_ylim(30, 45)
    axes[1].set_ylim(30, 55)
    axes[0].legend(frameon=False, loc="lower left")
    fig.suptitle("Test error on 77 real SimJEB brackets never seen in training", x=0.02, y=0.98, ha="left",
                 fontsize=13, fontweight="bold")
    fig.text(0.02, 0.015, "Paper: arXiv 2612.12282, geometry in all 8 blocks, trained on DeepJEB and scored on all "
             "volume nodes. Ours: trained on DeepJEB++, scored on surface nodes.", color=INK2, fontsize=8.5)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.8, bottom=0.2, wspace=0.18)
    save(fig, "test_error_by_epoch.png")


def equal_epoch():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), dpi=150)
    r = {m: results(m, 11) for m in MODELS}
    w = 0.36
    for ax, (key, title) in zip(axes, FIELDS.items()):
        for k, (m, c) in enumerate(MODELS.items()):
            xs = [i + (k - 0.5) * w for i in range(len(SETS))]
            ys = [r[m][s]["overall"][key] for s in SETS]
            ax.bar(xs, ys, w, color=c, edgecolor="white", lw=2, label=LABELS[m])
            for x, y in zip(xs, ys):
                ax.annotate(f"{y:.1f}", (x, y), (0, 3), textcoords="offset points", ha="center", va="bottom",
                            color=INK, fontsize=8.5)
        ax.set_xticks(range(len(SETS)), SETS.values(), color=INK2)
        ax.set_ylim(0, 58)
        style(ax, title)
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("geo1 and geo8 after the same 11 epochs (lower is better)", x=0.02, y=0.98, ha="left",
                 fontsize=13, fontweight="bold")
    fig.text(0.02, 0.015, "Relative L2 error over surface nodes, mean over designs and the 4 load cases. "
             "One training run per model.", color=INK2, fontsize=8.5)
    fig.subplots_adjust(left=0.05, right=0.98, top=0.8, bottom=0.22, wspace=0.14)
    save(fig, "equal_epoch_11.png")


def speed():
    net = json.load(open(os.path.join(RUNS, "geo1_sdf_q4096_s20261003", "test_best", "simjeb_times.json")))
    fea = json.load(open(os.path.join(ROOT, "solver_check", "compare_ver.json")))
    ids = sorted(net, key=lambda d: fea[d]["mesh_nodes"])
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    for row, d in enumerate(ids):
        a, b = net[d], fea[d]["seconds"]
        ax.plot([a, b], [row, row], color=GRID, lw=3, zorder=1, solid_capstyle="round")
        ax.scatter([a], [row], s=60, color=MODELS["geo1"], zorder=3, edgecolor="white", lw=1.5,
                   label="network (GPU)" if row == 0 else None)
        ax.scatter([b], [row], s=60, color=INK2, zorder=3, edgecolor="white", lw=1.5,
                   label="Code_Aster (CPU)" if row == 0 else None)
        ax.annotate(f"{b / a:.0f}x faster", (b, row), (9, 0), textcoords="offset points", va="center", color=INK,
                    fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.3, 1, 3, 10, 30], ["0.1 s", "0.3 s", "1 s", "3 s", "10 s", "30 s"])
    ax.minorticks_off()
    ax.set_xlim(0.1, 60)
    ax.set_yticks(range(len(ids)), [f"design {d}\n{fea[d]['mesh_nodes'] / 1000:.0f}k nodes" for d in ids],
                  color=INK2, fontsize=8.5)
    style(ax, "")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8.5, borderaxespad=0.2)
    fig.suptitle("Time to solve one load case on six SimJEB brackets", x=0.02, y=0.97, ha="left", fontsize=13,
                 fontweight="bold")
    fig.text(0.02, 0.02, "Network: geo1 on an RTX 5080 Laptop GPU, median of 5 runs, mesh file to stress. "
             "Code_Aster 18.1: mesh read to stress, Core Ultra 9 285H.", color=INK2, fontsize=8)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.8, bottom=0.17)
    save(fig, "speed_vs_code_aster.png")


def architecture():
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=150)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 48.5)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#f2f2f2", ec="#bfbfbf", color=INK, size=8.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=color, fontsize=size)

    def arrow(x0, y0, x1, y1, color, lw=1.4):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, color=color, lw=lw,
                                     shrinkA=0, shrinkB=0))

    xs = [14 + i * 8.6 for i in range(8)]  # block positions
    span = (xs[0], xs[-1] + 5.6 - xs[0])
    for top, model in ((25, "geo8"), (0, "geo1")):
        c = MODELS[model]
        ax.text(0.5, top + 21.5, LABELS[model] + (" (as in the paper)" if model == "geo8" else " (our change)"),
                fontsize=10.5, fontweight="bold", color=INK, va="center")
        ax.text(55, top + 21.5, "every block cross-attends to the geometry" if model == "geo8" else
                "blocks 2 to 8 cross-attend to the load case only", color=INK2, fontsize=8.5, va="center")
        yg, yb, yl = top + 15.5, top + 8.5, top + 2  # geometry box, blocks, load-case box
        box(span[0], yg, span[1], 3, "geometry: 2 mm point cloud of the part", fc="white", ec=c)
        box(span[0], yl, span[1], 3, "load case: one of 4", fc="white", ec=INK2)
        box(0.5, yb, 9, 4, "node\nfeatures")
        for i, x in enumerate(xs):
            box(x, yb, 5.6, 4, f"block\n{i + 1}")
            arrow((xs[i - 1] + 6.2) if i else 10.1, yb + 2, x - 0.4, yb + 2, INK2, 1)
            if model == "geo8" or i == 0:
                arrow(x + 2.8, yg - 0.4, x + 2.8, yb + 4.4, c, 1.6)
            arrow(x + 2.8, yl + 3.4, x + 2.8, yb - 0.4, "#b3b3b3", 1)
        box(85.4, yb, 14, 4, "displacement\nand stress")
        arrow(xs[-1] + 6.2, yb + 2, 85, yb + 2, INK2, 1)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    save(fig, "architecture_geo1_geo8.png")


def save(fig, name):
    path = os.path.join(VIZ, name)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print("wrote", os.path.abspath(path))


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9.5, "axes.edgecolor": INK2, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    test_by_epoch()
    equal_epoch()
    speed()
    architecture()
