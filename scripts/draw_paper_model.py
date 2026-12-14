"""Flow chart of the arXiv 2612.12282 surrogate (GeoTransolver on DeepJEB): data, inputs, model, training,
with a short reason under each part. Output: viz/paper_geotransolver_flowchart.png"""
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
COL = {"data": "#e3edfb", "input": "#fff1dc", "model": "#e2f4e8", "train": "#efe4fa", "result": "#fde2e2", "note": "#f4f4f4"}
EDGE = {"data": "#4a74b5", "input": "#c98a2b", "model": "#3c9a5f", "train": "#8657b8", "result": "#c0504d", "note": "#888888"}
LINE, WHY_LINE, TITLE, PAD, GAP = 0.86, 0.84, 1.2, 0.9, 1.1

fig = plt.figure(figsize=(24, 15.5))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 66)
ax.axis("off")


def wrap(text, w):
    chars = int(w * 3.55)
    return [l for part in text.split("\n") for l in textwrap.wrap(part, chars)] if text else []


def height(w, body, why):
    h = TITLE + PAD + LINE * len(wrap(body, w))
    return h + (0.2 + WHY_LINE * len(wrap("Why: " + why, w)) if why else 0)


def box(x, top, w, kind, title, body="", why=""):
    """Draw a box hanging from `top`; return (x, y, w, h)."""
    h = height(w, body, why)
    y = top - h
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.6",
                                fc=COL[kind], ec=EDGE[kind], lw=1.6))
    ty = top - 0.75
    ax.text(x + 0.6, ty, title, fontsize=10.5, fontweight="bold", va="top", color="#222222")
    ty -= TITLE
    for line in wrap(body, w):
        ax.text(x + 0.6, ty, line, fontsize=9.3, va="top", color="#222222")
        ty -= LINE
    if why:
        ty -= 0.2
        for line in wrap("Why: " + why, w):
            ax.text(x + 0.6, ty, line, fontsize=9.1, va="top", style="italic", color="#1d6b2c")
            ty -= WHY_LINE
    return x, y, w, h


def stack(x, top, w, items):
    out = []
    for kind, title, body, why in items:
        b = box(x, top, w, kind, title, body, why)
        out.append(b)
        top = b[1] - GAP
    return out


def arrow(p0, p1, rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=16, lw=1.5, color="#555555",
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


right = lambda b: (b[0] + b[2] + 0.3, b[1] + b[3] / 2)
left = lambda b: (b[0] - 0.3, b[1] + b[3] / 2)
top_c = lambda b: (b[0] + b[2] / 2, b[1] + b[3] + 0.3)
bot_c = lambda b: (b[0] + b[2] / 2, b[1] - 0.3)

ax.text(50, 65.4, "Paper model (arXiv 2612.12282): GeoTransolver trained on DeepJEB, best variant 'full mesh + SDF'",
        fontsize=15, fontweight="bold", ha="center", va="top")
TOP = 61.6
for x, t in ((1, "1. Data"), (22.5, "2. Inputs (per node, plus global)"),
             (52.5, "3. Model: GeoTransolver, 5.1M parameters"), (81.5, "4. Training and result")):
    ax.text(x, 63.1, t, fontsize=13, fontweight="bold", va="center", color="#333333")

data = stack(1, TOP, 19, [
    ("data", "DeepJEB (original)",
     "2,138 generated brackets from 262 seed designs\n1,740 train, 193 validation, 205 test\n"
     "10-node tet meshes, 121k to 381k nodes\n4 load cases per bracket: 6,960 training cases\n"
     "Targets at every node: displacement (x, y, z) and von Mises stress",
     "one family of similar brackets, every node labelled by FEM, enough designs for a 5M model"),
    ("data", "Target scaling",
     "Each field divided by its RMS over the training set, per load case. No mean subtracted.",
     "torsion answers are much smaller than the others; scaling gives every load case equal weight"),
])

inputs = stack(22.5, TOP, 27, [
    ("input", "Position (x, y, z)", "in units of 100 mm", "keeps numbers near 1 for stable training"),
    ("input", "Region label (one-hot)", "interior, free surface, bolted face, loaded clevis face",
     "the mesh alone does not say where the part is held or pushed"),
    ("input", "Radius pooling (two scales)",
     "neighbours within 5 mm and 20 mm (up to 64 each) -> small shared network on relative positions -> max",
     "local shape at two sizes: wall thickness, hole edges, curvature"),
    ("input", "Signed-distance stencil (their key addition)",
     "distance to the surface on a 3x3x3 grid around the node, at 0.5, 2 and 6 mm (81 values) -> small network "
     "whose output starts at zero",
     "shows how close the node is to a surface in every direction: notches, fillets and thin walls where stress "
     "concentrates. Starting at zero means it can only add. Stress error 8.1% -> 6.6%"),
    ("input", "Load case (global, one-hot of 4)", "", "the same bracket has 4 different answers"),
    ("input", "Geometry context (global)", "whole part as a coarse point cloud, one point per 2 mm",
     "lets every node see the overall shape, so the load path"),
])

embed = box(52.5, TOP, 26.5, "model", "Embed", "node features -> 192 numbers per node")
block_top = embed[1] - GAP - 1.6
blocks = stack(53.3, block_top, 25, [
    ("model", "Physics-attention (Transolver)",
     "softly sort all nodes into 256 slices -> attention between the 256 slice summaries (6 heads) -> "
     "send the result back to every node",
     "cost grows only linearly with node count (100k+ nodes); nodes with similar physics exchange information "
     "even when far apart, e.g. clevis and bolts, so the load path is seen in one step"),
    ("model", "Cross-attention to context", "every node attends to the geometry context and the load case",
     "each node's answer depends on the whole shape and on how it is loaded"),
    ("model", "MLP + residual connections", "", "per-node refinement; residuals keep 8 stacked blocks easy to train"),
])
cy = blocks[-1][1] - 0.8
ax.add_patch(FancyBboxPatch((52.5, cy), 26.5, block_top + 1.2 - cy, boxstyle="round,pad=0.25,rounding_size=0.6",
                            fc="none", ec=EDGE["model"], lw=1.6, ls="--"))
ax.text(78.6, block_top + 0.85, "x 8 blocks", fontsize=11, fontweight="bold", ha="right", va="top", color=EDGE["model"])
head = box(52.5, cy - GAP - 0.3, 26.5, "model", "Output head",
           "4 numbers per node: displacement x, y, z and von Mises stress (scaled)",
           "one network predicts both fields at every node of the volume mesh")

train = stack(81.5, TOP, 17.8, [
    ("train", "Loss", "mean squared error on scaled fields; weight 1/3 per displacement component, 1 for stress",
     "displacement and stress count equally"),
    ("train", "Whole mesh per step", "all nodes of one case, no subsampling",
     "stress peaks sit at a few nodes; sampling could miss them"),
    ("train", "Optimizer and schedule",
     "Muon for weight matrices, AdamW for the rest\nlearning rate 2e-3, 2-epoch warm-up, cosine to 2e-4\n100 epochs",
     "Muon tends to train transformer weights faster (my reading, not stated in the paper)"),
    ("train", "Hardware", "4 x H100 80 GB, one case per GPU, bf16 and activation checkpointing, about 80 hours",
     "the largest meshes need up to 75 GB per GPU"),
    ("result", "Result", "DeepJEB test: 3.1% displacement, 6.6% stress\nabout 0.5 s per case on one GPU\n"
     "SimJEB with no retraining: 37.4% displacement, 38.3% stress", ""),
])

# arrows: data -> inputs, inputs -> embed / cross-attention, through the stack, head -> loss
arrow(right(data[0]), (22.2, right(data[0])[1]))
for b in inputs[:4]:
    arrow(right(b), left(embed))
for b in inputs[4:]:
    arrow(right(b), left(blocks[1]))
arrow(bot_c(embed), (65.75, block_top + 1.5))
arrow((65.75, cy - 0.3), top_c(head))
for a, b in zip(train, train[1:]):
    arrow(bot_c(a), top_c(b))
gx = 80.25  # route the prediction up the gap between model and training columns
hy, ly = right(head)[1], left(train[0])[1]
ax.plot([right(head)[0], gx, gx], [hy, hy, ly], color="#555555", lw=1.5)
arrow((gx, ly), left(train[0]))
ax.text(gx - 0.35, (hy + ly) / 2, "prediction vs scaled target", rotation=90, fontsize=8.5, ha="right",
        va="center", color="#555555")

bottom_top = min(b[1] for b in inputs + train + [head]) - 1.6
note = box(1, bottom_top, 98.3, "note", "Why this design works, and where it stops",
    "Advantages: (1) works on any mesh, since nodes are points and no grid is needed. (2) cost grows linearly with the "
    "number of nodes, thanks to the 256 slices. (3) far-apart parts of the bracket exchange information in one layer. "
    "(4) explicit local geometry (distance stencil, pooling) for the stress hot spots that plain coordinates cannot show.\n"
    "Limits: the load is a label for 4 fixed cases, not a force, so a new load cannot be given; one bracket family of "
    "1,740 designs from 262 seeds; on real SimJEB brackets it falls to 38% stress error without retraining.\n"
    "Our test: the same kind of model trained on DeepJEB++ (15,360 designs) and scored on SimJEB, to see whether more "
    "data closes that gap.")

y0 = note[1] - 1.0  # crop the empty space below, keeping the drawing scale
fig.set_size_inches(24, 15.5 * (66 - y0) / 66)
ax.set_ylim(y0, 66)
out = os.path.join(HERE, "..", "viz", "paper_geotransolver_flowchart.png")
fig.savefig(out, dpi=110, bbox_inches="tight", pad_inches=0.3)
print(out)
