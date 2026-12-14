"""Animated GIF of von Mises stress on six SimJEB brackets: one or more neural networks beside Code_Aster, same mesh.

Isometric view, one picture per method for every bracket with the time each method took (3 brackets per row with
one network, 2 per row with more). Brackets start gray. The
load ramps up on the clevis holes (arrows, sparse to dense, with the force above them); then the stress spreads
from the clevis towards the bolts, holds, and all brackets make one full turn. All pictures of a bracket share
one colour scale, taken from Code_Aster; its top value is printed below.

Usage (TripoSG conda env):  python -I render_stress_gif.py <test_dir> [<test_dir> ...] [--load ver] [--still] [--out x.gif]
  one <test_dir> per network: a run's test folder holding test.py's per_case.csv and results.json and
  predict_simjeb.py's output (for example runs/geo1_sdf_q4096_s20261003/test_epoch20); collect_aster.py for the solver
  --still writes one painted frame as a PNG instead, to check the picture
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # -I leaves the script folder off the path
import render_helpers as R  # noqa: E402  (camera, rasterizer, sweep and panel shading)

DATASET = os.path.join(HERE, "..", "TO_Train", "dataset")
CHECK = os.path.join(HERE, "..", "solver_check")
# index, name, amount, unit, direction (None: around the vertical axis)
LOADS = {"ver": (0, "vertical load", 35.6, "kN", (0, 0, 1)), "hor": (1, "horizontal load", 37.8, "kN", (-1, 0, 0)),
         "dia": (2, "diagonal load", 42.3, "kN", (-0.669, 0, 0.743)), "tor": (3, "torsion", 565, "N m", None)}
CELL_W, CELL_H, GAP, AZ0, RAMP_S, TURN_S = 310, 300, 40, 80.0, 1.6, 6.0  # a cell is one picture of one method
ARROW, N_ARROWS, ARROW_MM = (79, 195, 247), 20, 28.0
# one warm hue from light (low stress) to dark (high stress)
STOPS = np.array([[252, 243, 226], [253, 212, 158], [252, 141, 89], [215, 48, 31], [127, 0, 0]]) / 255.0


def cmap(t):
    s = np.clip(t, 0, 1) * (len(STOPS) - 1)
    i = np.minimum(s.astype(int), len(STOPS) - 2)
    f = (s - i)[..., None]
    return STOPS[i] * (1 - f) + STOPS[i + 1] * f


def buffers(it, az, scale):
    """Per-pixel distance from the clevis, colour, shading and coverage, as R.frame_panel wants them: one set
    per network and one for Code_Aster, which differ in colour only."""
    f, r, u = R.camera(AZ0 + az)
    W, H = CELL_W * R.SS, CELL_H * R.SS
    Q = it["P"] - it["c"]
    uv = np.stack([Q @ r * scale + W / 2, -(Q @ u) * scale + H / 2], 1)
    tid, w = (a.cpu().numpy() for a in R.rasterize(uv, Q @ f, it["tri"], W, H))
    hit = tid >= 0
    tv = it["tri"][np.where(hit, tid, 0)]
    interp = lambda a: (a[tv] * (w[..., None] if a.ndim == 2 else w)).sum(2)
    n = interp(it["vn"])
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    n = np.where((n @ -f)[..., None] < 0, -n, n)
    light = -f + 0.6 * u - 0.5 * r
    light /= np.linalg.norm(light)
    half = (light - f) / np.linalg.norm(light - f)
    base = {"x": interp(it["dist"]), "hit": hit.astype(float), "diffuse": 0.38 + 0.62 * np.clip(n @ light, 0, 1),
            "spec": 0.12 * np.clip(n @ half, 0, 1) ** 48}
    return [{**base, "color": cmap(interp(vm) / it["top"])} for vm in (*it["networks"], it["solver"])]


def load_arrows(clevis, direction):
    """Start points and unit directions of the arrows. The load is the same at every node of the clevis holes,
    so the arrows are an even pick of those nodes: around each hole in turn, then shuffled so that any
    number of them covers both holes."""
    c = clevis.mean(0)
    q = clevis - c
    around = clevis[np.lexsort((np.arctan2(q[:, 2], q[:, 0]), q[:, 1] > 0))]
    at = around[np.linspace(0, len(around) - 1, N_ARROWS).round().astype(int)]
    at = at[np.random.default_rng(0).permutation(N_ARROWS)]
    d = np.cross([0, 0, 1], at - c) if direction is None else np.tile(np.array(direction, float), (N_ARROWS, 1))
    return at, d / np.linalg.norm(d, axis=1, keepdims=True)


def draw_load(panel, it, az, scale, frac, amount, unit, label=True):
    """The load arrows on one panel, as many as the share `frac` of the full load, and the force above them
    (unless label is False)."""
    n = int(round(frac * N_ARROWS))
    if n == 0:
        return panel
    f, r, u = R.camera(AZ0 + az)
    AA = 3  # drawn larger, then shrunk, for smooth edges
    to_px = lambda q: AA * np.stack([(q - it["c"]) @ r * scale / R.SS + CELL_W / 2,
                                     -((q - it["c"]) @ u) * scale / R.SS + CELL_H / 2], 1)
    tail, tip = to_px(it["at"]), to_px(it["at"] + ARROW_MM * it["dir"])
    ov = Image.new("RGBA", (CELL_W * AA, CELL_H * AA), (*R.BG, 0))
    d = ImageDraw.Draw(ov)
    for i in np.argsort(-(it["at"] @ f)):  # far arrows first
        v = tip[i] - tail[i]
        if i >= n or np.linalg.norm(v) < 1:
            continue
        v /= np.linalg.norm(v)
        side, base = np.array([-v[1], v[0]]), tip[i] - 6 * AA * v
        head = [tuple(tip[i]), tuple(base + 3.4 * AA * side), tuple(base - 3.4 * AA * side)]
        d.line([tuple(tail[i]), tuple(base)], fill=R.BG, width=4 * AA)       # dark rim keeps arrows apart
        d.line(head + head[:2], fill=R.BG, width=2 * AA)
        d.line([tuple(tail[i]), tuple(base)], fill=ARROW, width=2 * AA)
        d.polygon(head, fill=ARROW)
    text = f"{amount * frac:.1f} {unit}" if unit == "kN" else f"{amount * frac:.0f} {unit}"
    if label:
        d.text((tip[:, 0].mean(), tip[:, 1].min() - 5 * AA), text, font=ImageFont.truetype(R.FONT_B, 15 * AA), fill=R.INK,
               anchor="mb", stroke_width=2 * AA, stroke_fill=R.BG)
    ov = ov.resize((CELL_W, CELL_H), Image.Resampling.LANCZOS)
    return np.asarray(Image.alpha_composite(Image.fromarray(panel).convert("RGBA"), ov).convert("RGB"))


def layout(pairs, items, methods, cols, title, subtitle, header_h=80, label_h=80, bar_h=56):
    COLS, pw = cols, len(methods) * CELL_W
    W = COLS * pw + (COLS + 1) * GAP
    img = Image.new("RGB", (W, header_h + -(-len(pairs) // COLS) * (CELL_H + label_h) + bar_h), R.BG)
    d = ImageDraw.Draw(img)
    font = lambda size, bold=False: ImageFont.truetype(R.FONT_B if bold else R.FONT, size)
    d.text((GAP, 14), title, font=font(24, True), fill=R.INK)
    d.text((GAP, 48), subtitle, font=font(15), fill=R.INK2)
    for i, (pair, it) in enumerate(zip(pairs, items)):
        x, y = GAP + (i % COLS) * (pw + GAP), header_h + (i // COLS) * (CELL_H + label_h)
        for k, (panel, method) in enumerate(zip(pair, methods)):
            img.paste(Image.fromarray(panel), (x + k * CELL_W, y))
            secs = it["seconds"][k]
            text = f"{secs:.2f} s" if secs < 1 else f"{secs:.1f} s" if secs < 10 else f"{secs:.0f} s"
            cx, ty = x + k * CELL_W + CELL_W // 2, y + CELL_H
            w1, w2 = d.textlength(method + "  ", font=font(15)), d.textlength(text, font=font(17, True))
            d.text((cx - (w1 + w2) / 2, ty + 16), method, font=font(15), fill=R.INK2, anchor="ls")
            d.text((cx - (w1 + w2) / 2 + w1, ty + 16), text, font=font(17, True), fill=R.INK, anchor="ls")
        d.text((x + pw // 2, y + CELL_H + 30), it["line"], font=font(14), fill=R.INK2, anchor="mt")
    rows, row_h = -(-len(pairs) // COLS), CELL_H + label_h  # lines between the brackets
    bottom = header_h + rows * row_h - 16
    for c in range(1, COLS):
        x = GAP // 2 + c * (pw + GAP)
        d.line([(x, header_h), (x, bottom)], fill=(120, 120, 120), width=2)
    for r in range(1, rows):
        d.line([(GAP, header_h + r * row_h - 16), (W - GAP, header_h + r * row_h - 16)], fill=(120, 120, 120), width=2)
    bw, bx, by = 420, (W - 420) // 2, img.height - bar_h + 10
    img.paste(Image.fromarray((cmap(np.linspace(0, 1, bw))[None].repeat(12, 0) * 255).astype(np.uint8)), (bx, by))
    d.text((bx - 12, by + 6), "0", font=font(14), fill=R.INK2, anchor="rm")
    d.text((bx + bw + 12, by + 6), "top of each bracket's scale", font=font(14), fill=R.INK2, anchor="lm")
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test_dirs", nargs="+")
    ap.add_argument("--load", default="ver", choices=LOADS)
    ap.add_argument("--still", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "viz", "simjeb_stress_prediction.gif"))
    args = ap.parse_args()
    li, load_name, amount, unit, direction = LOADS[args.load]
    nets = []  # per network: name, epoch, predictions, seconds, stress error per design
    for test_dir in args.test_dirs:
        res = json.load(open(os.path.join(test_dir, "results.json")))
        nets.append({"name": res["variant"], "epoch": res["epoch"] + 1,
                     "pred": np.load(os.path.join(test_dir, "simjeb_predictions.npz")),
                     "secs": json.load(open(os.path.join(test_dir, "simjeb_times.json"))),
                     "err": {r["design"]: float(r["vm"]) for r in csv.DictReader(open(os.path.join(test_dir, "per_case.csv")))
                             if r["family"] == "simjeb" and r["load"] == args.load}})
    one = len(nets) == 1
    methods = ["Neural network"] if one else [f"{n['name']} network" for n in nets]
    methods.append("Code_Aster")
    cols = 3 if one else 2
    solver = np.load(os.path.join(CHECK, f"compare_{args.load}.npz"))
    solver_info = json.load(open(os.path.join(CHECK, f"compare_{args.load}.json")))
    cat = {r["id"]: r["category"] for r in csv.DictReader(open(os.path.join(DATASET, "manifest_simjeb.csv")))}
    items = []
    for key in (k[:-3] for k in nets[0]["pred"].files if k.endswith("_vm")):
        z = np.load(os.path.join(DATASET, "simjeb", key + ".npz"))
        P = z["points"].astype(np.float64)
        vm = solver[key + "_vm"].astype(np.float64)
        top = float(f"{np.percentile(vm, 98):.2g}")
        at, dirs = load_arrows(P[z["region"] == 2], direction)
        errors = (f"network error {nets[0]['err'][key]:.0f}%" if one else
                  "error " + ", ".join(f"{n['name']} {n['err'][key]:.0f}%" for n in nets))
        items.append({"P": P, "at": at, "dir": dirs, "tri": z["faces"].astype(np.int64), "vn": z["normals"].astype(np.float64),
                      "networks": [n["pred"][key + "_vm"][li].astype(np.float64) for n in nets], "solver": vm, "top": top,
                      "c": (P.min(0) + P.max(0)) / 2, "dist": np.linalg.norm(P - P[z["region"] == 2].mean(0), axis=1),
                      "seconds": (*(n["secs"][key] for n in nets), solver_info[key]["seconds"]),
                      "line": f"{cat[key].capitalize()} bracket, SimJEB {key}     {solver_info[key]['mesh_nodes']:,} mesh nodes     "
                              f"{errors}     scale to {top:g} MPa"})
    # one scale for all brackets at every angle, so none is cut off while turning
    hr = hu = 0.0
    for az in range(0, 360, 15):
        _, r, u = R.camera(az)
        for it in items:
            hr, hu = max(hr, np.abs((it["P"] - it["c"]) @ r).max()), max(hu, np.abs((it["P"] - it["c"]) @ u).max())
    scale = R.SS * min(0.96 * CELL_W / (2 * hr), 0.96 * CELL_H / (2 * hu))
    if one:
        title = f"Von Mises stress, {load_name} {amount:g} {unit}: neural network and Code_Aster on the same mesh"
        subtitle = (f"Real SimJEB brackets the network ({nets[0]['name']}, {nets[0]['epoch']} epochs) never trained on. "
                    "Times are for this one load, on this PC: network on the GPU, Code_Aster on the CPU. Blue arrows: the load.")
    else:
        title = f"Von Mises stress, {load_name} {amount:g} {unit}: {len(nets)} neural networks and Code_Aster on the same mesh"
        subtitle = ("Real SimJEB brackets the networks never trained on. " +
                    ", ".join(f"{n['name']}: {n['epoch']} epochs" for n in nets) +
                    ". Times are for this one load: networks on the GPU, Code_Aster on the CPU. Blue arrows: the load.")
    steps = [int(round(t * R.FPS)) for t in (RAMP_S, R.SWEEP_S, R.HOLD_S, R.FADE_S)]
    end = sum(steps[:3])

    def show(bufs, k, az=0.0):
        frac = min(1.0, (k + 1) / steps[0]) if k < end else 1 - (k - end + 1) / steps[3]
        pairs = [[draw_load(R.frame_panel(b, *R.sweep(k, it["dist"].min(), it["dist"].max(), *steps)), it, az, scale, frac,
                            amount, unit) for b in two] for two, it in zip(bufs, items)]
        return layout(pairs, items, methods, cols, title, subtitle)

    painted, n_turn = steps[0] + steps[1] + 1, int(TURN_S * R.FPS)
    bufs = [buffers(it, 0, scale) for it in items]
    if args.still:
        png = args.out.replace(".gif", "_still.png")
        show(bufs, painted).save(png)
        print("wrote", png)
        return
    frames = [show(bufs, k) for k in range(end)]
    for j in range(1, n_turn + 1):
        az = 360.0 * j / n_turn
        frames.append(show([buffers(it, az, scale) for it in items], painted, az))
        if j % 20 == 0:
            print(f"turn frame {j}/{n_turn}", flush=True)
    frames += [show(bufs, k) for k in range(end, sum(steps))]
    probe = [frames[i] for i in (0, steps[0] + steps[1] // 2, painted, end + n_turn // 2)]
    sheet = Image.new("RGB", (frames[0].width, frames[0].height * len(probe)))
    for i, fr in enumerate(probe):
        sheet.paste(fr, (0, frames[0].height * i))
    # 240 colours from the frames, 16 reserved for the thin arrows, which the sampling would otherwise miss
    tones = [int(b + (a - b) * t) for t in np.linspace(0, 1, 16) for a, b in zip(ARROW, R.BG)]
    pal = Image.new("P", (1, 1))
    pal.putpalette((sheet.quantize(colors=240, method=Image.Quantize.MEDIANCUT).getpalette() + [0] * 768)[:720] + tones)
    q = [fr.quantize(palette=pal, dither=Image.Dither.NONE) for fr in frames]
    q[0].save(args.out, save_all=True, append_images=q[1:], duration=int(1000 / R.FPS), loop=0, optimize=False)
    print(f"wrote {args.out}: {len(q)} frames, {os.path.getsize(args.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
