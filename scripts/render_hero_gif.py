"""Hero GIF for the project page: one real SimJEB bracket, large, with the network's von Mises stress. No text.

Same animation as render_stress_gif.py (gray bracket, the load arrows ramp up on the clevis, the stress spreads
from the clevis towards the bolts, holds, one full turn, fades), one bracket filling a square frame.
The colour scale tops out at Code_Aster's 98th percentile, as in render_stress_gif.py.

Usage (TripoSG conda env):  python -I render_hero_gif.py <test_dir> [--design 9] [--load ver] [--still] [--out x.gif]
  <test_dir>: a run's test folder with predict_simjeb.py output for the design (for example
  runs/geo1_sdf_q4096_s20261003/test_epoch20); collect_aster.py output for the colour scale
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # -I leaves the script folder off the path
import render_stress_gif as S  # noqa: E402  (bracket buffers, load arrows, colour map)

R = S.R
SIZE = 1080  # square frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test_dir")
    ap.add_argument("--design", default="9")
    ap.add_argument("--load", default="ver", choices=S.LOADS)
    ap.add_argument("--still", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "viz", "hero_simjeb.gif"))
    args = ap.parse_args()
    li, _, amount, unit, direction = S.LOADS[args.load]
    key = args.design
    vm = np.load(os.path.join(args.test_dir, "simjeb_predictions.npz"))[key + "_vm"][li].astype(np.float64)
    solver = np.load(os.path.join(S.CHECK, f"compare_{args.load}.npz"))[key + "_vm"].astype(np.float64)
    z = np.load(os.path.join(S.DATASET, "simjeb", key + ".npz"))
    P = z["points"].astype(np.float64)
    at, dirs = S.load_arrows(P[z["region"] == 2], direction)
    it = {"P": P, "at": at, "dir": dirs, "tri": z["faces"].astype(np.int64), "vn": z["normals"].astype(np.float64),
          "networks": [vm], "solver": solver, "top": float(f"{np.percentile(solver, 98):.2g}"),
          "c": (P.min(0) + P.max(0)) / 2, "dist": np.linalg.norm(P - P[z["region"] == 2].mean(0), axis=1)}
    S.CELL_W = S.CELL_H = SIZE  # the grid script's panel size, here one panel filling the frame
    hr = hu = 0.0
    for az in range(0, 360, 15):  # one scale for every angle, so the bracket is never cut off while turning
        _, r, u = R.camera(S.AZ0 + az)
        hr, hu = max(hr, np.abs((P - it["c"]) @ r).max()), max(hu, np.abs((P - it["c"]) @ u).max())
    scale = R.SS * 0.9 * SIZE / (2 * max(hr, hu))
    steps = [int(round(t * R.FPS)) for t in (S.RAMP_S, R.SWEEP_S, R.HOLD_S, R.FADE_S)]
    end, painted, n_turn = sum(steps[:3]), steps[0] + steps[1] + 1, int(S.TURN_S * R.FPS)

    def show(buf, k, az=0.0):
        frac = min(1.0, (k + 1) / steps[0]) if k < end else 1 - (k - end + 1) / steps[3]
        panel = S.draw_load(R.frame_panel(buf, *R.sweep(k, it["dist"].min(), it["dist"].max(), *steps)),
                            it, az, scale, frac, amount, unit, label=False)
        return Image.fromarray(panel)

    buf = S.buffers(it, 0, scale)[0]
    if args.still:
        png = args.out.replace(".gif", "_still.png")
        show(buf, painted).save(png)
        print("wrote", png)
        return
    frames = [show(buf, k) for k in range(end)]
    for j in range(1, n_turn + 1):
        az = 360.0 * j / n_turn
        frames.append(show(S.buffers(it, az, scale)[0], painted, az))
    frames += [show(buf, k) for k in range(end, sum(steps))]
    # palette as in render_stress_gif.py: 240 colours from a few frames, 16 for the thin arrows
    probe = [frames[i] for i in (0, steps[0] + steps[1] // 2, painted, end + n_turn // 2)]
    sheet = Image.new("RGB", (SIZE, SIZE * len(probe)))
    for i, fr in enumerate(probe):
        sheet.paste(fr, (0, SIZE * i))
    tones = [int(b + (a - b) * t) for t in np.linspace(0, 1, 16) for a, b in zip(S.ARROW, R.BG)]
    pal = Image.new("P", (1, 1))
    pal.putpalette((sheet.quantize(colors=240, method=Image.Quantize.MEDIANCUT).getpalette() + [0] * 768)[:720] + tones)
    q = [fr.quantize(palette=pal, dither=Image.Dither.NONE) for fr in frames]
    q[0].save(args.out, save_all=True, append_images=q[1:], duration=int(1000 / R.FPS), loop=0, optimize=False)
    print(f"wrote {args.out}: {len(q)} frames, {os.path.getsize(args.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
