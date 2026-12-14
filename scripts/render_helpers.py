"""Shared pieces of the GIF renderer: isometric camera, z-buffer rasterizer (torch, CUDA), sweep timing and
panel shading. Taken unchanged from the author's DrivAerNet++ pressure renderer, so render_stress_gif.py
runs on its own. Fonts are the Windows Segoe UI files.
"""
import numpy as np
import torch

PANEL_W, PANEL_H, SS = 860, 470, 2          # panel size in output pixels, supersampling factor
FPS, SWEEP_S, HOLD_S, FADE_S, START_S = 20, 4.0, 1.5, 0.5, 0.4
BG, INK, INK2 = (25, 25, 25), (239, 239, 239), (156, 156, 156)
BASE = np.array([0.36, 0.37, 0.39])         # unpainted color
FONT = "C:/Windows/Fonts/segoeui.ttf"
FONT_B = "C:/Windows/Fonts/segoeuib.ttf"


def camera(az=0.0):
    """Isometric view from front-left-above, turned by az degrees about the vertical axis: forward, right, up."""
    a = np.radians(45.0 + az)
    f = np.array([np.sqrt(2 / 3) * np.cos(a), np.sqrt(2 / 3) * np.sin(a), -1 / np.sqrt(3)])
    r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r)
    return f, r, np.cross(r, f)


@torch.no_grad()
def rasterize(uv, depth, tri, W, H, chunk=8_000_000):
    """Nearest triangle per pixel (pixel centers). Returns triangle id (-1 = background) and barycentrics."""
    dev = "cuda"
    uv, depth, tri = (torch.as_tensor(a, device=dev) for a in (uv, depth, tri))
    a, b, c = uv[tri[:, 0]], uv[tri[:, 1]], uv[tri[:, 2]]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    lo = torch.floor(torch.minimum(torch.minimum(a, b), c) - 0.5).clamp(min=0).long()
    hi = torch.ceil(torch.maximum(torch.maximum(a, b), c) - 0.5).long()
    hi[:, 0].clamp_(max=W - 1); hi[:, 1].clamp_(max=H - 1)
    nx, ny = (hi[:, 0] - lo[:, 0] + 1).clamp(min=0), (hi[:, 1] - lo[:, 1] + 1).clamp(min=0)
    keep = torch.nonzero((area.abs() > 1e-12) & (nx > 0) & (ny > 0))[:, 0]
    zmin, zmax = depth.min(), depth.max()
    zq = ((depth - zmin) / (zmax - zmin) * (2 ** 30)).long()
    best = torch.full((W * H,), torch.iinfo(torch.int64).max, dtype=torch.int64, device=dev)
    cnt = (nx * ny)[keep]
    cum = torch.cumsum(cnt, 0)
    start = 0
    while start < len(keep):
        end = int(torch.searchsorted(cum, cum[start] - cnt[start] + chunk, right=True).clamp(min=start + 1))
        ids = keep[start:end]
        n = (nx * ny)[ids]
        t = torch.repeat_interleave(ids, n)
        k = torch.arange(len(t), device=dev) - torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
        px = lo[t, 0] + k % nx[t]
        py = lo[t, 1] + k // nx[t]
        p = torch.stack([px + 0.5, py + 0.5], 1).double()
        w = bary(p, a[t], b[t], c[t], area[t])
        inside = (w >= -1e-9).all(1)
        t, px, py, w = t[inside], px[inside], py[inside], w[inside]
        z = (w * zq[tri[t]].double()).sum(1).long()
        best.scatter_reduce_(0, py * W + px, (z << 32) | t, reduce="amin")
        start = end
    hit = best != torch.iinfo(torch.int64).max
    tid = torch.where(hit, best & 0xFFFFFFFF, torch.full_like(best, -1))
    pix = torch.nonzero(hit)[:, 0]
    t = tid[pix]
    p = torch.stack([pix % W + 0.5, pix // W + 0.5], 1).double()
    w = torch.zeros(W * H, 3, dtype=torch.float64, device=dev)
    w[pix] = bary(p, a[t], b[t], c[t], area[t]).clamp(min=0)
    w /= w.sum(1, keepdim=True).clamp(min=1e-12)
    return tid.view(H, W), w.view(H, W, 3)


def bary(p, a, b, c, area):
    w0 = (b[:, 0] - p[:, 0]) * (c[:, 1] - p[:, 1]) - (b[:, 1] - p[:, 1]) * (c[:, 0] - p[:, 0])
    w1 = (c[:, 0] - p[:, 0]) * (a[:, 1] - p[:, 1]) - (c[:, 1] - p[:, 1]) * (a[:, 0] - p[:, 0])
    w2 = (a[:, 0] - p[:, 0]) * (b[:, 1] - p[:, 1]) - (a[:, 1] - p[:, 1]) * (b[:, 0] - p[:, 0])
    return torch.stack([w0, w1, w2], 1) / area[:, None]


def frame_panel(buf, front, paint, band):
    """front: sweep position in x (m); paint: overall paint amount 0..1 (for the fade back)."""
    a = np.clip((front - buf["x"]) / band, 0, 1)
    a = a * a * (3 - 2 * a) * paint                       # smooth edge behind the front
    col = BASE * (1 - a[..., None]) + buf["color"] * a[..., None]
    glow = np.exp(-((buf["x"] - front) / (0.35 * band)) ** 2) * 0.35 * (paint > 0.999)
    rgb = col * buf["diffuse"][..., None] + (buf["spec"] + glow)[..., None]
    rgb = np.clip(rgb, 0, 1) * buf["hit"][..., None] + np.array(BG) / 255.0 * (1 - buf["hit"][..., None])
    H, W = rgb.shape[:2]
    rgb = rgb.reshape(H // SS, SS, W // SS, SS, 3).mean((1, 3))
    return (rgb * 255 + 0.5).astype(np.uint8)



def sweep(k, x0, x1, n_start, n_sweep, n_hold, n_fade):
    """Sweep front (m), paint amount and blend band for frame k of one shape's cycle."""
    band = 0.08 * (x1 - x0)
    if k < n_start:
        return x0 - band, 1.0, band
    if k < n_start + n_sweep:
        return x0 - band + (x1 - x0 + 2 * band) * (k - n_start + 1) / n_sweep, 1.0, band
    if k < n_start + n_sweep + n_hold:
        return x1 + 2 * band, 1.0, band
    return x1 + 2 * band, 1.0 - (k - n_start - n_sweep - n_hold + 1) / n_fade, band


