"""GeoTransolver surrogate for the bracket problem: node features, model variants and evaluation.

The backbone is the GeoTransolver of PhysicsNeMo 2.3.0, used as released ("geo8") or with the
geometry context restricted to the first block ("geo1"). The node encoders of arXiv 2612.12282
(radius pooling and the signed-distance stencil) are computed here and passed to it as node
input features.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from physicsnemo.models.geotransolver import GeoTransolver
from physicsnemo.nn import GALEBlock
from physicsnemo.nn.functional import radius_search, signed_distance_field

POS_UNIT_MM = 100.0
POOL_RADII_MM = (5.0, 20.0)
POOL_MAX_NEIGHBOURS = 64
POOL_WIDTH = 64
SDF_SPACINGS_MM = (0.5, 2.0, 6.0)
SDF_CLIP = 4.0
SDF_WIDTH = 64
N_REGIONS = 3  # free surface, bolt hole, clevis bore
N_LOADS = 4

_GRID = torch.stack(torch.meshgrid(*[torch.tensor([-1.0, 0.0, 1.0])] * 3, indexing="ij"), -1).reshape(27, 3)


# ---------- node features (no gradients, float32, on the GPU) ----------


@torch.no_grad()
def sdf_stencil(points, faces, query_pos):
    """Signed distance (negative inside) on a 3x3x3 grid around each query point at each spacing,
    divided by the spacing and clipped to +-4: (Q, 81). Warp BVH query, winding-number sign."""
    offsets = torch.cat([_GRID * h for h in SDF_SPACINGS_MM]).to(query_pos)
    probes = (query_pos[:, None, :] + offsets).reshape(-1, 3)
    phi = signed_distance_field(points, faces, probes, use_sign_winding_number=True)[0]
    h = torch.tensor(SDF_SPACINGS_MM, device=phi.device).repeat_interleave(27)
    return (phi.view(-1, 81) / h).clamp(-SDF_CLIP, SDF_CLIP)


@torch.no_grad()
def radius_draw(cands, queries, radius, k, gen):
    """Up to k neighbours drawn at random among `cands` within `radius` of each query.
    Returns (query index, candidate index) pairs."""
    qi, ci = radius_search(cands, queries, radius).long()
    perm = torch.randperm(qi.numel(), device=qi.device, generator=gen)
    qi, ci = qi[perm], ci[perm]
    order = torch.argsort(qi, stable=True)
    qi, ci = qi[order], ci[order]
    counts = torch.bincount(qi, minlength=len(queries))
    rank = torch.arange(qi.numel(), device=qi.device) - (torch.cumsum(counts, 0) - counts)[qi]
    keep = rank < k
    return qi[keep], ci[keep]


@torch.no_grad()
def node_inputs(d, q, gen, use_sdf):
    """Inputs of the node encoders for the query nodes q of design d (tensors on the GPU)."""
    pos = d["points"][q]
    f = {"pos": pos, "region": d["region"][q]}
    for i, r in enumerate(POOL_RADII_MM):
        cand = d["points"][d[f"cand{i}"]]
        f[f"cand{i}"] = cand
        f[f"pairs{i}"] = radius_draw(cand, pos, r, POOL_MAX_NEIGHBOURS, gen)
    if use_sdf:
        f["stencil"] = d["stencil"][q].float() if "stencil" in d else sdf_stencil(d["points"], d["faces"], pos)
    return f


# ---------- model ----------


class RadiusPool(nn.Module):
    """Shared MLP on the neighbour offsets divided by the radius, max-pooled over the neighbours."""

    def __init__(self, radius):
        super().__init__()
        self.radius = radius
        self.mlp = nn.Sequential(nn.Linear(3, POOL_WIDTH), nn.GELU(), nn.Linear(POOL_WIDTH, POOL_WIDTH))

    def forward(self, pos, cand, qi, ci):
        h = self.mlp((cand[ci] - pos[qi]) / self.radius)
        out = h.new_zeros(len(pos), h.shape[1])
        return out.scatter_reduce(0, qi[:, None].expand_as(h), h, "amax", include_self=False)


class _LoadCaseContextOnly(nn.Module):
    """Runs a GALE block on the load-case part of the context, dropping the geometry tokens."""

    def __init__(self, block, start):
        super().__init__()
        self.block, self.start = block, start

    def forward(self, x, context):
        return self.block(x, context[..., self.start :])


class GeoTransolverGeo1(GeoTransolver):
    """GeoTransolver whose geometry context enters the first block only.

    The library concatenates the geometry tokens and the load-case tokens along the feature axis
    into one context, geometry first (no ball-query local features here). Blocks 2..n are rebuilt
    with a context width of one head dimension and receive only the load-case part, so they
    cross-attend to the load case alone. Everything else is the library model.
    """

    def __init__(self, **kw):
        super().__init__(**kw)
        if kw.get("geometry_dim") is None or kw.get("global_dim") is None or kw.get("include_local_features"):
            raise ValueError("geo1 needs geometry and global context and no ball-query local features")
        n_hidden, n_head, n_layers = kw["n_hidden"], kw["n_head"], kw["n_layers"]
        dim_head = n_hidden // n_head
        for i in range(1, n_layers):
            block = GALEBlock(
                num_heads=n_head,
                hidden_dim=n_hidden,
                dropout=kw.get("dropout", 0.0),
                act=kw.get("act", "gelu"),
                mlp_ratio=kw.get("mlp_ratio", 4),
                slice_num=kw["slice_num"],
                last_layer=(i == n_layers - 1),
                use_te=kw.get("use_te", False),
                context_dim=dim_head,
            )
            self.blocks[i] = _LoadCaseContextOnly(block, start=dim_head)


class BracketSurrogate(nn.Module):
    """Node encoders + GeoTransolver. Outputs per node: displacement (3) and von Mises (1), scaled."""

    def __init__(self, variant="geo1", use_sdf=True, width=192, layers=8, heads=6, slices=256, act_ckpt=False):
        super().__init__()
        self.pools = nn.ModuleList([RadiusPool(r) for r in POOL_RADII_MM])
        self.sdf = None
        if use_sdf:
            self.sdf = nn.Sequential(nn.Linear(81, SDF_WIDTH), nn.GELU(), nn.Linear(SDF_WIDTH, SDF_WIDTH))
            nn.init.zeros_(self.sdf[-1].weight)  # training starts from the model without the stencil
            nn.init.zeros_(self.sdf[-1].bias)
        fdim = 3 + N_REGIONS + POOL_WIDTH * len(POOL_RADII_MM) + (SDF_WIDTH if use_sdf else 0)
        cls = {"geo1": GeoTransolverGeo1, "geo8": GeoTransolver}[variant]
        self.backbone = cls(
            functional_dim=fdim,
            out_dim=4,
            geometry_dim=3,
            global_dim=N_LOADS,
            n_layers=layers,
            n_hidden=width,
            n_head=heads,
            slice_num=slices,
            use_te=False,
            activation_checkpointing=act_ckpt,
        )

    def encode(self, f):
        """Per-node input features (Q, F); pointwise, so any split of the nodes gives the same values."""
        x = [f["pos"] / POS_UNIT_MM, F.one_hot(f["region"], N_REGIONS).float()]
        x += [pool(f["pos"], f[f"cand{i}"], *f[f"pairs{i}"]) for i, pool in enumerate(self.pools)]
        if self.sdf is not None:
            x.append(self.sdf(f["stencil"]))
        return torch.cat(x, -1)

    def decode(self, x, geometry, load):
        """GeoTransolver over the nodes x (Q, F), with the geometry context (G, 3) in mm and a load index."""
        glob = F.one_hot(torch.tensor([[load]], device=x.device), N_LOADS).float()
        return self.backbone(x[None], global_embedding=glob, geometry=geometry[None] / POS_UNIT_MM)[0]

    def forward(self, f, geometry, load):
        return self.decode(self.encode(f), geometry, load)


def build_model(cfg):
    """Model from a config dict (the training arguments saved in every checkpoint)."""
    return BracketSurrogate(
        variant=cfg["variant"],
        use_sdf=not cfg["no_sdf"],
        width=cfg["width"],
        layers=cfg["layers"],
        heads=cfg["heads"],
        slices=cfg["slices"],
        act_ckpt=cfg.get("act_ckpt", False),
    )


# ---------- evaluation ----------


def to_device(d, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in d.items()}


@torch.no_grad()
def predict_design(model, d, chunk, use_sdf, seed, bf16=True, feat_chunk=50000):
    """Scaled predictions (4 loads, N, 4) at every node of design d (already on the GPU).

    The node features are pointwise and computed in pieces of feat_chunk nodes. The GeoTransolver
    attention pools over the nodes it is given: chunk=0 gives it every node at once; chunk>0 splits
    the nodes into random parts of at most `chunk` nodes, each predicted on its own.
    """
    n, dev = len(d["points"]), d["points"].device
    gen = torch.Generator(device=dev).manual_seed(seed)
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).to(dev)
    parts = torch.tensor_split(order, math.ceil(n / chunk)) if 0 < chunk < n else [order]
    geometry = d["points"][d["geo"]]
    out = torch.empty(N_LOADS, n, 4, device=dev)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        for part in parts:
            x = torch.cat([model.encode(node_inputs(d, q, gen, use_sdf)) for q in part.split(feat_chunk)])
            for load in range(N_LOADS):
                out[load, part] = model.decode(x, geometry, load).float()
    return out


def case_errors(pred, d, scales):
    """Relative L2 errors (%) per load case of one design: displacement magnitude, vector, von Mises.
    pred is the scaled prediction (4, N, 4); scales (4, 2) bring it back to mm and MPa."""
    s = torch.as_tensor(scales, dtype=torch.float32, device=pred.device)
    u_pred = pred[..., :3] * s[:, 0, None, None]
    vm_pred = pred[..., 3] * s[:, 1, None]
    u, vm = d["disp"].float(), d["vm"].float()

    def rel(a, b):  # per load case, over all nodes
        return (100 * (a - b).flatten(1).norm(dim=1) / b.flatten(1).norm(dim=1)).tolist()

    return {"u_mag": rel(u_pred.norm(dim=-1), u.norm(dim=-1)), "u_vec": rel(u_pred, u), "vm": rel(vm_pred, vm)}


def scaled_loss(pred, target):
    """MSE of the scaled fields, weight 1/3 per displacement component and 1 for von Mises."""
    w = torch.tensor([1 / 3, 1 / 3, 1 / 3, 1.0], device=pred.device)
    return (((pred - target) ** 2) * w).sum(-1).mean()
