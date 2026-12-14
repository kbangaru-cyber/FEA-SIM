# GeoTransolver surrogate: train on DeepJEB++, test on SimJEB

Neural surrogate of the linear static bracket analysis, set up after arXiv 2612.12282 ("full mesh +
SDF" GeoTransolver, Sections 3 to 5, Appendix B Table 13), but trained on DeepJEB++ (15,360 designs)
instead of DeepJEB (2,138) and tested on SimJEB without retraining. The question: does more training
data close the zero-shot gap the paper sees on SimJEB test split 0 (37.4 % displacement, 38.3 % stress,
relative L2)? The in-family reference is the paper's DeepJEB test score (3.1 % displacement, 6.6 % stress).

The data are described in `../dataset/README.md`. Nothing here writes to `../dataset` or `../scripts`.

## Files

| file | what it does |
|---|---|
| `data.py` | manifests, target scales (`stats.json`), voxel downsampling, per-design loading, training sampler, RAM guard (CPU only, used by the loader workers) |
| `net.py` | node features on the GPU (signed-distance stencil, radius-pooling neighbour draw), the model (node encoders + PhysicsNeMo GeoTransolver, variants `geo1` and `geo8`), prediction over all nodes, error metrics, loss |
| `sdf_cache.py` | precomputes the signed-distance stencil of every node into `cache/sdf/<family>/<design>.npy` (optional, resumable) |
| `train.py` | training on DeepJEB++ `split == train`, `unstable == 0`; validation on `split == val` after every epoch; `last.pt`, `best.pt`, `metrics.csv` in the run folder; resumes from `last.pt` |
| `test.py` | relative L2 errors on DeepJEB++ test and on SimJEB; writes `results.json` and `per_case.csv` |
| `requirements.txt` | pinned packages |

## Setup

PhysicsNeMo 2.3.0 is the first release that contains the commit the paper cites (49cdd751, 19 Aug 2026;
2.2.x branched off before it). It installs from pip and runs on native Windows, so no WSL is needed.

Windows (what was done on this PC; a new venv inside `model\`, nothing else changed):

```bash
cd model
uv venv --python 3.12 .venv            # or: py -3.12 -m venv .venv
uv pip install --python .venv/Scripts/python.exe torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv/Scripts/python.exe -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
```

With plain pip: `.venv\Scripts\python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130`,
then `.venv\Scripts\python -m pip install -r requirements.txt`.

Linux cluster (for example PSC Bridges-2):

```bash
python3.12 -m venv ~/venvs/fem && source ~/venvs/fem/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130   # pick the CUDA build the node driver supports (cu126, cu128, cu130)
pip install -r requirements.txt
```

Copy `model/` and `dataset/` side by side (or pass `--data`). All paths are relative to the scripts
or given as arguments. bfloat16 autocast needs an Ampere or newer GPU (A100, H100); on a V100 add `--no-bf16`.

## Commands

Run from `model/` with the venv's Python (`.venv/Scripts/python` on Windows).

```bash
# 1. optional, once: stencil cache (about 0.55 s and 3.9 MB per DeepJEB++ design on this PC:
#    2.3 h and about 60 GB for DeepJEB++, a few minutes and about 2.3 GB for SimJEB)
python sdf_cache.py

# 2. train the user's model first, then the paper's
python train.py --variant geo1            # run folder runs/geo1_sdf_q4096_s20261003
python train.py --variant geo8            # run folder runs/geo8_sdf_q4096_s20261003
#    every node as a query node instead of 4,096 sampled ones: --query-nodes 0 (runs/geo1_sdf_qall_...)
#    the same command again resumes from last.pt

# 3. test (best.pt by default)
python test.py --run runs/geo1_sdf_q4096_s20261003
python test.py --run runs/geo8_sdf_q4096_s20261003
```

Smoke tests (a few steps on a few designs), always under a time limit:

```bash
timeout 600 python train.py --variant geo1 --run runs/smoke_geo1 --max-designs 4 --max-steps 20 --log-every 5 --workers 2
timeout 600 python test.py --run runs/smoke_geo1 --max-designs 3
```

Main options of `train.py`: `--variant geo1|geo8`, `--epochs` (100), `--query-nodes` (4096, 0 = all),
`--cases-per-update` (4), `--max-designs`, `--max-steps`, `--workers` (4), `--no-sdf`, `--act-ckpt`,
`--adamw-only`, `--no-bf16`, `--seed` (20261003), `--run`. Both scripts cap GPU memory at 90 %
(`--gpu-mem-frac`) and stop when free system RAM drops below 3 GB (`--min-free-ram-gb`).

## Model

- Backbone: `physicsnemo.models.geotransolver.GeoTransolver` from PhysicsNeMo 2.3.0, 8 blocks, width 192,
  6 heads, 256 slices, GALE attention, no Transformer Engine.
- Node inputs (concatenated, 198 features, projected to width 192 by the library's input MLP):
  position in units of 100 mm (3); region one-hot (3: free surface, bolt hole, clevis bore);
  radius pooling at 5 mm and 20 mm (64 each); signed-distance stencil (64).
- Radius pooling: candidates are the surface nodes voxel-downsampled at 1.5 mm (for 5 mm) and 6 mm (for
  20 mm); up to 64 neighbours drawn at random within the radius; shared MLP (3 -> 64 -> 64, GELU) on the
  offsets divided by the radius, max-pooled.
- Signed-distance stencil (switch: `--no-sdf`): signed distance (negative inside) at a 3x3x3 grid around each
  node with spacings 0.5, 2 and 6 mm, each divided by its spacing and clipped to +-4, 81 values -> MLP
  (81 -> 64, GELU, 64 -> 64) whose output layer starts at zero. Computed with PhysicsNeMo's
  `signed_distance_field` (Warp BVH, winding-number sign) from the closed surface `points`, `faces`.
- Geometry context: all surface nodes voxel-downsampled at 2 mm (about 10k points), positions in 100 mm.
- Global context: load-case one-hot (4).
- Outputs per node: displacement (3) and von Mises (1), divided by the `stats.json` RMS of the load case.
- Loss: mean over nodes of the squared error of the scaled fields, weight 1/3 per displacement component, 1 for von Mises.

### Variants `geo1` and `geo8`

Everything is identical (data, inputs, width, heads, slices, optimizer, schedule, seed) except where the
geometry context enters.

- `geo8` (the paper's model): the library GeoTransolver as released. Every block cross-attends to the context.
- `geo1` (the user's model): only block 1 cross-attends to the geometry context; blocks 2 to 8 cross-attend
  to the load-case context alone.

How: the library builds one context tensor per model by concatenating the geometry slice tokens and the
load-case slice tokens along the feature axis (geometry first), and every block cross-attends to it.
`GeoTransolverGeo1` (in `net.py`) subclasses the library model and rebuilds blocks 2 to 8 as library
`GALEBlock`s whose context width is one head dimension; a thin wrapper hands them only the load-case half
of the context. So in `geo1`, blocks 2 to 8 still have their cross-attention, to the load-case tokens only,
and the geometry tokens never reach them. The load case therefore reaches every block in both variants.
The only parameter difference is the key and value projections of the cross-attention in blocks 2 to 8
(32 instead of 64 input features).

| variant | stencil on | stencil off |
|---|---|---|
| `geo1` | 3,572,168 | 3,538,184 |
| `geo8` | 3,586,504 | 3,552,520 |

A check with forward hooks confirms it: changing the geometry changes the context seen by block 1 only in
`geo1`, and by all 8 blocks in `geo8`.

## Training settings

- One case = one design under one load case. Cases are shuffled every epoch; 4 cases per update by
  gradient accumulation (`--cases-per-update`, the paper's four GPUs with one case each), so one epoch of
  DeepJEB++ is 48,096 cases and 12,024 updates.
- 4,096 query nodes drawn per case (`--query-nodes`, 0 = every node). The node features and the geometry
  context always come from the whole design.
- Muon (PhysicsNeMo's fused `physicsnemo.optim.Muon`, a subclass of `torch.optim.Muon`) for the 2-D weight
  matrices and AdamW for the rest, combined with `physicsnemo.optim.CombinedOptimizer`, both at learning
  rate 2e-3, weight decay 1e-4, Muon learning rate matched to AdamW's RMS (as in the PhysicsNeMo external
  aerodynamics recipe). Two-epoch linear warm-up, cosine decay to 10 % at epoch 100, gradient norm
  clipping at 1, bfloat16 autocast, seed 20261003. `--adamw-only` switches Muon off.
- After every epoch: validation on every node of the 1,317 val designs, all four load cases.
  `best.pt` keeps the lowest mean of the |u| and von Mises errors; `last.pt` is written every epoch.
  `metrics.csv` has one row per epoch.
- Resuming restarts at the next whole epoch. A run stopped by `--max-steps` counts its last epoch as done.

## Testing

`test.py` predicts every node of every design in one pass (`--chunk 0`, the default; `--chunk N` splits the
nodes into random parts of at most N if memory is short) and reports the relative L2 error per case,
||pred - true|| / ||true|| over all nodes, in percent, averaged over the cases, for the displacement
magnitude (the paper's u), the displacement vector and the von Mises stress, overall and per load case, on

- `deepjebpp_test`: DeepJEB++ `split == test`, `unstable == 0` (1,994 designs);
- `simjeb_all`: SimJEB `excluded_in_paper == 0` (377 designs);
- `simjeb_clean`: as above and `deepjebpp_parent == 0` (327 designs);
- `simjeb_split0`: as above and `test_split_0 == 1` (77 designs), the paper's comparison.

Predictions are brought back to mm and MPa with the DeepJEB++ scales, as the paper does in its zero-shot test.

**Surface nodes only.** The paper scores every node of the volume mesh (interior and surface). This dataset
has surface nodes only, so all errors here are over the surface nodes, and they are not directly comparable
with the paper's numbers.

## Measurements on this PC (RTX 5080 Laptop, 16 GB)

Smoke runs of 60 steps on 24 DeepJEB++ designs, bfloat16, no activation checkpointing unless stated, one
case per update. Times are per case (one design, one load case, forward + backward + optimizer), in steady
state. With the default 4 cases per update, later smoke runs at 4,096 query nodes gave 58 to 75 ms per case.

| run | ms per case | of which node features | peak GPU memory (allocated / reserved) |
|---|---|---|---|
| geo1, 4,096 query nodes, stencil from cache | 69 | 7 | 1.2 / 2.3 GB |
| geo8, 4,096 query nodes, stencil from cache | 72 | 7 | 1.2 / 2.3 GB |
| geo1, 16,384 query nodes | 163 | 8 | 4.1 / 6.4 GB |
| geo1, every node (about 25k) | 240 | 10 | 6.1 / 11.0 GB |
| geo8, every node | 242 | 9 | 6.1 / 11.0 GB |
| geo1, every node, `--act-ckpt` | 284 | 10 | 2.5 / 7.3 GB |
| geo1, 4,096 query nodes, stencil computed on the GPU (no cache) | 137 | 72 | 1.2 / 2.3 GB |

Preprocessing per design:
- loading a DeepJEB++ `.npz` and voxel downsampling (2, 1.5, 6 mm), in a loader worker: 19 ms;
- signed-distance stencil of all 25k nodes (2 million winding-number SDF queries, Warp on the GPU): 0.49 s;
  `sdf_cache.py` does 0.55 s per design including loading, 3.9 MB per design on disk; reading a cache file: 1.5 ms;
- stencil of 4,096 query nodes on the fly: about 80 ms, which is why the cache pays off;
- radius-search neighbour draws (5 and 20 mm): 2 to 4 ms each.

Evaluation: the largest SimJEB design (308,930 nodes) predicted in one pass for all four load cases in 11 s
(stencil computed on the fly) at 6.3 GB peak GPU memory; a 42k-node design in 0.8 s.

Estimated time per epoch on this PC (48,096 cases, plus validation on 1,317 designs, roughly 5 min with
the cache and 15 min without):
about 1 h at 4,096 query nodes with the cache (about 100 h for 100 epochs), about 2.2 h at 16,384,
about 3.2 h with every node, about 1.9 h at 4,096 without the cache.

Note: one DeepJEB++ epoch is 7 times the paper's DeepJEB epoch (48,096 against 6,960 cases), so 100 epochs
process 4.8 million cases against the paper's 696,000. About 15 epochs process as many cases as the paper's
100. Which of the two budgets to match is a decision for the user (`--epochs`).

Signs: on four test designs the winding-number sign and the faster normal-based sign of
`signed_distance_field` disagree on fewer than 0.01 % of the stencil probes more than 0.05 mm from the
surface; the normal-based sign is about 20 times faster. The code uses the winding number, as asked.

## Differences from the paper

1. **Training data**: DeepJEB++ (12,024 training designs) instead of DeepJEB (1,740). That is the point of the study.
2. **Surface nodes only**: the dataset has no interior nodes. Consequences: the region one-hot has 3 classes
   (no interior class); the geometry context is the surface, not the solid, voxel-downsampled at 2 mm; the radius
   pooling draws from surface nodes, so it is the paper's "surface" pooling, not its "full mesh" pooling
   (which drew from all mesh nodes); errors are scored over surface nodes. For a surface node the stencil value
   |phi / h| cannot exceed sqrt(3), so the clip at +-4 never acts, and the centre probe is always 0.
3. **Library model instead of the authors' implementation**: the paper's full mesh + SDF model is the authors'
   own GeoTransolver implementation ("the three encodings share one model implementation"); only their stock
   recipe used the library model. Here the backbone is the library model, as asked. Consequences:
   - 3.57 M (geo1) and 3.59 M (geo8) parameters instead of 5.14 M at the same width, depth, heads and slices.
     The paper does not list its layer sizes, so the gap cannot be traced exactly.
   - The library clamps the slice temperature at 0.5 (fixed in the code); the paper's encoding models use a
     lower bound of 0.3. In the paper's SimJEB ablation this changed the validation stress error by about 0.2 points.
   - The library's own local features (`include_local_features`, ball query of the 8 and 32 nearest geometry
     points within the radii, flattened absolute coordinates, extra context tokens, block width grows to 256) are
     not used. The paper's radius pooling and stencil are computed in `net.py` and enter as node input features,
     which is what the paper describes ("each is added to the input features of the node").
4. **Neighbour draw of the radius pooling**: drawn anew on the GPU at every step (the paper's "GPU draw"
   variant) instead of once per design with a fixed seed, because storing fixed draws for 15,360 designs
   would take about 200 GB. Validation and test use a fixed seed per design. The widths of the pooling MLP (64)
   and of the stencil output (64) are not given in the paper.
5. **Query nodes**: 4,096 drawn per case by default, because of the 16 GB GPU; the paper's DeepJEB models use
   every node (here `--query-nodes 0`, which fits in memory, see the measurements). Evaluation uses every node.
6. **Cases per update**: 4 by gradient accumulation on one GPU, matching the paper's 4 GPUs with one case each.
7. **Optimizer details** the paper does not give: weight decay 1e-4, Muon learning rate matched to AdamW's RMS
   and AdamW betas (0.9, 0.999) follow PhysicsNeMo's external aerodynamics recipe; the clipping norm of 1 is a
   common default chosen here.
8. **Checkpoint**: `best.pt` is chosen on the validation designs (mean of the |u| and von Mises errors);
   the paper takes the end of the 100-epoch schedule. `last.pt` is the end of the schedule.
9. **Activation checkpointing** is off by default (the paper used it for volume meshes of up to 381k nodes; the
   surface meshes here fit without it). `--act-ckpt` turns it on.
10. **Output scales**: from DeepJEB++ `stats.json`. DeepJEB++ deflects much more than DeepJEB (vertical RMS
    0.68 mm against 0.092 mm in the paper's Table 14), so the scales differ from the paper's.
