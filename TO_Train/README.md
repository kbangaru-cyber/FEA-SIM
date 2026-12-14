# TO_Train: everything needed to train and test the bracket surrogates

Train NVIDIA's GeoTransolver (PhysicsNeMo 2.3.0) on DeepJEB++ and test it, without retraining, on
SimJEB. Two variants, identical except where the geometry enters:

- `geo1`: the whole-part point cloud is read by the first block only.
- `geo8`: read by all 8 blocks, as in arXiv 2612.12282.

The load case reaches every block in both.

## Contents

- `dataset/` (33 GB once built; the repository holds only its README, manifests and scales): 15,360 DeepJEB++ designs for training and 381 SimJEB designs for the benchmark,
  one `.npz` per design. See `dataset/README.md`.
- `model/`: `train.py`, `test.py`, `net.py`, `data.py`, `sdf_cache.py`, `requirements.txt`, and
  `README.md` (details, measurements, every difference from the paper).
- `model/.venv` (not included): create it from `model/README.md` and `model/requirements.txt`.
- `model/cache/sdf/`: precomputed distance stencils (optional, resumable).
- `model/runs/`: created by training, one folder per run.

Copy the whole `TO_Train` folder (without `.venv`) to train elsewhere. Paths are relative to `model/`.

## Commands (from `model/`)

```
.venv\Scripts\python sdf_cache.py                     # optional: about 2.3 h and 62 GB, makes training about 2x faster
.venv\Scripts\python train.py --variant geo1          # geometry in block 1 only
.venv\Scripts\python train.py --variant geo8          # geometry in all 8 blocks, as in the paper
.venv\Scripts\python test.py --run runs\geo1_sdf_q4096_s20261003
.venv\Scripts\python test.py --run runs\geo8_sdf_q4096_s20261003
```

`train_geo1.bat` runs the first two steps in order, with one data loader (`--workers 1`) to keep memory
use low on a 32 GB Windows laptop. Its logs are `runs\sdf_cache.log` and `runs\geo1_train.log`.

Running a training command again resumes from `last.pt`. The test prints the paper's reference numbers
next to ours: SimJEB split 0, trained on DeepJEB: 37.4% displacement, 38.3% stress.

## Decide before a full run

- **Epochs** (`--epochs`, default 100). One DeepJEB++ epoch has 7 times the cases of a DeepJEB epoch, so
  about 15 epochs matches the paper's training compute. 100 epochs is about 100 hours per model on an RTX 5080 Laptop GPU.
- **Nodes per step** (`--query-nodes`, default 4,096). `0` uses every node (closer to the paper, about
  3.5 times slower).
- **Stencil cache**: run `sdf_cache.py` first, or let training compute stencils on the GPU (slower).

Measured here: about 70 to 80 ms per case at 4,096 nodes with the cache, so about 1 hour per epoch.
