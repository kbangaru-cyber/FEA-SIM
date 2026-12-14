"""Train the GeoTransolver bracket surrogate on DeepJEB++ and keep the best checkpoint on validation.

Training cases: split == train and unstable == 0; a case is one design under one load case, and
the gradients of --cases-per-update cases (default 4) make one update.
Validation: split == val and unstable == 0, every node, all four load cases, after every epoch.
Resumes from <run>/last.pt when it exists.

    python train.py --variant geo1          # -> runs/geo1_sdf_q4096_s20261003
    python train.py --variant geo8          # -> runs/geo8_sdf_q4096_s20261003
"""

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from data import CaseSet, DesignSet, EpochSampler, check_ram, read_manifest, sdf_paths, target_scales
from net import build_model, case_errors, node_inputs, predict_design, scaled_loss, to_device

HERE = Path(__file__).resolve().parent


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE.parent / "dataset"), help="dataset folder")
    ap.add_argument("--run", default="", help="run folder (default runs/<variant>_<sdf|nosdf>_q<nodes>_s<seed>)")
    ap.add_argument("--variant", choices=["geo1", "geo8"], default="geo1",
                    help="geometry context cross-attended in the first block only (geo1) or in all blocks (geo8)")
    ap.add_argument("--no-sdf", action="store_true", help="switch the signed-distance stencil off")
    ap.add_argument("--sdf-cache", default=str(HERE / "cache" / "sdf"),
                    help="stencil cache written by sdf_cache.py; designs without a file are computed on the GPU")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--query-nodes", type=int, default=4096, help="query nodes drawn per step (0 = every node)")
    ap.add_argument("--max-designs", type=int, default=0, help="only the first N train and N val designs (smoke tests)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many updates (smoke tests)")
    ap.add_argument("--cases-per-update", type=int, default=4,
                    help="cases accumulated per optimizer update (the paper: 4 GPUs with one case each)")
    ap.add_argument("--workers", type=int, default=4, help="data loader processes")
    ap.add_argument("--width", type=int, default=192)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--slices", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup-epochs", type=float, default=2.0)
    ap.add_argument("--final-lr-frac", type=float, default=0.1, help="cosine decay ends at this fraction of --lr")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=1.0, help="gradient norm clipping")
    ap.add_argument("--adamw-only", action="store_true", help="AdamW for every parameter instead of Muon + AdamW")
    ap.add_argument("--act-ckpt", action="store_true", help="activation checkpointing of the GALE blocks")
    ap.add_argument("--no-bf16", action="store_true", help="float32 instead of bfloat16 autocast")
    ap.add_argument("--seed", type=int, default=20261003)
    ap.add_argument("--val-chunk", type=int, default=0, help="validation: nodes per prediction (0 = all at once)")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--gpu-mem-frac", type=float, default=0.9, help="cap on the share of GPU memory")
    ap.add_argument("--min-free-ram-gb", type=float, default=3.0, help="stop when free system RAM falls below this")
    return ap.parse_args()


def make_optimizer(model, args):
    """Muon for the 2-D weight matrices and AdamW for the rest (PhysicsNeMo's fused Muon,
    a subclass of torch.optim.Muon, combined as in the PhysicsNeMo external-aero recipe)."""
    if args.adamw_only:
        return torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    from physicsnemo.optim import CombinedOptimizer, Muon

    mats = [p for p in model.parameters() if p.ndim == 2]
    rest = [p for p in model.parameters() if p.ndim != 2]
    return CombinedOptimizer([
        Muon(mats, lr=args.lr, weight_decay=args.weight_decay, adjust_lr_fn="match_rms_adamw"),
        torch.optim.AdamW(rest, lr=args.lr, weight_decay=args.weight_decay),
    ])


def lr_at(step, steps_per_epoch, args):
    """Linear warm-up, then cosine decay to final_lr_frac * lr at the end of the last epoch."""
    warm = args.warmup_epochs * steps_per_epoch
    total = args.epochs * steps_per_epoch
    if step < warm:
        return args.lr * (step + 1) / warm
    t = min(1.0, (step - warm) / max(1.0, total - warm))
    return args.lr * (args.final_lr_frac + (1 - args.final_lr_frac) * 0.5 * (1 + math.cos(math.pi * t)))


@torch.no_grad()
def validate(model, loader, scales, args):
    model.eval()
    s = torch.as_tensor(scales, dtype=torch.float32).cuda()
    losses, errs = [], {"u_mag": [], "u_vec": [], "vm": []}
    for d in loader:
        check_ram(args.min_free_ram_gb)
        d = to_device(d, "cuda")
        pred = predict_design(model, d, args.val_chunk, not args.no_sdf, seed=d["index"], bf16=not args.no_bf16)
        target = torch.cat([d["disp"] / s[:, 0, None, None], (d["vm"] / s[:, 1, None])[..., None]], -1)
        losses.append(scaled_loss(pred, target).item())
        for k, v in case_errors(pred, d, scales).items():
            errs[k] += v
    model.train()
    return {"val_loss": np.mean(losses), **{f"val_{k}": np.mean(v) for k, v in errs.items()}}


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(args.gpu_mem_frac)
    sdf_tag = "nosdf" if args.no_sdf else "sdf"
    run = Path(args.run or HERE / "runs" / f"{args.variant}_{sdf_tag}_q{args.query_nodes or 'all'}_s{args.seed}")
    run.mkdir(parents=True, exist_ok=True)

    df = read_manifest(args.data, "deepjebpp")
    df = df[df["unstable"] == 0]
    tr, va = df[df["split"] == "train"], df[df["split"] == "val"]
    if args.max_designs:
        tr, va = tr.iloc[: args.max_designs], va.iloc[: args.max_designs]
    cache = "" if args.no_sdf else args.sdf_cache

    ckpt = torch.load(run / "last.pt", map_location="cpu", weights_only=False) if (run / "last.pt").exists() else None
    scales = np.array(ckpt["scales"]) if ckpt else target_scales(args.data, tr["path"])
    model = build_model(vars(args)).cuda()
    opt = make_optimizer(model, args)
    start_epoch, step, best = 0, 0, math.inf
    if ckpt:
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        start_epoch, step, best = ckpt["epoch"] + 1, ckpt["step"], ckpt["best"]
        print(f"resumed from {run / 'last.pt'} after epoch {ckpt['epoch']} (step {step})")
    if args.max_steps and step >= args.max_steps:  # a rerun of a finished stage must not add an update
        print(f"already at update {step}, nothing to do for --max-steps {args.max_steps}")
        return
    (run / "args.json").write_text(json.dumps(vars(args), indent=1))

    n_params = sum(p.numel() for p in model.parameters())
    print(f"run {run}\nvariant {args.variant}, stencil {'off' if args.no_sdf else 'on'}, {n_params:,} parameters, "
          f"{len(tr)} train / {len(va)} val designs, query nodes {args.query_nodes or 'all'}, "
          f"{args.cases_per_update} cases per update")
    print("scales (disp mm, vm MPa) per load:", np.round(scales, 5).tolist())

    loader_kw = {"batch_size": None, "num_workers": args.workers, "pin_memory": True}
    if args.workers:
        loader_kw.update(persistent_workers=True, prefetch_factor=4)
    sampler = EpochSampler(len(tr), args.seed)
    train_loader = torch.utils.data.DataLoader(
        CaseSet(tr["path"], scales, args.query_nodes, sdf_paths(cache, "deepjebpp", tr["path"])),
        sampler=sampler, **loader_kw)
    val_kw = {**loader_kw, "persistent_workers": False}  # no idle validation workers holding RAM during training
    val_loader = torch.utils.data.DataLoader(DesignSet(va["path"], sdf_paths(cache, "deepjebpp", va["path"])), **val_kw)
    k = args.cases_per_update
    spe = len(sampler)  # cases per epoch
    upe = math.ceil(spe / k)  # updates per epoch
    gen = torch.Generator(device="cuda")
    metrics_path = run / "metrics.csv"

    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        gen.manual_seed(args.seed + epoch)  # random neighbour draws of the radius pooling
        model.train()
        torch.cuda.reset_peak_memory_stats()
        t_epoch = t_mark = t_log = time.time()
        sums = {"wait": 0.0, "feat": 0.0, "step": 0.0}  # since the last log line
        log_loss, epoch_loss = torch.zeros((), device="cuda"), 0.0
        n_log, n_epoch, stop = 0, 0, False
        opt.zero_grad(set_to_none=True)
        for d in train_loader:
            t0 = time.time()
            sums["wait"] += t0 - t_mark
            if n_epoch % k == 0:  # first case of an update
                if step % 50 == 0:
                    check_ram(args.min_free_ram_gb)
                lr = lr_at(step, upe, args)
                for g in opt.param_groups:
                    g["lr"] = lr
            d = to_device(d, "cuda")
            f = node_inputs(d, d["query"], gen, not args.no_sdf)
            torch.cuda.synchronize()
            t1 = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not args.no_bf16):
                pred = model(f, d["points"][d["geo"]], d["load"])
            loss = scaled_loss(pred.float(), d["target"])
            (loss / k).backward()
            log_loss += loss.detach()
            n_log, n_epoch = n_log + 1, n_epoch + 1
            updated = n_epoch % k == 0 or n_epoch == spe
            if updated:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
            torch.cuda.synchronize()
            t_mark = time.time()
            sums["feat"] += t1 - t0
            sums["step"] += t_mark - t1
            if updated and (step % args.log_every == 0 or step == args.max_steps):
                per = (t_mark - t_log) / n_log  # seconds per case
                epoch_loss += log_loss.item()
                print(f"ep {epoch} update {step} (case {n_epoch}/{spe}) loss {log_loss.item() / n_log:.4f} lr {lr:.2e} | "
                      f"{per * 1000:.0f} ms/case: data wait {sums['wait'] / n_log * 1000:.0f}, "
                      f"features {sums['feat'] / n_log * 1000:.0f}, fwd+bwd+opt {sums['step'] / n_log * 1000:.0f} | "
                      f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB alloc, "
                      f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GB reserved | epoch ETA {(spe - n_epoch) * per / 60:.0f} min",
                      flush=True)
                log_loss.zero_()
                sums = dict.fromkeys(sums, 0.0)
                n_log, t_log = 0, t_mark
            if updated and args.max_steps and step >= args.max_steps:
                stop = True
                break
        epoch_loss += log_loss.item()
        train_time = time.time() - t_epoch
        t_val = time.time()
        val = validate(model, val_loader, scales, args)
        score = (val["val_u_mag"] + val["val_vm"]) / 2  # checkpoint criterion: mean of |u| and von Mises errors
        is_best = score < best
        best = min(best, score)
        state = {"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "step": step, "best": best,
                 "args": vars(args), "scales": scales.tolist(), "val": val}
        save(state, run / "last.pt")
        if is_best:
            save(state, run / "best.pt")
        row = {"epoch": epoch, "step": step, "lr": lr, "train_loss": epoch_loss / max(1, n_epoch), **val,
               "train_min": train_time / 60, "val_min": (time.time() - t_val) / 60, "best": int(is_best)}
        new = not metrics_path.exists()
        with open(metrics_path, "a", newline="") as fh:
            w = csv.DictWriter(fh, list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"epoch {epoch} done: train loss {row['train_loss']:.4f}, val loss {val['val_loss']:.4f}, "
              f"val |u| {val['val_u_mag']:.2f}%, u {val['val_u_vec']:.2f}%, vm {val['val_vm']:.2f}% "
              f"({'best' if is_best else 'not best'}), train {train_time / 60:.1f} min, val {row['val_min']:.1f} min",
              flush=True)
        if stop:
            break


if __name__ == "__main__":
    main()
