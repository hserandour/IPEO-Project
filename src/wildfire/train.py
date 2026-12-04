"""Fixed-iteration training loop.

Every comparison in the study uses the same model, optimiser and number of iterations, so
training is defined by an iteration budget, not by epochs: training sets of different
sizes (all data, without Africa, a few years, ...) are simply sampled for the same number
of steps.

Training sample contract (a map-style Dataset returning one random crop per index):
    {"x": (C, h, w) float, "y": (h, w) or (1, h, w) in {0, 1},
     "mask": (h, w) bool (optional, land), "weight": (h, w) float (optional)}
Validation uses full-grid samples as described in `wildfire.evaluate`.

Typical use
-----------
    loader = make_train_loader(train_ds, batch_size=16, seed=cfg.seed,
                               sample_weights=region_weights)   # None = uniform
    result = train(model, loader, build_loss(loss_cfg), TrainConfig(**train_cfg),
                   val_loader=val_loader, regions=regions)

`last.pt` (state after the full budget) is what budget-matched comparisons should use;
`best.pt` (best validation AUPRC) is kept as a diagnostic.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, WeightedRandomSampler

from wildfire.evaluate import evaluate_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    iterations: int = 20_000
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_iters: int = 500
    min_lr_ratio: float = 0.01  # cosine decay down to lr * min_lr_ratio
    grad_clip: float = 1.0
    amp: bool = True  # mixed precision, only used on CUDA
    seed: int = 0
    eval_every: int = 2_000
    eval_tile: int = 16      # tile + 2 * overlap = 32 = training crop (see wildfire.evaluate)
    eval_overlap: int = 8
    selection_region: str = "global"  # region whose validation AUPRC picks best.pt
    log_every: int = 100
    out_dir: str = "checkpoints/run"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    wandb_project: str | None = None  # set to log to Weights & Biases
    run_name: str | None = None

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"Unknown train config keys: {sorted(unknown)}")
        return cls(**d)


def make_train_loader(
    dataset,
    batch_size: int = 16,
    num_workers: int = 4,
    seed: int = 0,
    sample_weights=None,
    num_samples: int | None = None,
) -> DataLoader:
    """Loader that draws random samples with replacement.

    Args:
        sample_weights: optional per-sample sampling weights (len == len(dataset)), e.g. to
            make each region contribute an equal quota (region-balanced sampling).
        num_samples: samples per pass of the loader (default: len(dataset)). `train` cycles
            over the loader until the iteration budget is reached, so this only sets how
            often the sampler is re-created.
    """
    gen = torch.Generator().manual_seed(seed)
    n = num_samples or len(dataset)
    if sample_weights is None:
        sampler = RandomSampler(dataset, replacement=True, num_samples=n, generator=gen)
    else:
        w = torch.as_tensor(sample_weights, dtype=torch.double)
        sampler = WeightedRandomSampler(w, num_samples=n, replacement=True, generator=gen)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        persistent_workers=num_workers > 0,
    )


def _infinite(loader):
    while True:
        yield from loader


def _lr_factor(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_iters:
        return (step + 1) / cfg.warmup_iters
    progress = (step - cfg.warmup_iters) / max(1, cfg.iterations - cfg.warmup_iters)
    cosine = 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * cosine


def _unpack(batch: dict, device: torch.device):
    x = batch["x"].to(device, non_blocking=True)
    y = batch["y"].to(device, non_blocking=True).float().reshape(x.shape[0], 1, *x.shape[-2:])
    mask = batch.get("mask")
    mask = None if mask is None else mask.to(device).reshape(y.shape).bool()
    weight = batch.get("weight")
    weight = None if weight is None else weight.to(device).reshape(y.shape).float()
    return x, y, mask, weight


def _save(path: Path, model, step: int, cfg: TrainConfig, extra: dict | None = None) -> None:
    torch.save({"model": model.state_dict(), "step": step, "config": asdict(cfg), **(extra or {})}, path)


def train(
    model: torch.nn.Module,
    train_loader,
    loss_fn,
    cfg: TrainConfig,
    val_loader=None,
    regions: dict | None = None,
) -> dict:
    """Train for exactly `cfg.iterations` steps and return a summary dict.

    If `val_loader` and `regions` are given, the model is evaluated on the validation year
    every `cfg.eval_every` steps and at the end (AUPRC per region is logged).
    """
    seed_everything(cfg.seed)
    device = torch.device(cfg.device)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: _lr_factor(s, cfg))
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    wandb = None
    if cfg.wandb_project:
        import wandb as _wandb

        _wandb.init(project=cfg.wandb_project, name=cfg.run_name, config=asdict(cfg))
        wandb = _wandb

    def validate(step: int) -> dict:
        acc = evaluate_model(model, val_loader, regions, device, cfg.eval_tile, cfg.eval_overlap,
                             amp=cfg.amp)
        return {name: row["auprc"] for name, row in acc.summary().items()}

    history, best = [], {"auprc": -1.0, "step": 0}
    batches = _infinite(train_loader)
    running, n_run, t0 = 0.0, 0, time.time()

    for step in range(1, cfg.iterations + 1):
        x, y, mask, weight = _unpack(next(batches), device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        loss = loss_fn(logits.float(), y, mask, weight)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}: {loss.item()}")

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if cfg.grad_clip:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(opt)
        scaler.update()
        sched.step()

        running += loss.item()
        n_run += 1
        if step % cfg.log_every == 0:
            rec = {"step": step, "loss": running / n_run, "lr": sched.get_last_lr()[0],
                   "sec": time.time() - t0}
            history.append(rec)
            print(f"[{step:>7d}/{cfg.iterations}] loss {rec['loss']:.4f}  lr {rec['lr']:.2e}")
            if wandb:
                wandb.log({"train/loss": rec["loss"], "train/lr": rec["lr"]}, step=step)
            running, n_run = 0.0, 0

        if val_loader is not None and regions and (
            step % cfg.eval_every == 0 or step == cfg.iterations
        ):
            val = validate(step)
            history.append({"step": step, **{f"val_auprc_{k}": v for k, v in val.items()}})
            print(f"    val AUPRC: " + "  ".join(f"{k} {v:.4f}" for k, v in val.items()))
            if wandb:
                wandb.log({f"val/auprc_{k}": v for k, v in val.items()}, step=step)
            score = val.get(cfg.selection_region, float("nan"))
            if score == score and score > best["auprc"]:  # NaN-safe
                best = {"auprc": score, "step": step}
                _save(out_dir / "best.pt", model, step, cfg, {"val_auprc": score})

    _save(out_dir / "last.pt", model, cfg.iterations, cfg)
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    if wandb:
        wandb.finish()
    return {
        "history": history,
        "best_step": best["step"],
        "best_val_auprc": best["auprc"],
        "last_path": str(out_dir / "last.pt"),
        "best_path": str(out_dir / "best.pt") if best["step"] else None,
    }


def load_checkpoint(path: str | Path, model: torch.nn.Module, device="cpu") -> dict:
    """Load weights into `model` and return the checkpoint metadata."""
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    return {k: v for k, v in ckpt.items() if k != "model"}