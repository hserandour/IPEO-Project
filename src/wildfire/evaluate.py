"""Full-grid inference and evaluation, shared by the U-Net and the baselines.

Evaluation sample contract (a Dataset with batch_size=1, one full-grid time step each):
    {"x": (C, H, W) float, "y": (H, W) or (1, H, W) in {0, 1},
     "mask": (H, W) bool (optional, land), "t": int (time index, used as bootstrap group)}

Workflow
--------
    regions = {"global": land, "africa": land & africa, "north_america": land & na,
               "canada": land & canada}
    val  = evaluate_model(model, val_loader,  regions, device)      # 2018
    test = evaluate_model(model, test_loader, regions, device)      # 2019
    rows = make_report(test, val_metrics=val)                       # threshold from val only
    save_rows(rows, "results/metrics/no_africa_seed0.csv")

Baselines go through `evaluate_arrays`, so every method is scored by the same code.

Note on normalisation layers: with GroupNorm the statistics depend on the extent of the
input, so the model should see windows of the training crop size at test time too. The
defaults (core tile 16 + 8 pixels of context on each side = 32-pixel windows) match the
default training crop of 32; keep `tile + 2 * overlap == crop` if you change the crop.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from wildfire.metrics import DEFAULT_BINS, RegionalMetrics


# --------------------------------------------------------------------------- inference
@torch.no_grad()
def predict_logits(model, x: torch.Tensor, tile: int = 16, overlap: int = 8) -> torch.Tensor:
    """Logits (H, W) for one input x of shape (1, C, H, W).

    tile = 0 runs the whole grid at once. Otherwise the grid is cut into core blocks of
    `tile` pixels; each block is processed in a window of `tile + 2 * overlap` pixels and
    only its core is kept. At the borders the window is shifted inward rather than cut, so
    every window has the same size, like the training crops (which are clipped inside the
    grid the same way). Choose `tile + 2 * overlap` equal to the training crop: the model
    never saw more context than that during training.
    """
    h, w = x.shape[-2:]
    if tile <= 0 or (h <= tile and w <= tile):
        return model(x)[0, 0]

    win = tile + 2 * overlap
    out = torch.empty((h, w), dtype=torch.float32, device=x.device)
    for y0 in range(0, h, tile):
        y1 = min(y0 + tile, h)
        ya = min(max(y0 - overlap, 0), max(h - win, 0))
        yb = min(ya + win, h)
        for x0 in range(0, w, tile):
            x1 = min(x0 + tile, w)
            xa = min(max(x0 - overlap, 0), max(w - win, 0))
            xb = min(xa + win, w)
            pred = model(x[..., ya:yb, xa:xb])[0, 0].float()
            out[y0:y1, x0:x1] = pred[y0 - ya : y1 - ya, x0 - xa : x1 - xa]
    return out


def _squeeze_hw(a: torch.Tensor) -> torch.Tensor:
    return a.reshape(a.shape[-2], a.shape[-1])


@torch.no_grad()
def evaluate_model(
    model,
    loader,
    regions: dict,
    device=None,
    tile: int = 16,
    overlap: int = 8,
    n_bins: int = DEFAULT_BINS,
    amp: bool = True,
    max_samples: int | None = None,
) -> RegionalMetrics:
    """Run the model on every full-grid sample of `loader` and accumulate region metrics."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    was_training = model.training
    model.eval().to(device)
    acc = RegionalMetrics(regions, n_bins=n_bins, device=device)
    use_amp = amp and device.type == "cuda"

    for i, batch in enumerate(loader):
        if max_samples is not None and i >= max_samples:
            break
        x = batch["x"].to(device, non_blocking=True)
        if x.dim() == 3:
            x = x.unsqueeze(0)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = predict_logits(model, x, tile=tile, overlap=overlap)
        mask = batch.get("mask")
        t = batch.get("t", i)
        group = int(t.reshape(-1)[0]) if torch.is_tensor(t) else int(t)
        acc.update(
            logits.float(),
            _squeeze_hw(batch["y"]),
            None if mask is None else _squeeze_hw(mask),
            group=group,
        )

    model.train(was_training)
    return acc


def evaluate_arrays(
    probs: np.ndarray,
    targets: np.ndarray,
    regions: dict,
    t_idx: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    n_bins: int = DEFAULT_BINS,
    device="cpu",
) -> RegionalMetrics:
    """Score baseline probability maps.

    Args:
        probs: (N, H, W) forecasts, e.g. `Climatology.predict(t_idx)`.
        targets: (N, H, W) truth for the same maps, i.e. `burned[t_idx + 1]`.
        t_idx: input times (bootstrap groups); defaults to 0..N-1.
    """
    groups = np.arange(len(probs)) if t_idx is None else np.asarray(t_idx)
    acc = RegionalMetrics(regions, n_bins=n_bins, device=device, from_probs=True)
    for i in range(len(probs)):
        acc.update(probs[i], targets[i] > 0, mask, group=int(groups[i]))
    return acc


# --------------------------------------------------------------------------- reporting
def make_report(
    test_metrics: RegionalMetrics,
    val_metrics: RegionalMetrics | None = None,
    threshold_region: str = "global",
    threshold_mode: str = "global",
    criterion: str = "f1",
    n_boot: int = 200,
    block_size: int = 4,
    seed: int = 0,
) -> list[dict]:
    """One row per region with AUPRC (+ bootstrap CI), AUROC and F1 / IoU at a threshold.

    The threshold is chosen on `val_metrics` only (never on the test data):
      - threshold_mode="global": one threshold from `threshold_region` for all regions;
      - threshold_mode="per_region": one threshold per region, still tuned on validation.
    Without `val_metrics`, only threshold-free metrics are reported.
    """
    thresholds = None
    if val_metrics is not None:
        if threshold_mode == "global":
            thresholds = val_metrics.threshold(threshold_region, criterion)
        elif threshold_mode == "per_region":
            thresholds = {}
            for name in test_metrics.regions:
                try:
                    thresholds[name] = val_metrics.threshold(name, criterion)
                except ValueError:  # region without validation fires: fall back to global
                    thresholds[name] = val_metrics.threshold(threshold_region, criterion)
        else:
            raise ValueError("threshold_mode must be 'global' or 'per_region'")

    summary = test_metrics.summary(thresholds)
    rows = []
    for name, row in summary.items():
        lo, hi = test_metrics.bootstrap(
            name, "auprc", n_boot=n_boot, block_size=block_size, seed=seed
        )
        rows.append({"region": name, **row, "auprc_ci_low": lo, "auprc_ci_high": hi})
    return rows


def save_rows(rows: list[dict], path: str | Path, extra: dict | None = None) -> None:
    """Write report rows to CSV (or JSON if the suffix is .json). `extra` columns
    (e.g. run name, seed, config) are added to every row."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{**(extra or {}), **r} for r in rows]
    if path.suffix == ".json":
        path.write_text(json.dumps(rows, indent=2))
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def format_rows(rows: list[dict]) -> str:
    """Compact text table for the console."""
    cols = ["region", "n_fire", "base_rate", "auprc", "auprc_ci_low", "auprc_ci_high",
            "auroc", "f1", "iou", "precision", "recall"]
    cols = [c for c in cols if any(c in r for r in rows)]
    lines = ["  ".join(f"{c:>13s}" for c in cols)]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            cells.append(f"{v:>13s}" if isinstance(v, str) else
                         f"{v:>13d}" if isinstance(v, int) else f"{v:>13.4f}")
        lines.append("  ".join(cells))
    return "\n".join(lines)