"""Shared helpers for the notebooks (analysis only; the logic lives in src/ and scripts/).

    from common import ROOT, run_in_kernel, summarise_group, ...   # run notebooks from this folder

Importing this module puts src/ and scripts/ on sys.path.
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results" / "metrics"
EXTENT = (-180, 180, -90, 90)  # lon / lat bounds of the 1 deg grid (row 0 = north)
AFRICA = (-20, 55, -37, 38)    # zoom (lon0, lon1, lat0, lat1)
REGIONS = ("global", "africa", "north_america", "canada")
NAMES = {"global": "Global", "africa": "Africa", "north_america": "N. America", "canada": "Canada"}


# --------------------------------------------------------------------------- display
def md_table(header, rows) -> None:
    """Display a markdown table (header: column names, rows: lists of cells)."""
    lines = ["| " + " | ".join(map(str, header)) + " |", "|---" * len(header) + "|"]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    display(Markdown("\n".join(lines)))


def show_map(ax, arr, title="", land=None, zoom=None, **kw):
    """imshow of an (H, W) grid map; pixels outside `land` left blank; zoom = AFRICA etc."""
    if land is not None:
        arr = np.where(land, arr, np.nan)
    im = ax.imshow(arr, extent=EXTENT, interpolation="nearest", **kw)
    if zoom:
        ax.set_xlim(zoom[:2])
        ax.set_ylim(zoom[2:])
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def outline(ax, mask, **kw):
    """Contour of a boolean (H, W) mask on a map drawn by `show_map`."""
    kw = {"colors": "k", "linewidths": 0.6, **kw}
    ax.contour(np.asarray(mask, float), levels=[0.5], extent=EXTENT, origin="upper", **kw)


# --------------------------------------------------------------------------- running
def run_script(script: str, *args, quiet: bool = False) -> None:
    """Run scripts/<script> with this kernel's Python, streaming its output; raise on failure."""
    proc = subprocess.Popen([sys.executable, str(ROOT / "scripts" / script), *map(str, args)], cwd=ROOT,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in proc.stdout:
        lines.append(line)
        if not quiet:
            print(line, end="")
    if proc.wait():
        raise RuntimeError(f"{script} failed:\n" + "".join(lines[-15:]))


def run_in_kernel(config: str, seed: int = 0, *overrides: str, eval_only: bool = False) -> dict:
    """scripts/run_experiment.py inside the kernel (no data-loader workers).

    Returns {"rows", "val", "test", ...}: val / test are the RegionalMetrics accumulators,
    for curves (wildfire.metrics.pr_curve). The CSV / JSON go to a temporary folder, so the
    committed results/metrics (with their train-split rows) are never overwritten.
    Baselines are always refitted; for the U-Net use eval_only=True to reuse the checkpoint.
    Uses the Apple GPU (MPS) when there is one, else the script's default (CUDA or CPU).
    """
    import tempfile

    import run_experiment as rx
    import torch

    device = "mps" if torch.backends.mps.is_available() else None
    args = SimpleNamespace(set=["loader.num_workers=0", *overrides], device=device, eval_only=eval_only,
                           eval_train=False, dry_run=False, results=Path(tempfile.mkdtemp(prefix="run_in_kernel_")),
                           checkpoints=rx.DEFAULT_CHECKPOINTS)
    return rx.run_one(ROOT / config, seed, args)


# --------------------------------------------------------------------------- results
def summarise_group(group: str, reference: str | None = None, metrics=("auprc", "f1"), show=True) -> list[dict]:
    """scripts/aggregate_results.py for one group (tables in results/summary/<group>/).

    Displays the test tables (mean ± std over seeds, and the difference to `reference`)
    and returns the rows of summary.csv (run, split, region, metric, mean, std, ...).
    """
    out = ROOT / "results" / "summary" / group
    for old in out.glob("*.md"):
        old.unlink()
    run_script("aggregate_results.py", "--group", group, "--out", out, "--metrics", *metrics,
               *(["--reference", reference] if reference else []), quiet=True)
    if show:
        for m in metrics:
            for kind in ("table", "delta"):
                f = out / f"{kind}_{m}.md"
                if f.exists():
                    display(Markdown(f.read_text().replace("# ", "#### ", 1)))
    with (out / "summary.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def cell(summary, run: str, region: str, metric: str = "auprc", split: str = "test") -> dict | None:
    """The summary row of a run ("spatial/all" or "spatial/all/unet"), or None."""
    return next((s for s in summary if (s["run"] == run or s["run"].startswith(run + "/"))
                 and s["region"] == region and s["metric"] == metric and s["split"] == split), None)


def grouped_bars(summary, runs, metric="auprc", split="test", regions=REGIONS, ax=None,
                 labels=None, colors=None):
    """Bars = runs (mean over seeds, error bar = std), grouped by region."""
    ax = ax or plt.subplots(figsize=(9, 3.5))[1]
    w = 0.8 / len(runs)
    for i, run in enumerate(runs):
        rows = [cell(summary, run, r, metric, split) for r in regions]
        mean = [float(r["mean"]) if r else np.nan for r in rows]
        std = [float(r["std"]) if r else 0.0 for r in rows]
        ax.bar(np.arange(len(regions)) + (i - (len(runs) - 1) / 2) * w, mean, w, yerr=std, capsize=2,
               label=(labels or runs)[i], color=None if colors is None else colors[i], edgecolor="k", lw=0.5)
    ax.set_xticks(range(len(regions)), [NAMES.get(r, r) for r in regions])
    ax.set_ylabel(f"{metric} ({split})")
    ax.legend(fontsize=8, frameon=False)
    return ax
