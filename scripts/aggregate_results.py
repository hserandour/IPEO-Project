"""Collect every run's metrics into one CSV and summarise them over seeds.

Usage:
    python scripts/aggregate_results.py
    python scripts/aggregate_results.py --split test --metrics auprc f1 --reference spatial/all
    python scripts/aggregate_results.py --group spatial

Reads results/metrics/<group>/<experiment>/seed<k>.csv (written by run_experiment.py)
and writes to results/summary/:
    all_runs.csv            every row of every run (both splits), one file
    summary.csv             mean, std, min, max over seeds per (run, split, region, metric)
    table_<metric>.md       experiments x regions, "mean ± std" over seeds (one split)
    delta_<metric>.md       same, minus the --reference experiment (e.g. E1 - E0)

A run is identified as group/experiment/model (e.g. spatial/no_africa/unet). Only
numpy and the standard library are used.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IN = ROOT / "results" / "metrics"
DEFAULT_OUT = ROOT / "results" / "summary"
REGION_ORDER = ["global", "africa", "north_america", "canada"]
METRICS = ["auprc", "auprc_lift", "auroc", "f1", "iou", "precision", "recall",
           "auprc_ci_low", "auprc_ci_high", "threshold", "base_rate", "n_fire"]
ID_COLS = ["group", "experiment", "model", "seed", "split", "region"]


def read_runs(root: Path, group: str | None) -> list[dict]:
    rows = []
    for path in sorted(root.rglob("seed*.csv")):
        with path.open(newline="") as f:
            for r in csv.DictReader(f):
                if group and r.get("group") != group:
                    continue
                r["source"] = str(path.relative_to(root))
                rows.append(r)
    return rows


def as_float(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def run_key(r: dict) -> str:
    return f"{r['group']}/{r['experiment']}/{r['model']}"


def summarise(rows: list[dict], metrics: list[str]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[(run_key(r), r["split"], r["region"])].append(r)
    out = []
    for (key, split, region), rs in groups.items():
        seeds = sorted({int(r["seed"]) for r in rs})
        for m in metrics:
            vals = np.array([as_float(r.get(m)) for r in rs])
            vals = vals[np.isfinite(vals)]
            if not len(vals):
                continue
            out.append({"run": key, "split": split, "region": region, "metric": m,
                        "n_seeds": len(seeds), "seeds": " ".join(map(str, seeds)),
                        "mean": vals.mean(), "std": vals.std(ddof=1) if len(vals) > 1 else 0.0,
                        "min": vals.min(), "max": vals.max()})
    return out


def region_order(regions) -> list[str]:
    return [r for r in REGION_ORDER if r in regions] + sorted(set(regions) - set(REGION_ORDER))


def pivot(summary: list[dict], split: str, metric: str) -> tuple[list[str], list[str], dict]:
    cells = {(s["run"], s["region"]): s for s in summary if s["split"] == split and s["metric"] == metric}
    runs = sorted({k[0] for k in cells})
    regions = region_order({k[1] for k in cells})
    return runs, regions, cells


def markdown_table(runs, regions, fmt) -> str:
    lines = ["| run | " + " | ".join(regions) + " |", "|---" * (len(regions) + 1) + "|"]
    for run in runs:
        lines.append(f"| {run} | " + " | ".join(fmt(run, reg) for reg in regions) + " |")
    return "\n".join(lines)


def write_csv(rows: list[dict], path: Path) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, default=DEFAULT_IN, help=f"metrics folder (default: {DEFAULT_IN})")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"output folder (default: {DEFAULT_OUT})")
    p.add_argument("--split", default="test", choices=["test", "val"], help="split of the tables")
    p.add_argument("--metrics", nargs="+", default=["auprc", "f1", "iou"], help="metrics to tabulate")
    p.add_argument("--group", help="only this group (spatial, temporal, ...)")
    p.add_argument("--reference", help="run to subtract in delta tables, e.g. spatial/all "
                                        "(group/experiment, or group/experiment/model)")
    args = p.parse_args()

    rows = read_runs(args.input, args.group)
    if not rows:
        if args.group:
            groups = sorted({p.relative_to(args.input).parts[0] for p in args.input.rglob("seed*.csv")})
            sys.exit(f"No run of group {args.group!r} under {args.input} (groups with runs: "
                     f"{', '.join(groups) or 'none'}). Run scripts/run_experiment.py --config "
                     f"configs/{args.group}/<experiment>.yaml first (see README, Running experiments).")
        sys.exit(f"No run CSV under {args.input}. Run scripts/run_experiment.py first.")
    args.out.mkdir(parents=True, exist_ok=True)

    write_csv(rows, args.out / "all_runs.csv")
    summary = summarise(rows, [m for m in METRICS if any(m in r for r in rows)])
    write_csv(summary, args.out / "summary.csv")
    print(f"{len(rows)} rows from {len({r['source'] for r in rows})} runs -> {args.out}")

    ref = None
    if args.reference:
        all_runs = {s["run"] for s in summary}
        ref = next((r for r in sorted(all_runs) if r == args.reference or r.startswith(args.reference + "/")), None)
        if ref is None:
            sys.exit(f"--reference {args.reference!r} not found among {sorted(all_runs)}")

    for metric in args.metrics:
        runs, regions, cells = pivot(summary, args.split, metric)
        if not runs:
            print(f"[skip] no {metric} for split {args.split}")
            continue

        def fmt(run, reg):
            s = cells.get((run, reg))
            if s is None:
                return "–"
            return f"{s['mean']:.3f} ± {s['std']:.3f} ({s['n_seeds']})" if s["n_seeds"] > 1 else f"{s['mean']:.3f}"

        table = markdown_table(runs, regions, fmt)
        title = f"{metric} on {args.split}, mean ± std over seeds (n seeds)"
        (args.out / f"table_{metric}.md").write_text(f"# {title}\n\n{table}\n")
        print(f"\n{title}\n{table}")

        if ref:
            def dfmt(run, reg):
                s, r = cells.get((run, reg)), cells.get((ref, reg))
                return "–" if s is None or r is None else f"{s['mean'] - r['mean']:+.3f}"

            dtable = markdown_table([r for r in runs if r != ref], regions, dfmt)
            dtitle = f"{metric} on {args.split}, difference of the seed means to {ref}"
            (args.out / f"delta_{metric}.md").write_text(f"# {dtitle}\n\n{dtable}\n")
            print(f"\n{dtitle}\n{dtable}")


if __name__ == "__main__":
    main()
