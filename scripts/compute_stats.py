"""Prepare data/processed and the statistics every experiment shares.

Usage:
    python scripts/compute_stats.py                       # whatever is missing, then stats.json
    python scripts/compute_stats.py --force               # redo preprocessing and masks too
    python scripts/compute_stats.py --year-scores 2018 2019

Steps (each skipped when its output exists, unless --force):
    1. preprocess the SeasFire cube (data/raw/seasfire_1deg_subset.zarr) into
       predictors.npy, burned.npy, land.npy, time_stats.npz, meta.json (needs xarray, zarr);
    2. build the region masks (masks.npz) from countries.geojson;
    3. write stats.json (always recomputed, it is cheap):
         - normalisation mean / std per variable over the training years 2002-2017
           ("train_all", the choice shared by all experiments; training applies it on the
           fly from time_stats.npz, this copy is for checking and for the report);
         - fire rate per split (train / val / test) and region (pixels burned at t + 1);
         - a suggested BCE pos_weight from the training fire rate.
    4. with --year-scores: label-free similarity of each training year to the given target
       years (wildfire.selection), saved to year_scores.json and read by run_experiment.py
       for the "top_score" year strategy (configs/temporal/similarity_k.yaml).

Needs numpy only, except step 1 and step 4 (xarray + zarr). No torch.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wildfire.data.masks import build_and_save_masks, load_masks  # noqa: E402
from wildfire.data.preprocessing import Normalizer, load_time_stats, preprocess_cube  # noqa: E402
from wildfire.data.splits import count_fire, split_times, split_years  # noqa: E402

DEFAULT_CUBE = ROOT / "data" / "raw" / "seasfire_1deg_subset.zarr"
DEFAULT_COUNTRIES = ROOT / "data" / "raw" / "seas_npy" / "countries.geojson"
DEFAULT_OUT = ROOT / "data" / "processed"
PROCESSED_FILES = ("predictors.npy", "burned.npy", "land.npy", "time_stats.npz", "meta.json")


def preprocess(cube: Path, out: Path) -> None:
    import xarray as xr

    if not cube.exists():
        sys.exit(f"Cube not found: {cube}. Run scripts/download_data.py first.")
    t0 = time.time()
    print(f"[preprocess] {cube} -> {out}")
    preprocess_cube(xr.open_zarr(cube), out)
    print(f"[preprocess] done in {time.time() - t0:.0f} s")


def fire_rates(burned, years, regions: dict) -> dict:
    """{split: {region: {fire, pixels, rate}}}; pixels = region pixels x target steps."""
    out = {}
    for split in ("train", "val", "test"):
        t_idx = split_times(years, split)
        counts = count_fire(burned, t_idx)
        out[split] = {"n_steps": int(len(t_idx))}
        for name, mask in regions.items():
            fire = int(counts[mask].sum())
            pixels = int(mask.sum()) * len(t_idx)
            out[split][name] = {"fire": fire, "pixels": pixels, "rate": fire / pixels if pixels else float("nan")}
    return out


def suggest_pos_weight(rate: float, power: float = 0.5) -> float:
    """Same heuristic as wildfire.losses.suggest_pos_weight (kept here to avoid torch)."""
    return float(((1.0 - rate) / max(rate, 1e-8)) ** power)


def compute_stats(out: Path) -> dict:
    meta = json.loads((out / "meta.json").read_text())
    years = np.asarray(meta["years"])
    burned = np.load(out / "burned.npy", mmap_mode="r")
    _, _, regions = load_masks(out / "masks.npz")

    train_years = [y for y in split_years("train") if y in set(years.tolist())]
    train_t = split_times(years, "train")
    norm = Normalizer.from_time_stats(load_time_stats(out), train_t, meta["variables"])
    rates = fire_rates(burned, years, regions)
    train_rate = rates["train"]["global"]["rate"]
    return {
        "train_years": train_years,
        "normalisation": {
            "source": "train_all (input steps of 2002-2017, land pixels)",
            "variables": meta["variables"],
            "transforms": meta["transforms"],
            "mean": norm.mean.tolist(),
            "std": norm.std.tolist(),
        },
        "fire_rate": rates,
        "suggested_pos_weight": {"power_0.5": suggest_pos_weight(train_rate, 0.5),
                                 "power_1.0": suggest_pos_weight(train_rate, 1.0)},
    }


def print_stats(stats: dict) -> None:
    n = stats["normalisation"]
    print(f"\nNormalisation over {stats['train_years'][0]}-{stats['train_years'][-1]}:")
    for v, m, s in zip(n["variables"], n["mean"], n["std"]):
        print(f"  {v:>10s} ({n['transforms'][v]:>5s})  mean {m:12.4f}  std {s:10.4f}")
    print("\nFire rate (burned pixels / land pixels, per target step):")
    regions = [k for k in stats["fire_rate"]["train"] if k != "n_steps"]
    print(f"  {'split':>6s} {'steps':>6s}" + "".join(f"{r:>15s}" for r in regions))
    for split, row in stats["fire_rate"].items():
        print(f"  {split:>6s} {row['n_steps']:>6d}" + "".join(f"{row[r]['rate']:>15.5f}" for r in regions))
    pw = stats["suggested_pos_weight"]
    print(f"\nSuggested pos_weight: {pw['power_0.5']:.1f} (power 0.5), {pw['power_1.0']:.1f} (power 1)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cube", type=Path, default=DEFAULT_CUBE, help="SeasFire zarr cube")
    p.add_argument("--countries", type=Path, default=DEFAULT_COUNTRIES, help="continent mask (countries.geojson)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="processed data folder")
    p.add_argument("--force", action="store_true", help="redo preprocessing and masks even if present")
    p.add_argument("--year-scores", type=int, nargs="*", metavar="YEAR",
                   help="also score the training years against these target years (e.g. 2018 2019)")
    args = p.parse_args()

    out = args.out
    if args.force or not all((out / f).exists() for f in PROCESSED_FILES):
        preprocess(args.cube, out)
    else:
        print(f"[skip] preprocessed arrays already in {out}")

    if args.force or not (out / "masks.npz").exists():
        print(f"[masks] {args.countries}")
        build_and_save_masks(out, args.countries)
    else:
        print(f"[skip] {out / 'masks.npz'} exists")

    stats = compute_stats(out)
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print_stats(stats)
    print(f"\n[done] {out / 'stats.json'}")

    if args.year_scores:
        from wildfire.selection.years_selection import year_scores

        path = out / "year_scores.json"
        cached = json.loads(path.read_text()) if path.exists() else {}
        for target in args.year_scores:
            t0 = time.time()
            scores = year_scores(target, cube=args.cube)
            cached[str(target)] = {str(y): s for y, s in scores.items()}
            ranking = sorted(scores, key=scores.get, reverse=True)
            print(f"[year scores] target {target}: most similar {ranking[:5]} ({time.time() - t0:.0f} s)")
        path.write_text(json.dumps(cached, indent=2))
        print(f"[done] {path}")


if __name__ == "__main__":
    main()
