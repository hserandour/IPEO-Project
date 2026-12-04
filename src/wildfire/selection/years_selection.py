"""Choose k training years for a target year, without using the target's fire labels.

Strategies: "similarity" (closest predictor distribution), "most_recent", "random", "all".
Design on the validation year (2018), then apply unchanged to the test year (2019).

    PYTHONPATH=src python -m wildfire.selection.years_selection --target 2018 --metric energy
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from wildfire.selection.similarity import METRICS, load_year

ROOT = Path(__file__).resolve().parents[3] / "data" / "raw" / "seas_npy"
TRAIN_YEARS = list(range(2002, 2018))


def rank_years(target_year, metric="energy", candidates=TRAIN_YEARS, root=ROOT,
               n_seeds=10, seed=0, **load_kw):
    """[(year, distance), ...] sorted from most to least similar to `target_year`.

    The distance is averaged over `n_seeds` independent pixel samples, since a single
    sample is too noisy to rank the years reliably.
    """
    dist = dict.fromkeys(candidates, 0.0)
    for s in range(seed * n_seeds, (seed + 1) * n_seeds):
        target = load_year(root, target_year, seed=s, **load_kw)
        for y in candidates:
            dist[y] += METRICS[metric](load_year(root, y, seed=s, **load_kw), target) / n_seeds
    return sorted(dist.items(), key=lambda kv: kv[1])


def select_years(strategy, k, target_year=None, candidates=TRAIN_YEARS, seed=0, **rank_kw):
    if strategy == "all":
        return list(candidates)
    if strategy == "most_recent":
        return sorted(candidates)[-k:]
    if strategy == "random":
        return sorted(np.random.default_rng(seed).choice(candidates, k, replace=False).tolist())
    if strategy == "similarity":
        return sorted(y for y, _ in rank_years(target_year, candidates=candidates, **rank_kw)[:k])
    raise ValueError(f"Unknown strategy: {strategy!r}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--target", type=int, default=2018)
    p.add_argument("--metric", choices=METRICS, default="energy")
    p.add_argument("--k", type=int, default=3)
    args = p.parse_args()

    ranking = rank_years(args.target, args.metric)
    for year, d in ranking:
        print(f"{year}  {d:.4f}")
    print(f"top-{args.k}:", sorted(y for y, _ in ranking[:args.k]))
