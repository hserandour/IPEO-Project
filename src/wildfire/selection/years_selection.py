"""Score the training years by their similarity to a target year, without fire labels.

Design on the validation year (2018), then apply unchanged to the test year (2019).
The scores plug into the shared year selection:

    scores = year_scores(2019)
    years = wildfire.data.splits.select_years(TRAIN_YEARS, "top_score", k=3, scores=scores)

    PYTHONPATH=src python -m wildfire.selection.years_selection --target 2018
"""

from __future__ import annotations

import argparse
from pathlib import Path

from wildfire.selection.similarity import load_cube, paired_rmse, standardisation, year_array

CUBE = Path(__file__).resolve().parents[3] / "data" / "raw" / "seasfire_1deg_subset.zarr"
TRAIN_YEARS = list(range(2002, 2018))


def year_scores(target_year: int, candidates=TRAIN_YEARS, cube=CUBE) -> dict[int, float]:
    """{year: -distance to target_year}: higher = more similar (for strategy "top_score")."""
    ds = load_cube(cube)
    stats = standardisation(ds, TRAIN_YEARS)
    target = year_array(ds, target_year, stats)
    return {y: -paired_rmse(year_array(ds, y, stats), target) for y in candidates}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--target", type=int, default=2018)
    p.add_argument("--k", type=int, default=3)
    args = p.parse_args()

    ranking = sorted(year_scores(args.target).items(), key=lambda kv: -kv[1])
    for year, s in ranking:
        print(f"{year}  {-s:.4f}")
    print(f"top-{args.k}:", sorted(y for y, _ in ranking[:args.k]))
