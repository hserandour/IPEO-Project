"""Which time steps and which pixels a model is allowed to train on.

Temporal side
    - fixed splits: train 2002-2017, validation 2018, test 2019;
    - `valid_input_times` keeps only input steps t whose target t+1 is in the same allowed
      years, so a training sample never reaches into another split or an unselected year;
    - `select_years` implements the year-selection strategies of Direction B (all, most
      recent k, random k, explicit list, top-k by a similarity score computed from
      predictors only).

Spatial side (Direction A)
    - `build_train_mask` returns the pixels used for the training loss: all land, all land
      except a region (e.g. Africa), only one region, or all land minus randomly removed
      patches holding the same amount of data as a reference region. The control is
      matched on land pixels or on fire pixels.
    - `count_fire` gives per-pixel fire counts for fire matching and for reports.

A masked-out pixel is excluded from the loss; the model may still see it as spatial context
inside a crop.
"""

from __future__ import annotations

import numpy as np

DEFAULT_SPLITS = {"train": (2002, 2017), "val": (2018, 2018), "test": (2019, 2019)}


# --------------------------------------------------------------------------- time
def valid_input_times(years, allowed_years, horizon: int = 1) -> np.ndarray:
    """Input steps t with year[t] and year[t + horizon] both in `allowed_years`."""
    years = np.asarray(years)
    ok = np.isin(years, list(allowed_years))
    return np.flatnonzero(ok[:-horizon] & ok[horizon:])


def split_years(split: str, splits: dict = DEFAULT_SPLITS) -> list[int]:
    lo, hi = splits[split]
    return list(range(lo, hi + 1))


def split_times(years, split: str, horizon: int = 1, splits: dict = DEFAULT_SPLITS) -> np.ndarray:
    return valid_input_times(years, split_years(split, splits), horizon)


def select_years(
    candidates,
    strategy: str = "all",
    k: int | None = None,
    seed: int = 0,
    explicit=None,
    scores: dict | None = None,
) -> list[int]:
    """Choose training years among `candidates` (the years of the train split).

    strategy:
        "all"          every candidate;
        "most_recent"  the k latest years;
        "random"       k years drawn with `seed` (average over several seeds in experiments);
        "explicit"     the years in `explicit`;
        "top_score"    the k years with the highest `scores[year]` (e.g. similarity of the
                       year's predictors to the target period, computed without labels).
    """
    candidates = sorted(int(y) for y in candidates)
    if strategy == "all":
        return candidates
    if strategy == "explicit":
        bad = set(explicit or []) - set(candidates)
        if not explicit or bad:
            raise ValueError(f"explicit years must be a non-empty subset of the candidates; bad: {sorted(bad)}")
        return sorted(int(y) for y in explicit)
    if k is None or not 1 <= k <= len(candidates):
        raise ValueError(f"strategy {strategy!r} needs 1 <= k <= {len(candidates)}")
    if strategy == "most_recent":
        return candidates[-k:]
    if strategy == "random":
        rng = np.random.default_rng(seed)
        return sorted(int(y) for y in rng.choice(candidates, size=k, replace=False))
    if strategy == "top_score":
        if not scores:
            raise ValueError("top_score needs `scores` {year: score}")
        ranked = sorted(candidates, key=lambda y: scores[y], reverse=True)
        return sorted(ranked[:k])
    raise ValueError(f"Unknown year strategy {strategy!r}")


# --------------------------------------------------------------------------- space
def count_fire(burned, t_idx) -> np.ndarray:
    """(H, W) number of fire events in the targets burned[t + 1] of the given input steps."""
    counts = np.zeros(burned.shape[-2:], dtype=np.int32)
    for t in np.asarray(t_idx):
        counts += np.asarray(burned[t + 1]) > 0
    return counts


def _cell_sums(a: np.ndarray, patch: int) -> np.ndarray:
    ys, xs = np.arange(0, a.shape[0], patch), np.arange(0, a.shape[1], patch)
    return np.add.reduceat(np.add.reduceat(a.astype(np.int64), ys, axis=0), xs, axis=1)


def build_train_mask(
    land,
    regions: dict,
    mode: str = "all",
    region: str | None = None,
    match: str = "pixels",
    fire_counts: np.ndarray | None = None,
    patch: int = 16,
    seed: int = 0,
) -> tuple[np.ndarray, dict]:
    """Pixels whose loss is used for training, plus a summary dict.

    Args:
        mode:
            "all"            all land pixels;
            "exclude"        land minus `region` (e.g. region="africa");
            "only"           land inside `region`;
            "random_removal" land minus randomly chosen patches holding as much data as
                             `region` does (the "less data, not less Africa" control).
        match: for random_removal, equalise "pixels" (land pixels) or "fire" (fire counts,
            needs `fire_counts`). With "fire" far more land is removed than the region
            covers, because a random patch holds little fire on average.
        patch: side in pixels of the random-removal patches. Removal stops at the first
            patch that reaches the target, so the amount can overshoot by one patch.
        seed: random draw; repeat with several seeds and report mean and spread.
    """
    land = np.asarray(land, dtype=bool)
    info = {"mode": mode, "region": region, "match": match, "seed": seed}

    if mode == "all":
        mask = land.copy()
    elif mode in ("exclude", "only"):
        mask = land & (~regions[region] if mode == "exclude" else regions[region])
    elif mode == "random_removal":
        ref = regions[region] & land
        if match == "pixels":
            amount = _cell_sums(land, patch)
            target = int(ref.sum())
        elif match == "fire":
            if fire_counts is None:
                raise ValueError("match='fire' needs fire_counts (see count_fire)")
            amount = _cell_sums(land * fire_counts, patch)
            target = int(fire_counts[ref].sum())
        else:
            raise ValueError("match must be 'pixels' or 'fire'")
        n_cells = amount.size
        has_land = _cell_sums(land, patch).ravel() > 0
        order = np.random.default_rng(seed).permutation(np.flatnonzero(has_land))
        cum = np.cumsum(amount.ravel()[order])
        n_remove = int(np.searchsorted(cum, target) + 1) if target > 0 else 0
        removed = np.zeros(n_cells, dtype=bool)
        removed[order[:n_remove]] = True
        gw = amount.shape[1]
        cell_of = (np.arange(land.shape[0]) // patch)[:, None] * gw + (np.arange(land.shape[1]) // patch)[None, :]
        mask = land & ~removed[cell_of]
        info["target_amount"] = target
    else:
        raise ValueError(f"Unknown mode {mode!r}")

    info["land_pixels"] = int(land.sum())
    info["train_pixels"] = int(mask.sum())
    info["removed_fraction"] = 1.0 - mask.sum() / max(land.sum(), 1)
    info["pixels_per_region"] = {k: int((v & mask).sum()) for k, v in regions.items()}
    if fire_counts is not None:
        total = float(fire_counts[land].sum())
        info["fire_kept_fraction"] = float(fire_counts[mask].sum() / total) if total else float("nan")
        info["fire_per_region"] = {k: int(fire_counts[v & mask].sum()) for k, v in regions.items()}
    return mask, info