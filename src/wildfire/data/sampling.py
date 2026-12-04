"""Which crops to draw during training, and how to weight them.

The global grid is divided into square cells of `crop` pixels. A training sample is a pair
(time step t, cell). `build_crop_index` lists every pair that has enough valid (land and
trainable) pixels together with whether the target contains fire, and `make_sample_weights`
turns that list into sampling probabilities for a `WeightedRandomSampler`:

    uniform           every (t, cell) equally likely;
    fire-aware        a chosen fraction of the crops contains fire (fire is rare, so most
                      uniform crops would be empty);
    region-balanced   regions (continents) get fixed shares of the crops, e.g. equal quotas
                      instead of the natural share where Africa dominates;
    both              regions first, then the fire / no-fire split inside each region.

The loss itself can also be re-weighted per region with `loss_weight_map` (downweight
Africa) or `inverse_frequency_weight_map`; the dataset returns the map crop as `weight`.
The same scheme must be used in every experiment that is compared.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CropIndex:
    t: np.ndarray          # (N,) input time step
    gy: np.ndarray         # (N,) cell row
    gx: np.ndarray         # (N,) cell column
    has_fire: np.ndarray   # (N,) target has fire inside the valid pixels of the cell
    region: np.ndarray     # (N,) dominant region code of the cell
    crop: int
    grid: tuple[int, int]

    def __len__(self) -> int:
        return len(self.t)


def _block_sum(a: np.ndarray, crop: int) -> np.ndarray:
    ys, xs = np.arange(0, a.shape[0], crop), np.arange(0, a.shape[1], crop)
    return np.add.reduceat(np.add.reduceat(a.astype(np.int32), ys, axis=0), xs, axis=1)


def build_crop_index(
    burned,
    train_t,
    valid,
    crop: int = 128,
    region_ids: np.ndarray | None = None,
    min_valid_frac: float = 0.05,
) -> CropIndex:
    """Enumerate all (t, cell) pairs usable for training.

    Args:
        burned: (T, H, W) burned array; the target of input step t is burned[t + 1].
        train_t: allowed input steps (already restricted to the selected training years).
        valid: (H, W) bool, land AND the spatial training mask.
        region_ids: (H, W) int continent codes (0 = none) for region-balanced sampling.
        min_valid_frac: cells with fewer valid pixels than this fraction of crop**2 are skipped.
    """
    valid = np.asarray(valid, dtype=bool)
    valid_cells = _block_sum(valid, crop)
    ok = valid_cells >= min_valid_frac * crop * crop
    if not ok.any():
        raise ValueError("No cell has enough valid pixels; check the training mask / crop size.")

    if region_ids is None:
        cell_region = np.zeros(ok.shape, dtype=np.int16)
    else:
        codes = [c for c in np.unique(region_ids[valid]) if c != 0] or [0]
        per_code = np.stack([_block_sum(valid & (region_ids == c), crop) for c in codes])
        cell_region = np.asarray(codes, dtype=np.int16)[per_code.argmax(0)]

    gy, gx = np.nonzero(ok)
    train_t = np.asarray(train_t)
    has_fire = np.zeros((len(train_t), len(gy)), dtype=bool)
    for i, t in enumerate(train_t):
        fire = _block_sum(valid & (np.asarray(burned[t + 1]) > 0), crop)
        has_fire[i] = fire[gy, gx] > 0

    n_cells = len(gy)
    return CropIndex(
        t=np.repeat(train_t, n_cells).astype(np.int32),
        gy=np.tile(gy, len(train_t)).astype(np.int16),
        gx=np.tile(gx, len(train_t)).astype(np.int16),
        has_fire=has_fire.ravel(),
        region=np.tile(cell_region[gy, gx], len(train_t)),
        crop=crop,
        grid=ok.shape,
    )


def make_sample_weights(
    index: CropIndex,
    fire_fraction: float | None = None,
    region_balanced: bool = False,
    region_quota: dict | None = None,
) -> np.ndarray:
    """Sampling probability of every entry of `index` (sums to 1).

    Args:
        fire_fraction: target share of crops whose target contains fire, e.g. 0.5.
            None = no fire-aware sampling.
        region_balanced: draw regions with fixed shares instead of their natural share.
        region_quota: {region code: share}; default = equal shares of the regions present.
    """
    groups = index.region if region_balanced else np.zeros(len(index), dtype=np.int16)
    codes = np.unique(groups)
    if region_balanced and region_quota:
        quota = {int(c): float(region_quota.get(int(c), 0.0)) for c in codes}
    else:
        quota = {int(c): 1.0 / len(codes) for c in codes}
    total = sum(quota.values())

    w = np.zeros(len(index), dtype=np.float64)
    for c in codes:
        sel = groups == c
        n = int(sel.sum())
        fire = index.has_fire[sel]
        n_fire = int(fire.sum())
        if fire_fraction is not None and 0 < n_fire < n:
            within = np.where(fire, fire_fraction / n_fire, (1.0 - fire_fraction) / (n - n_fire))
        else:
            within = np.full(n, 1.0 / n)
        w[sel] = quota[int(c)] / total * within
    return w / w.sum()


# --------------------------------------------------------------------------- loss weights
def loss_weight_map(land, regions: dict, factors: dict, default: float = 1.0) -> np.ndarray:
    """(H, W) per-pixel loss weights: `factors[region]` inside a region, `default` elsewhere.
    Example: {"africa": 0.5} halves the weight of African pixels."""
    w = np.full(np.asarray(land).shape, default, dtype=np.float32)
    for name, factor in factors.items():
        w[regions[name]] = factor
    return w * np.asarray(land, dtype=np.float32)


def inverse_frequency_weight_map(
    region_ids, valid, counts: np.ndarray | None = None, power: float = 1.0
) -> np.ndarray:
    """(H, W) weights proportional to (mean count / count of the pixel's region) ** power.

    counts: (H, W) quantity whose per-region total defines "frequency" (default: number of
    valid pixels; pass fire counts to balance fire pixels). power < 1 softens the effect.
    """
    region_ids = np.asarray(region_ids)
    valid = np.asarray(valid, dtype=bool)
    basis = valid.astype(np.float64) if counts is None else np.asarray(counts, dtype=np.float64) * valid
    codes = [c for c in np.unique(region_ids[valid]) if c != 0]
    totals = {c: basis[region_ids == c].sum() for c in codes}
    mean_total = np.mean([v for v in totals.values() if v > 0])
    # valid pixels without a region code (e.g. islands missing from the continent mask)
    # keep weight 1 instead of being silently dropped from the loss
    w = np.ones(region_ids.shape, dtype=np.float32)
    for c, tot in totals.items():
        if tot > 0:
            w[region_ids == c] = (mean_total / tot) ** power
    return w * valid