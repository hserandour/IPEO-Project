"""Distances between the predictor distributions of two years (no fire labels used).

Each year is summarised by a random sample of pixels: rows = pixels, columns = normalised
predictors. Only `*_inputs.npy` files are read, so the target year's labels are never used.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

VARS = ["lst_day", "mslp", "ndvi", "pop_dens", "rel_hum", "ssrd", "sst",
        "swvl1", "t2m_mean", "tp", "vpd", "ws10", "lat", "lon"]
# sst is only defined over the ocean, lat/lon are identical every year.
DEFAULT_VARS = [v for v in VARS if v not in ("sst", "lat", "lon")]


def year_dir(root: str | Path, year: int) -> Path:
    split = "train" if year <= 2017 else "val" if year == 2018 else "test"
    return Path(root) / split / str(year)


def load_year(root, year, vars=DEFAULT_VARS, n_tiles=300, n_pixels=3000, seed=0) -> np.ndarray:
    """(n_pixels, len(vars)) normalised predictors sampled from random tiles of `year`."""
    rng = np.random.default_rng(seed)
    files = sorted(year_dir(root, year).glob("*_inputs.npy"))
    files = [files[i] for i in rng.choice(len(files), min(n_tiles, len(files)), replace=False)]
    ch = [VARS.index(v) for v in vars]
    x = np.concatenate([np.load(f)[ch].reshape(len(ch), -1).T for f in files])
    x = x[np.isfinite(x).all(axis=1)]  # land pixels with every predictor defined

    stats = json.loads((Path(root) / "stats_vars.json").read_text())
    x = (x - [stats[f"{v}_mean"] for v in vars]) / [stats[f"{v}_std"] for v in vars]
    return x[rng.choice(len(x), min(n_pixels, len(x)), replace=False)]


def _sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
    return np.clip(d2, 0, None)


def energy_distance(a: np.ndarray, b: np.ndarray) -> float:
    """2 E|A-B| - E|A-A'| - E|B-B'| (0 when the distributions are equal)."""
    m = lambda x, y: np.sqrt(_sq_dists(x, y)).mean()
    return float(2 * m(a, b) - m(a, a) - m(b, b))


def mmd_rbf(a: np.ndarray, b: np.ndarray, gamma: float | None = None) -> float:
    """Squared MMD with an RBF kernel exp(-gamma |x-y|^2), gamma = 1 / n_features by default."""
    gamma = gamma or 1.0 / a.shape[1]
    k = lambda x, y: np.exp(-gamma * _sq_dists(x, y)).mean()
    return float(k(a, a) + k(b, b) - 2 * k(a, b))


def mean_std_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Euclidean distance between the per-variable means and standard deviations (anomaly stats)."""
    return float(np.linalg.norm(np.r_[a.mean(0) - b.mean(0), a.std(0) - b.std(0)]))


METRICS = {"energy": energy_distance, "mmd": mmd_rbf, "mean_std": mean_std_distance}
