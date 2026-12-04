"""Turn the SeasFire cube into compact arrays that the training code can memory-map.

`preprocess_cube` reads an xarray Dataset (zarr / netCDF, dims time x lat x lon) and writes
to `out_dir`:

    predictors.npy   (T, C, H, W)  transformed (log1p ...) but NOT normalised; NaN kept
    burned.npy       (T, H, W)     uint8, 1 where burned area > 0
    land.npy         (H, W)        bool land mask
    time_stats.npz   per time step and variable: sum, sum of squares, pixel count (land only)
    meta.json        variable names, transforms, years, step of year, lat, lon, shapes

Normalisation is applied on the fly by `Normalizer`. Because per-time-step sums are stored,
the mean / std of ANY set of training steps (all 2002-2017, or just 3 selected years) is
obtained exactly without touching the data again, and only training steps ever contribute.
Decide once whether stats come from all training years or from the selected years and keep
that choice identical across experiments (`stats` option of `build_datasets`).

The variable names below follow the SeasFire cube but are assumptions: pass your own
`predictors` dict ({name: transform}) and check with `check_variables`. Transforms:
"none", "log1p" (for skewed variables such as precipitation and population density), "sqrt".
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DEFAULT_PREDICTORS = {
    "t2m_mean": "none",   # 2 m temperature
    "vpd": "none",        # vapour pressure deficit
    "tp": "log1p",        # total precipitation
    "swvl1": "none",      # soil moisture
    "ndvi": "none",       # vegetation greenness
    "lai": "none",        # leaf area index
    "pop_dens": "log1p",  # population density
}
DEFAULT_BURNED_VAR = "gwis_ba"
DEFAULT_LAND_VAR = "lsm"

TRANSFORMS = {
    "none": lambda a: a,
    "log1p": lambda a: np.log1p(np.clip(a, 0, None)),
    "sqrt": lambda a: np.sqrt(np.clip(a, 0, None)),
}

_TIME = ("time", "date")
_LAT = ("latitude", "lat")
_LON = ("longitude", "lon")


def _find_dim(dims, candidates) -> str:
    for d in dims:
        if d.lower() in candidates:
            return d
    raise ValueError(f"None of {candidates} found among dims {tuple(dims)}")


def check_variables(ds, names) -> None:
    missing = [n for n in names if n not in ds.variables]
    if missing:
        raise KeyError(f"Variables not in the dataset: {missing}. Available: {sorted(ds.data_vars)}")


def years_and_steps(time) -> tuple[np.ndarray, np.ndarray]:
    """Year and 0-based step-of-year of every time stamp (robust to the number of steps)."""
    years = np.asarray(time).astype("datetime64[Y]").astype(int) + 1970
    steps = np.zeros(len(years), dtype=np.int16)
    for y in np.unique(years):
        idx = np.flatnonzero(years == y)
        steps[idx] = np.arange(len(idx))
    return years.astype(np.int16), steps


# --------------------------------------------------------------------------- normaliser
class Normalizer:
    """Per-variable standardisation: (x - mean) / std, NaN / inf -> 0 (the mean)."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, variables: list[str]):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.variables = list(variables)

    @classmethod
    def from_time_stats(cls, time_stats: dict, t_idx, variables, eps: float = 1e-6) -> "Normalizer":
        """Statistics of the given time steps (land pixels only), from stored sums."""
        t_idx = np.asarray(t_idx)
        n = time_stats["count"][t_idx].sum(0).astype(np.float64)
        mean = time_stats["sum"][t_idx].sum(0) / np.maximum(n, 1)
        var = time_stats["sumsq"][t_idx].sum(0) / np.maximum(n, 1) - mean**2
        return cls(mean, np.sqrt(np.maximum(var, 0)) + eps, variables)

    def __call__(self, arr: np.ndarray, idx=None) -> np.ndarray:
        """arr: (C', ...) float array holding the variables `idx` (default: all)."""
        idx = slice(None) if idx is None else np.asarray(idx)
        shape = (-1,) + (1,) * (arr.ndim - 1)
        out = (arr - self.mean[idx].reshape(shape)) / self.std[idx].reshape(shape)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

    def to_json(self, path) -> None:
        Path(path).write_text(json.dumps({"variables": self.variables, "mean": self.mean.tolist(),
                                          "std": self.std.tolist()}, indent=2))

    @classmethod
    def from_json(cls, path) -> "Normalizer":
        d = json.loads(Path(path).read_text())
        return cls(d["mean"], d["std"], d["variables"])


# --------------------------------------------------------------------------- main routine
def preprocess_cube(
    ds,
    out_dir,
    predictors: dict[str, str] | None = None,
    burned_var: str = DEFAULT_BURNED_VAR,
    land_var: str | None = DEFAULT_LAND_VAR,
    land_threshold: float = 0.5,
    dtype: str = "float32",
    chunk: int = 46,
) -> Path:
    """Write the processed arrays described in the module docstring and return `out_dir`.

    Args:
        ds: xarray Dataset (e.g. `xr.open_zarr(path)`).
        predictors: {variable: transform}. Variables without a time dimension are repeated.
        land_var: land-sea mask variable (fraction of land). Falls back to "has data" with a
            warning when missing.
        dtype: storage dtype of predictors.npy. float16 halves the size but loses precision
            on large raw values such as temperature in kelvin (about 0.25 K at 300 K).
        chunk: time steps processed at once.
    """
    predictors = dict(predictors or DEFAULT_PREDICTORS)
    check_variables(ds, [*predictors, burned_var])
    for name, tr in predictors.items():
        if tr not in TRANSFORMS:
            raise ValueError(f"Unknown transform {tr!r} for {name}; choose from {list(TRANSFORMS)}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ref = ds[burned_var]
    tname, latname, lonname = (_find_dim(ref.dims, c) for c in (_TIME, _LAT, _LON))
    T, H, W = (ds.sizes[d] for d in (tname, latname, lonname))
    C = len(predictors)
    names = list(predictors)

    # land mask
    if land_var and land_var in ds.variables:
        lsm = ds[land_var]
        if tname in lsm.dims:
            lsm = lsm.isel({tname: 0})
        land = np.nan_to_num(lsm.transpose(latname, lonname).values, nan=0.0) >= land_threshold
    else:
        import warnings

        warnings.warn(f"Land variable {land_var!r} not found; using 'first predictor is not NaN'.")
        first = ds[names[0]]
        first = first.isel({tname: 0}) if tname in first.dims else first
        land = np.isfinite(first.transpose(latname, lonname).values)

    years, steps = years_and_steps(ds[tname].values)

    pred = np.lib.format.open_memmap(out / "predictors.npy", mode="w+", dtype=dtype, shape=(T, C, H, W))
    burned = np.lib.format.open_memmap(out / "burned.npy", mode="w+", dtype=np.uint8, shape=(T, H, W))
    sums, sumsq = np.zeros((T, C)), np.zeros((T, C))
    count = np.zeros((T, C), dtype=np.int64)

    def read(da, a, b):
        if tname in da.dims:
            return da.isel({tname: slice(a, b)}).transpose(tname, latname, lonname).values.astype(np.float32)
        static = da.transpose(latname, lonname).values.astype(np.float32)
        return np.broadcast_to(static, (b - a, H, W))

    for a in range(0, T, chunk):
        b = min(a + chunk, T)
        for c, (name, tr) in enumerate(predictors.items()):
            arr = TRANSFORMS[tr](read(ds[name], a, b))
            pred[a:b, c] = arr
            valid = land[None] & np.isfinite(arr)
            v = np.where(valid, arr, 0.0).astype(np.float64)
            sums[a:b, c], sumsq[a:b, c], count[a:b, c] = v.sum((1, 2)), (v**2).sum((1, 2)), valid.sum((1, 2))
        burned[a:b] = np.nan_to_num(read(ds[burned_var], a, b), nan=0.0) > 0
    pred.flush()
    burned.flush()

    np.save(out / "land.npy", land)
    np.savez(out / "time_stats.npz", sum=sums, sumsq=sumsq, count=count)
    lon = to_180_list(ds[lonname].values)
    meta = {
        "variables": names, "transforms": predictors, "burned_var": burned_var,
        "shape": [T, C, H, W], "dtype": dtype,
        "years": years.tolist(), "step_of_year": steps.tolist(),
        "lat": np.asarray(ds[latname].values, dtype=float).tolist(), "lon": lon,
    }
    (out / "meta.json").write_text(json.dumps(meta))
    return out


def to_180_list(lon) -> list[float]:
    return (((np.asarray(lon, dtype=float) + 180.0) % 360.0) - 180.0).tolist()


def load_time_stats(processed_dir) -> dict:
    z = np.load(Path(processed_dir) / "time_stats.npz")
    return {k: z[k] for k in z.files}