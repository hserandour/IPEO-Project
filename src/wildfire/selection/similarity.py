"""Distance between two years' predictors, compared at the same place and season.

Every year of the cube has 46 steps of 8 days, so step i of one year is matched with
step i of the other, pixel by pixel. The distance is the RMSE of the standardised
predictors over the (step, pixel) cells where both years are defined. Burned area
(`gwis_ba`) is never read, so no fire labels are used.
"""

from __future__ import annotations

import numpy as np
import xarray as xr

PREDICTORS = ["mslp", "ndvi", "pop_dens", "rel_hum", "t2m_mean", "tp", "vpd", "ws10"]
STEPS_PER_YEAR = 46


def load_cube(path, variables=PREDICTORS) -> xr.Dataset:
    return xr.open_zarr(path)[variables]


def standardisation(ds: xr.Dataset, years) -> dict[str, tuple[float, float]]:
    """{variable: (mean, std)} over `years` (use the training years only)."""
    sub = ds.sel(time=ds.time.dt.year.isin(list(years)))
    return {v: (float(sub[v].mean()), float(sub[v].std())) for v in ds.data_vars}


def year_array(ds: xr.Dataset, year: int, stats: dict) -> np.ndarray:
    """(V, 46, H, W) standardised predictors of `year`."""
    sub = ds.sel(time=str(year)).isel(time=slice(0, STEPS_PER_YEAR))
    return np.stack([(sub[v].values - m) / s for v, (m, s) in stats.items()])


def paired_rmse(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a).all(0) & np.isfinite(b).all(0)  # (46, H, W): land cells
    return float(np.sqrt(np.mean((a - b)[:, ok] ** 2)))
