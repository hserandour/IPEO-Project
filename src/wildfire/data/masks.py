"""Land, continent and region masks (Africa, North America, Canada).

Everything here works on the model grid: `lat` (H,) and `lon` (W,) are the coordinate
vectors of the data cube, masks are (H, W) boolean arrays in the same orientation.

Typical use (after `preprocess_cube` has written `land.npy` and `meta.json`):

    build_and_save_masks("data/processed", "data/raw/continent_mask.nc")

This writes `data/processed/masks.npz` with
    land            (H, W) bool
    region_ids      (H, W) int16, continent code on land pixels, 0 elsewhere
    region_<name>   (H, W) bool for global, africa, north_america, canada
                    (each one already intersected with land)

The continent mask supplied with the project has unknown integer codes; they are identified
from the position of each code (centroid) unless you pass `africa_codes` /
`north_america_codes`. Check the printed table once with `describe_continent_codes`.

Canada is not a continent, so it is defined separately, in this order of preference:
    1. a boolean mask file you provide (`canada_path`, .npy or .npz),
    2. Natural Earth borders via the `regionmask` package (needs internet on first use),
    3. a coarse built-in polygon, accurate to roughly 0.5-1 degree near borders. This is
       fine for development; use option 1 or 2 for the final numbers.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

# Coarse outline of Canada as (lon, lat) vertices. Ocean cells are removed by the land mask,
# so only the US border, the Alaska border and Greenland (Nares Strait / Baffin Bay) matter.
CANADA_POLYGON = [
    (-141.0, 84.0), (-141.0, 60.3), (-139.0, 60.1), (-137.5, 58.9), (-135.2, 59.7),
    (-133.3, 58.0), (-131.5, 56.2), (-130.0, 55.9), (-130.0, 55.0), (-130.6, 54.7),
    (-135.0, 54.7), (-135.0, 48.3), (-123.3, 48.3), (-123.1, 49.0), (-95.15, 49.0),
    (-94.6, 48.7), (-89.6, 48.0), (-84.9, 46.9), (-84.5, 46.4), (-83.5, 46.0),
    (-82.5, 45.3), (-82.4, 43.0), (-83.1, 42.1), (-82.5, 41.7), (-79.0, 42.8),
    (-79.0, 43.3), (-76.5, 44.1), (-75.0, 45.0), (-71.5, 45.0), (-70.8, 45.4),
    (-70.0, 46.7), (-69.2, 47.45), (-68.3, 47.35), (-67.8, 47.07), (-67.8, 45.7),
    (-67.4, 45.2), (-66.9, 44.8), (-66.0, 43.0), (-52.0, 43.0), (-52.0, 47.5),
    (-53.0, 50.0), (-55.0, 52.2), (-57.0, 55.0), (-60.5, 58.5), (-62.0, 60.0),
    (-59.0, 62.0), (-59.0, 66.5), (-62.5, 68.5), (-66.0, 72.0), (-70.0, 75.0),
    (-74.0, 78.0), (-72.0, 80.0), (-64.5, 81.3), (-58.5, 83.0), (-58.0, 84.0),
]

REGION_NAMES = ("global", "africa", "north_america", "canada")


# --------------------------------------------------------------------------- geometry
def to_180(lon) -> np.ndarray:
    """Longitudes in [-180, 180)."""
    lon = np.asarray(lon, dtype=float)
    return (lon + 180.0) % 360.0 - 180.0


def polygon_mask(lat, lon, polygon) -> np.ndarray:
    """(H, W) bool: grid points inside a (lon, lat) polygon (even-odd ray casting)."""
    lon2d, lat2d = np.meshgrid(to_180(lon), np.asarray(lat, dtype=float))
    pts = np.asarray(polygon, dtype=float)
    inside = np.zeros(lon2d.shape, dtype=bool)
    for (xa, ya), (xb, yb) in zip(pts, np.roll(pts, -1, axis=0)):
        crosses = (ya > lat2d) != (yb > lat2d)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_int = (xb - xa) * (lat2d - ya) / (yb - ya) + xa
        inside ^= crosses & (lon2d < x_int)
    return inside


# --------------------------------------------------------------------------- land / continents
def land_mask_from_lsm(lsm, threshold: float = 0.5) -> np.ndarray:
    """Boolean land mask from a land-sea mask (fraction of land per cell)."""
    lsm = np.asarray(lsm, dtype=float)
    return np.nan_to_num(lsm, nan=0.0) >= threshold


def _nearest_index(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    return np.abs(dst[:, None] - src[None, :]).argmin(axis=1)


def load_continent_mask(path, variable: str | None = None):
    """Load an integer continent mask. Supports .npy, .npz, .nc and .zarr.

    Returns (array, lat, lon); lat / lon are None when the file has no coordinates.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path), None, None
    if suffix == ".npz":
        z = np.load(path)
        return z[variable or z.files[0]], None, None
    if suffix in (".nc", ".zarr"):
        import xarray as xr

        ds = xr.open_zarr(path) if suffix == ".zarr" else xr.open_dataset(path)
        name = variable or list(ds.data_vars)[0]
        da = ds[name]
        lat_name = next(d for d in da.dims if d.lower() in ("lat", "latitude"))
        lon_name = next(d for d in da.dims if d.lower() in ("lon", "longitude"))
        da = da.transpose(lat_name, lon_name)
        return da.values, ds[lat_name].values, ds[lon_name].values
    raise ValueError(f"Unsupported continent mask format {suffix!r} (use .npy, .npz, .nc, .zarr)")


def align_to_grid(mask, mask_lat, mask_lon, lat, lon) -> np.ndarray:
    """Resample a mask onto the data grid by nearest neighbour (no-op if grids agree)."""
    mask = np.asarray(mask)
    if mask_lat is None or mask_lon is None:
        if mask.shape != (len(lat), len(lon)):
            raise ValueError(
                f"Continent mask shape {mask.shape} != grid {(len(lat), len(lon))} and the file "
                "has no coordinates to resample with."
            )
        return mask
    iy = _nearest_index(np.asarray(mask_lat, float), np.asarray(lat, float))
    ix = _nearest_index(to_180(mask_lon), to_180(lon))
    return mask[np.ix_(iy, ix)]


def describe_continent_codes(continent, lat, lon) -> list[dict]:
    """Code, pixel count and centroid of every non-zero code, to identify the continents."""
    lon2d, lat2d = np.meshgrid(to_180(lon), np.asarray(lat, float))
    rows = []
    for code in np.unique(continent[np.isfinite(continent)] if continent.dtype.kind == "f" else continent):
        if code == 0:
            continue
        sel = continent == code
        rows.append({"code": int(code), "n_pixels": int(sel.sum()),
                     "centroid_lat": float(lat2d[sel].mean()), "centroid_lon": float(lon2d[sel].mean())})
    return rows


def guess_continent_codes(continent, lat, lon, max_dist: float = 25.0) -> dict[str, list[int]]:
    """Identify Africa and North America from the centroid of each code."""
    refs = {"africa": (2.0, 20.0), "north_america": (48.0, -100.0)}
    rows = describe_continent_codes(continent, lat, lon)
    out = {}
    for name, (rlat, rlon) in refs.items():
        dist = [np.hypot(r["centroid_lat"] - rlat, r["centroid_lon"] - rlon) for r in rows]
        best = int(np.argmin(dist))
        if dist[best] > max_dist:
            raise ValueError(
                f"Could not identify {name} from the continent mask. Pass the codes explicitly. "
                f"Codes found: {rows}"
            )
        out[name] = [rows[best]["code"]]
    return out


# --------------------------------------------------------------------------- Canada
def _canada_from_regionmask(lat, lon) -> np.ndarray:
    import regionmask

    countries = regionmask.defined_regions.natural_earth_v5_0_0.countries_50
    number = countries.numbers[list(countries.names).index("Canada")]
    lon180 = to_180(lon)
    order = np.argsort(lon180)
    m = countries.mask(lon180[order], np.asarray(lat, float)).values  # (H, W sorted)
    out = np.zeros_like(m, dtype=bool)
    out[:, order] = m == number
    return out


def canada_mask(lat, lon, canada_path=None, method: str = "auto") -> np.ndarray:
    """Canada on the model grid (not yet intersected with land / North America).

    method: "auto" (regionmask if it works, else polygon), "regionmask", or "polygon".
    """
    if canada_path is not None:
        p = Path(canada_path)
        arr = np.load(p) if p.suffix == ".npy" else np.load(p)[np.load(p).files[0]]
        if arr.shape != (len(lat), len(lon)):
            raise ValueError(f"Canada mask shape {arr.shape} != grid {(len(lat), len(lon))}")
        return arr.astype(bool)
    if method in ("auto", "regionmask"):
        try:
            return _canada_from_regionmask(lat, lon)
        except Exception as exc:  # missing package, no internet, API change
            if method == "regionmask":
                raise
            warnings.warn(f"regionmask unavailable ({type(exc).__name__}); using the coarse "
                          "built-in Canada polygon (about 0.5-1 degree accuracy).")
    return polygon_mask(lat, lon, CANADA_POLYGON)


# --------------------------------------------------------------------------- assembling
def build_region_masks(
    land,
    continent,
    lat,
    lon,
    africa_codes=None,
    north_america_codes=None,
    canada_path=None,
    canada_method: str = "auto",
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Returns (regions, region_ids).

    regions: {"global", "africa", "north_america", "canada"} boolean masks, each intersected
    with land; Canada is also restricted to North America so it is a true subset.
    region_ids: int16 continent code on land pixels (0 elsewhere), used for region-balanced
    sampling and region-based loss weights.
    """
    land = np.asarray(land, dtype=bool)
    continent = np.nan_to_num(np.asarray(continent), nan=0).astype(np.int32)
    if africa_codes is None or north_america_codes is None:
        guess = guess_continent_codes(continent, lat, lon)
        africa_codes = africa_codes or guess["africa"]
        north_america_codes = north_america_codes or guess["north_america"]
        warnings.warn(f"Continent codes inferred from centroids: Africa={africa_codes}, "
                      f"North America={north_america_codes}. Verify with describe_continent_codes().")
    africa = np.isin(continent, africa_codes) & land
    north_america = np.isin(continent, north_america_codes) & land
    canada = canada_mask(lat, lon, canada_path, canada_method) & north_america
    regions = {"global": land, "africa": africa, "north_america": north_america, "canada": canada}
    region_ids = np.where(land, continent, 0).astype(np.int16)
    return regions, region_ids


def save_masks(path, land, region_ids, regions: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    arrays = {"land": np.asarray(land, bool), "region_ids": np.asarray(region_ids, np.int16)}
    arrays.update({f"region_{k}": np.asarray(v, bool) for k, v in regions.items()})
    np.savez_compressed(path, **arrays)


def load_masks(path) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Returns (land, region_ids, regions)."""
    z = np.load(path)
    regions = {k[len("region_"):]: z[k] for k in z.files if k.startswith("region_") and k != "region_ids"}
    return z["land"], z["region_ids"], regions


def build_and_save_masks(
    processed_dir,
    continent_path,
    continent_variable: str | None = None,
    africa_codes=None,
    north_america_codes=None,
    canada_path=None,
    canada_method: str = "auto",
) -> dict[str, np.ndarray]:
    """Build the masks for a preprocessed cube and write `masks.npz` next to it."""
    processed_dir = Path(processed_dir)
    meta = json.loads((processed_dir / "meta.json").read_text())
    lat, lon = np.asarray(meta["lat"]), np.asarray(meta["lon"])
    land = np.load(processed_dir / "land.npy")
    cont, c_lat, c_lon = load_continent_mask(continent_path, continent_variable)
    cont = align_to_grid(cont, c_lat, c_lon, lat, lon)
    regions, region_ids = build_region_masks(
        land, cont, lat, lon, africa_codes, north_america_codes, canada_path, canada_method
    )
    save_masks(processed_dir / "masks.npz", land, region_ids, regions)
    for name, m in regions.items():
        print(f"{name:>14s}: {int(m.sum()):>9,d} pixels")
    return regions