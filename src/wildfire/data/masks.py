"""Land, continent and region masks (Africa, North America, Canada).

Everything here works on the model grid: `lat` (H,) and `lon` (W,) are the coordinate
vectors of the data cube, masks are (H, W) boolean arrays in the same orientation.

Typical use (after `preprocess_cube` has written `land.npy` and `meta.json`):

    build_and_save_masks("data/processed", "data/raw/seas_npy/countries.geojson")

This writes `data/processed/masks.npz` with
    land            (H, W) bool
    region_ids      (H, W) int16, continent code on land pixels, 0 elsewhere
    region_<name>   (H, W) bool for global, africa, north_america, canada
                    (each one already intersected with land)
    code_names      names of the region_ids codes (code_names[k] = name of code k)

Project mask: `countries.geojson` (Natural Earth 1:110m, 177 countries), the continent mask
the project brief provides "to define Africa and North America". Every country polygon is
rasterised on the grid (a pixel belongs to the polygon holding its centre), and continents
and Canada are read from the result (`CONTINENT` and `ADMIN` properties). Natural Earth's
North America includes Mexico, Central America, the Caribbean and Greenland. At 1 deg many
coastal land pixels have their centre in the sea; they take the country of the nearest
pixel within `max_fill` pixels (see `masks_from_geojson`).

Other continent masks (.nc / .zarr / .npy / .npz with integer codes) still work: the codes
are identified from the position of each code (centroid) unless you pass `africa_codes` /
`north_america_codes`. Canada is then defined separately, in this order of preference:
    1. a boolean mask file you provide (`canada_path`, .npy or .npz),
    2. Natural Earth borders via the `regionmask` package (needs internet on first use),
    3. a coarse built-in polygon, accurate to roughly 0.5-1 degree near borders.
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


# --------------------------------------------------------------------------- countries.geojson
# region_ids codes when the masks come from countries.geojson (0 = no continent / sea).
CONTINENT_CODES = {
    "Africa": 1, "Antarctica": 2, "Asia": 3, "Europe": 4,
    "North America": 5, "Oceania": 6, "South America": 7,
}


def _rings(geometry: dict) -> list:
    """All rings (outer boundaries and holes) of a GeoJSON Polygon or MultiPolygon."""
    if geometry["type"] == "Polygon":
        return list(geometry["coordinates"])
    if geometry["type"] == "MultiPolygon":
        return [ring for poly in geometry["coordinates"] for ring in poly]
    raise ValueError(f"Unsupported geometry type {geometry['type']!r}")


def rasterize_countries(path, lat, lon) -> tuple[np.ndarray, list[dict]]:
    """(H, W) int16 country number (feature index + 1, 0 = no country) and feature properties.

    A pixel belongs to a country when its centre lies inside it. All rings of a feature are
    combined by even-odd parity, so holes (Lesotho inside South Africa) are respected.
    Coordinates must be lon / lat in degrees (CRS84), with longitudes in [-180, 180].
    """
    features = json.loads(Path(path).read_text())["features"]
    lat, lon = np.asarray(lat, dtype=float), to_180(lon)
    ids = np.zeros((len(lat), len(lon)), dtype=np.int16)
    for k, feature in enumerate(features, start=1):
        inside = np.zeros(ids.shape, dtype=bool)
        for ring in _rings(feature["geometry"]):
            pts = np.asarray(ring, dtype=float)[:, :2]
            # ray casting only inside the ring's bounding box (much faster)
            iy = np.flatnonzero((lat >= pts[:, 1].min()) & (lat <= pts[:, 1].max()))
            ix = np.flatnonzero((lon >= pts[:, 0].min()) & (lon <= pts[:, 0].max()))
            if iy.size and ix.size:
                inside[np.ix_(iy, ix)] ^= polygon_mask(lat[iy], lon[ix], pts)
        ids[inside] = k
    return ids, [f["properties"] for f in features]


def fill_from_nearest(ids: np.ndarray, land: np.ndarray, max_dist: float) -> np.ndarray:
    """Give land pixels with code 0 the code of the nearest non-zero pixel, if it lies within
    `max_dist` pixels (Euclidean, in grid pixels; longitude wraps around the dateline)."""
    from scipy.ndimage import distance_transform_edt

    w = ids.shape[1]
    pad = min(int(np.ceil(max_dist)), w)
    ext = np.concatenate([ids[:, w - pad:], ids, ids[:, :pad]], axis=1)
    dist, (iy, ix) = distance_transform_edt(ext == 0, return_indices=True)
    nearest, dist = ext[iy, ix][:, pad:pad + w], dist[:, pad:pad + w]
    fill = np.asarray(land, dtype=bool) & (ids == 0) & (dist <= max_dist)
    out = ids.copy()
    out[fill] = nearest[fill]
    return out


def masks_from_geojson(land, lat, lon, path, max_fill: float = 2.0):
    """Region masks from the project's countries.geojson.

    Args:
        land: (H, W) bool land mask of the cube.
        max_fill: land pixels whose centre is in no country (coasts, small islands) take
            the country of the nearest pixel within this many pixels; farther ones get
            continent code 0 (still in "global", in no region).

    Returns:
        regions: {"global", "africa", "north_america", "canada"} bool masks within land;
            Canada is a subset of North America by construction.
        region_ids: (H, W) int16 continent code (`CONTINENT_CODES`) on land, 0 elsewhere.
        info: pixel counts, including land pixels left without a continent.
    """
    land = np.asarray(land, dtype=bool)
    country, props = rasterize_countries(path, lat, lon)
    centres_in_country = int((land & (country > 0)).sum())
    country = fill_from_nearest(country, land, max_fill)

    to_continent = np.zeros(len(props) + 1, dtype=np.int16)
    for k, p in enumerate(props, start=1):
        to_continent[k] = CONTINENT_CODES.get(p.get("CONTINENT"), 0)
    region_ids = np.where(land, to_continent[country], 0).astype(np.int16)

    canada_ids = [k for k, p in enumerate(props, start=1) if p.get("ADMIN") == "Canada"]
    if not canada_ids:
        raise ValueError(f"No feature with ADMIN == 'Canada' in {path}")
    regions = {
        "global": land,
        "africa": region_ids == CONTINENT_CODES["Africa"],
        "north_america": region_ids == CONTINENT_CODES["North America"],
        "canada": land & np.isin(country, canada_ids),
    }
    info = {
        "land_pixels": int(land.sum()),
        "land_centre_in_a_country": centres_in_country,
        "land_filled_from_neighbour": int((land & (country > 0)).sum()) - centres_in_country,
        "land_without_continent": int((land & (region_ids == 0)).sum()),
    }
    return regions, region_ids, info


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


def save_masks(path, land, region_ids, regions: dict, code_names: dict[int, str] | None = None) -> None:
    """code_names: {code: name} of the region_ids codes, stored as `code_names[code]`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"land": np.asarray(land, bool), "region_ids": np.asarray(region_ids, np.int16)}
    arrays.update({f"region_{k}": np.asarray(v, bool) for k, v in regions.items()})
    if code_names:
        names = [""] * (max(code_names) + 1)
        for code, name in code_names.items():
            names[code] = name
        arrays["code_names"] = np.asarray(names)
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
    max_fill: float = 2.0,
) -> dict[str, np.ndarray]:
    """Build the masks for a preprocessed cube and write `masks.npz` next to it.

    `continent_path` is the project's countries.geojson (recommended; see
    `masks_from_geojson`, which uses `max_fill`) or an integer continent raster (.nc, .zarr,
    .npy, .npz), for which the other arguments apply.
    """
    processed_dir = Path(processed_dir)
    meta = json.loads((processed_dir / "meta.json").read_text())
    lat, lon = np.asarray(meta["lat"]), np.asarray(meta["lon"])
    land = np.load(processed_dir / "land.npy")
    code_names = None
    if Path(continent_path).suffix.lower() in (".geojson", ".json"):
        regions, region_ids, info = masks_from_geojson(land, lat, lon, continent_path, max_fill)
        code_names = {code: name for name, code in CONTINENT_CODES.items()}
        print(f"land pixels: {info['land_pixels']:,d}, filled from a neighbour: "
              f"{info['land_filled_from_neighbour']:,d}, without continent: "
              f"{info['land_without_continent']:,d}")
    else:
        cont, c_lat, c_lon = load_continent_mask(continent_path, continent_variable)
        cont = align_to_grid(cont, c_lat, c_lon, lat, lon)
        regions, region_ids = build_region_masks(
            land, cont, lat, lon, africa_codes, north_america_codes, canada_path, canada_method
        )
    save_masks(processed_dir / "masks.npz", land, region_ids, regions, code_names)
    for name, m in regions.items():
        print(f"{name:>14s}: {int(m.sum()):>9,d} pixels")
    return regions