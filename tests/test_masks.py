"""Tests for geographical mask construction, persistence and loading."""
import numpy as np

from wildfire.data.masks import (
    build_region_masks,
    load_masks,
    save_masks,
)


def test_region_masks_are_boolean_and_intersected_with_land():
    lat = np.array([0.0, 1.0])
    lon = np.array([-100.0, 20.0, 30.0])
    land = np.array([[True, True, False], [True, True, True]])
    # Explicit codes avoid relying on centroid-based code inference in this unit test.
    continent = np.array([[2, 1, 0], [2, 1, 1]])

    # A supplied Canada mask is deterministic and avoids an external Natural Earth lookup.
    canada = np.array([[True, False, False], [True, False, False]])

    regions, region_ids = build_region_masks(
        land=land,
        continent=continent,
        lat=lat,
        lon=lon,
        africa_codes=[1],
        north_america_codes=[2],
        canada_path=None,
        canada_method="polygon",
    )

    assert set(regions) == {"global", "africa", "north_america", "canada"}
    for mask in regions.values():
        assert mask.dtype == np.bool_
        assert mask.shape == land.shape
        assert np.all(~mask | land)

    np.testing.assert_array_equal(regions["global"], land)
    np.testing.assert_array_equal(regions["africa"], (continent == 1) & land)
    np.testing.assert_array_equal(regions["north_america"], (continent == 2) & land)
    assert region_ids.dtype == np.int16
    assert np.all(region_ids[~land] == 0)


def test_save_and_load_masks_round_trip(tmp_path):
    land = np.array([[True, False], [True, True]])
    region_ids = np.array([[1, 0], [2, 2]], dtype=np.int16)
    regions = {
        "global": land.copy(),
        "africa": np.array([[True, False], [False, False]]),
        "north_america": np.array([[False, False], [True, True]]),
        "canada": np.array([[False, False], [True, False]]),
    }
    path = tmp_path / "masks.npz"

    save_masks(path, land, region_ids, regions)
    loaded_land, loaded_ids, loaded_regions = load_masks(path)

    np.testing.assert_array_equal(loaded_land, land)
    np.testing.assert_array_equal(loaded_ids, region_ids)
    assert set(loaded_regions) == set(regions)
    for name in regions:
        np.testing.assert_array_equal(loaded_regions[name], regions[name])


def test_canada_is_subset_of_north_america_and_land():
    lat = np.array([45.0, 55.0])
    lon = np.array([-100.0, -90.0])
    land = np.ones((2, 2), dtype=bool)
    continent = np.full((2, 2), 2, dtype=int)

    # Use an all-true polygon-independent Canada source by monkeypatching the
    # Canada mask function at the module boundary.
    import wildfire.data.masks as masks_module

    original = masks_module.canada_mask
    masks_module.canada_mask = lambda *args, **kwargs: np.array(
        [[True, False], [True, True]], dtype=bool
    )
    try:
        regions, _ = build_region_masks(
            land, continent, lat, lon,
            africa_codes=[1], north_america_codes=[2],
        )
    finally:
        masks_module.canada_mask = original

    assert np.all(~regions["canada"] | regions["north_america"])
    assert np.all(~regions["canada"] | land)
