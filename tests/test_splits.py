"""Tests for spatial and temporal data-split contracts.

Expected project API:
    wildfire.data.splits.make_temporal_split(years, ...)
    wildfire.data.splits.make_spatial_split(region_ids, ...)

The exact keyword arguments depend on your split implementation. These tests
assume temporal splitting returns train/val/test year collections, and spatial
splitting returns retained and removed pixel masks (or equivalent arrays).
Rename imports/keys to match the functions in your splits.py.
"""
import numpy as np

from wildfire.data.splits import make_spatial_split, make_temporal_split


def test_temporal_split_has_no_year_leakage():
    years = np.arange(2001, 2021)

    split = make_temporal_split(
        years,
        train_years=range(2001, 2015),
        val_years=range(2015, 2018),
        test_years=range(2018, 2021),
    )

    train = set(split["train"])
    val = set(split["val"])
    test = set(split["test"])

    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)
    assert train | val | test == set(years)


def test_spatial_random_removal_matches_requested_pixel_count():
    region_ids = np.array(
        [[1, 1, 2, 2], [1, 2, 2, 3], [3, 3, 1, 2]],
        dtype=np.int16,
    )
    africa_mask = region_ids == 1

    split = make_spatial_split(
        region_ids,
        strategy="random_removal",
        reference_mask=africa_mask,
        seed=7,
    )

    retained = np.asarray(split["retained_mask"], dtype=bool)
    removed = np.asarray(split["removed_mask"], dtype=bool)

    assert retained.shape == region_ids.shape
    assert removed.shape == region_ids.shape
    assert not np.any(retained & removed)
    assert np.array_equal(retained | removed, region_ids != 0)
    assert int(removed.sum()) == int(africa_mask.sum())


def test_spatial_split_is_reproducible_with_fixed_seed():
    region_ids = np.tile(np.array([1, 2, 3, 4]), (5, 1))

    first = make_spatial_split(
        region_ids, strategy="random_removal", n_remove=4, seed=123
    )
    second = make_spatial_split(
        region_ids, strategy="random_removal", n_remove=4, seed=123
    )

    np.testing.assert_array_equal(
        first["removed_mask"], second["removed_mask"]
    )
