"""Tests for the temporal and spatial split contracts in wildfire.data.splits."""
import numpy as np
import pytest

from wildfire.data.splits import (
    build_train_mask,
    count_fire,
    select_years,
    split_times,
    split_years,
    valid_input_times,
)

STEPS_PER_YEAR = 46
YEARS = np.repeat(np.arange(2002, 2020), STEPS_PER_YEAR)  # year of each time step


# --------------------------------------------------------------------------- time
def test_split_years_follow_the_default_splits():
    assert split_years("train") == list(range(2002, 2018))
    assert split_years("val") == [2018]
    assert split_years("test") == [2019]


def test_input_steps_of_different_splits_are_disjoint():
    times = {s: set(split_times(YEARS, s).tolist()) for s in ("train", "val", "test")}

    assert times["train"].isdisjoint(times["val"])
    assert times["train"].isdisjoint(times["test"])
    assert times["val"].isdisjoint(times["test"])


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_inputs_and_targets_stay_inside_their_split(split):
    allowed = split_years(split)
    t_idx = split_times(YEARS, split)

    assert len(t_idx) > 0
    assert np.all(np.isin(YEARS[t_idx], allowed))
    assert np.all(np.isin(YEARS[t_idx + 1], allowed))  # no target in another split


def test_step_before_a_split_boundary_is_dropped():
    last_train_step = np.flatnonzero(YEARS == 2017)[-1]  # its target is in 2018 (val)
    used = np.concatenate([split_times(YEARS, s) for s in ("train", "val", "test")])

    assert last_train_step not in used
    assert len(split_times(YEARS, "val")) == STEPS_PER_YEAR - 1


def test_valid_input_times_respect_unselected_years():
    years = np.array([2005] * 3 + [2006] * 3 + [2007] * 3)

    t_idx = valid_input_times(years, [2005, 2007])

    np.testing.assert_array_equal(t_idx, [0, 1, 6, 7])


def test_year_selection_strategies():
    candidates = list(range(2002, 2018))

    assert select_years(candidates, "all") == candidates
    assert select_years(candidates, "most_recent", k=3) == [2015, 2016, 2017]
    assert select_years(candidates, "explicit", explicit=[2010, 2004]) == [2004, 2010]
    scores = {y: -abs(y - 2009) for y in candidates}
    assert select_years(candidates, "top_score", k=3, scores=scores) == [2008, 2009, 2010]

    first = select_years(candidates, "random", k=5, seed=3)
    assert first == select_years(candidates, "random", k=5, seed=3)
    assert len(set(first)) == 5 and set(first) <= set(candidates)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"strategy": "random", "k": 0},
        {"strategy": "most_recent", "k": 99},
        {"strategy": "explicit", "explicit": [2030]},
        {"strategy": "top_score", "k": 2},
        {"strategy": "unknown", "k": 2},
    ],
)
def test_year_selection_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        select_years(range(2002, 2018), **kwargs)


# --------------------------------------------------------------------------- space
def make_world(h=64, w=96):
    """Land everywhere except a sea strip; Africa is a block of land."""
    land = np.ones((h, w), dtype=bool)
    land[:, :8] = False
    africa = np.zeros((h, w), dtype=bool)
    africa[20:40, 30:50] = True
    return land, {"global": land, "africa": africa & land}


def test_all_exclude_and_only_modes():
    land, regions = make_world()

    all_mask, _ = build_train_mask(land, regions, mode="all")
    excl, info = build_train_mask(land, regions, mode="exclude", region="africa")
    only, _ = build_train_mask(land, regions, mode="only", region="africa")

    np.testing.assert_array_equal(all_mask, land)
    np.testing.assert_array_equal(excl, land & ~regions["africa"])
    np.testing.assert_array_equal(only, regions["africa"])
    assert info["pixels_per_region"]["africa"] == 0


@pytest.mark.parametrize("patch", [1, 4, 16])
def test_random_removal_matches_the_region_size_within_one_patch(patch):
    land, regions = make_world()
    target = int(regions["africa"].sum())

    mask, info = build_train_mask(
        land, regions, mode="random_removal", region="africa", patch=patch, seed=7
    )
    removed = land & ~mask

    assert mask.shape == land.shape
    assert not np.any(mask & ~land)  # never trains on sea
    assert info["target_amount"] == target
    # Removal stops at the first patch reaching the target: at most one patch too many.
    assert target <= int(removed.sum()) < target + patch * patch
    assert info["train_pixels"] == int(mask.sum())


def test_random_removal_takes_whole_patches():
    land, regions = make_world()
    patch = 8

    mask, _ = build_train_mask(
        land, regions, mode="random_removal", region="africa", patch=patch, seed=1
    )

    removed = (land & ~mask).reshape(land.shape[0] // patch, patch, land.shape[1] // patch, patch)
    cell_land = land.reshape(removed.shape).sum(axis=(1, 3))
    cell_removed = removed.sum(axis=(1, 3))
    assert np.all((cell_removed == 0) | (cell_removed == cell_land))


def test_random_removal_is_reproducible_and_depends_on_seed():
    land, regions = make_world()
    args = dict(mode="random_removal", region="africa", patch=8)

    first, _ = build_train_mask(land, regions, seed=123, **args)
    second, _ = build_train_mask(land, regions, seed=123, **args)
    other, _ = build_train_mask(land, regions, seed=124, **args)

    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)


def test_random_removal_matched_on_fire():
    land, regions = make_world()
    rng = np.random.default_rng(0)
    burned = (rng.random((5, *land.shape)) < 0.1).astype(np.float32)
    fire = count_fire(burned, t_idx=[0, 1, 2, 3])
    target = int(fire[regions["africa"]].sum())

    mask, info = build_train_mask(
        land, regions, mode="random_removal", region="africa",
        match="fire", fire_counts=fire, patch=8, seed=0,
    )

    assert info["target_amount"] == target
    assert int(fire[land & ~mask].sum()) >= target
    assert 0.0 < info["fire_kept_fraction"] < 1.0


def test_fire_matching_needs_fire_counts():
    land, regions = make_world()

    with pytest.raises(ValueError):
        build_train_mask(land, regions, mode="random_removal", region="africa", match="fire")


def test_count_fire_counts_targets_of_the_input_steps():
    burned = np.zeros((4, 2, 2))
    burned[1, 0, 0] = 1
    burned[2, 0, 0] = 1
    burned[3, 1, 1] = 1

    counts = count_fire(burned, t_idx=[0, 1])  # targets burned[1], burned[2]

    np.testing.assert_array_equal(counts, [[2, 0], [0, 0]])
