"""Tests for the temporal label convention: predictors at t -> burned area at t + 1.

The datasets are built on a small in-memory stand-in for WildfireData in which every
value encodes its time step, so an off-by-one error shows up directly in the samples.
"""
import types

import numpy as np
import pytest
import torch

from wildfire.data.dataset import CropDataset, FeatureBuilder, GridDataset
from wildfire.data.sampling import CropIndex
from wildfire.data.splits import valid_input_times

T, C, H, W = 6, 2, 4, 8


class IdentityNormalizer:
    def __call__(self, arr, idx):
        return arr


def make_data():
    """predictors[t, c] == 10 * t + c everywhere; burned[t] is fire in column t only."""
    predictors = (10 * np.arange(T)[:, None] + np.arange(C)[None, :]).astype(np.float32)
    predictors = np.broadcast_to(predictors[:, :, None, None], (T, C, H, W)).copy()
    burned = np.zeros((T, H, W), dtype=np.float32)
    for t in range(T):
        burned[t, :, t] = 1.0
    return types.SimpleNamespace(
        variables=["v0", "v1"],
        predictors=predictors,
        burned=burned,
        step_of_year=np.arange(T) % 3,
        steps_per_year=3,
        lat=np.linspace(-45, 45, H),
        lon=np.linspace(-180, 135, W),
        H=H,
        W=W,
        land=np.ones((H, W), dtype=bool),
    )


def features(data, **kwargs):
    kwargs.setdefault("add_season", False)
    return FeatureBuilder(data, IdentityNormalizer(), **kwargs)


def fire_column(y):
    """Index of the single burned column in a (h, w) target map."""
    cols = np.flatnonzero(np.asarray(y).any(axis=0))
    assert len(cols) == 1
    return int(cols[0])


def test_grid_dataset_pairs_predictors_at_t_with_burned_at_t_plus_one():
    data = make_data()
    t_idx = valid_input_times(np.zeros(T), [0])  # every step that has a next step
    ds = GridDataset(features(data), t_idx)

    assert len(ds) == T - 1
    for i in range(len(ds)):
        item = ds[i]
        t = item["t"]
        assert t == i
        assert item["x"].shape == (C, H, W)
        np.testing.assert_array_equal(item["x"][:, 0, 0].numpy(), [10 * t, 10 * t + 1])
        assert item["y"].shape == (H, W)
        assert fire_column(item["y"]) == t + 1
        assert item["mask"].dtype == torch.bool


def test_crop_dataset_uses_the_same_alignment_inside_the_window():
    data = make_data()
    crop = 4
    # Cell (0, 1) covers grid columns 4..7, where the targets of t=3 and t=4 burn.
    t = np.array([3, 4])
    index = CropIndex(
        t=t, gy=np.zeros(2, int), gx=np.ones(2, int),
        has_fire=np.ones(2, bool), region=np.zeros(2, int),
        crop=crop, grid=(H // crop, W // crop),
    )
    valid = np.zeros((H, W), dtype=bool)
    valid[:, 5:] = True
    ds = CropDataset(features(data), index, valid, jitter=False)

    for i, step in enumerate(t):
        item = ds[i]
        assert item["t"] == step
        assert item["x"].shape == (C, crop, crop)
        np.testing.assert_array_equal(item["x"][:, 0, 0].numpy(), [10 * step, 10 * step + 1])
        assert fire_column(item["y"]) + 4 == step + 1  # crop column -> grid column
        np.testing.assert_array_equal(item["mask"].numpy(), valid[:, 4:8])


def test_history_channels_are_earlier_steps():
    data = make_data()
    f = features(data, history=3)

    x = f(3)

    assert f.n_channels == 3 * C
    np.testing.assert_array_equal(x[:, 0, 0], [30, 31, 20, 21, 10, 11])
    assert f.channel_names[C:] == ["v0@t-1", "v1@t-1", "v0@t-2", "v1@t-2"]


def test_burned_input_is_the_current_step_not_the_target():
    data = make_data()
    f = features(data, use_burned_input=True)

    x = f(2)

    assert f.channel_names[-1] == "burned@t"
    assert fire_column(x[-1]) == 2  # burned[t]; burned[t + 1] would be leakage


def test_season_channels_use_the_target_step():
    data = make_data()
    f = features(data, add_season=True)

    x = f(1)

    angle = 2 * np.pi * data.step_of_year[2] / data.steps_per_year
    np.testing.assert_allclose(x[-2:, 0, 0], [np.sin(angle), np.cos(angle)], atol=1e-6)


@pytest.mark.parametrize("horizon", [1, 2])
def test_valid_input_times_leave_room_for_the_target(horizon):
    t_idx = valid_input_times(np.zeros(T), [0], horizon=horizon)

    np.testing.assert_array_equal(t_idx, np.arange(T - horizon))
