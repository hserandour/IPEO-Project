"""Tests for the temporal label convention: predictors at t -> burned area at t+1.

Expected project API:
    wildfire.data.dataset.align_labels_to_next_timestep(predictors, burned_area)

The helper should return (X_aligned, y_aligned), dropping the final predictor
time step and the first target time step as needed so X[t] is paired with y[t+1].
Adjust only the import/function name if your implementation uses another API.
"""
import numpy as np

from wildfire.data.dataset import align_labels_to_next_timestep


def test_predictors_at_t_are_paired_with_burned_area_at_t_plus_one():
    # Each time slice contains its own index, making an off-by-one error visible.
    predictors = np.arange(5).reshape(5, 1, 1, 1)
    burned_area = (100 + np.arange(5)).reshape(5, 1, 1)

    x, y = align_labels_to_next_timestep(predictors, burned_area)

    assert x.shape[0] == 4
    assert y.shape[0] == 4
    np.testing.assert_array_equal(x[:, 0, 0, 0], [0, 1, 2, 3])
    np.testing.assert_array_equal(y[:, 0, 0], [101, 102, 103, 104])


def test_alignment_preserves_spatial_dimensions():
    predictors = np.zeros((6, 3, 4, 2), dtype=np.float32)
    burned_area = np.zeros((6, 3, 4), dtype=np.float32)

    x, y = align_labels_to_next_timestep(predictors, burned_area)

    assert x.shape == (5, 3, 4, 2)
    assert y.shape == (5, 3, 4)


def test_alignment_rejects_incompatible_time_lengths():
    predictors = np.zeros((5, 2, 2, 1))
    burned_area = np.zeros((3, 2, 2))

    try:
        align_labels_to_next_timestep(predictors, burned_area)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for incompatible time dimensions")
