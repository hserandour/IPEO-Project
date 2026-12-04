"""Tests for binary wildfire metrics.

Expected project API:
    wildfire.metrics.compute_metrics(y_true, y_score, mask=None, threshold=0.5)

Expected result keys: auprc, f1, iou. Scores may be probabilities; threshold
is applied only for the threshold-based metrics.
"""
import numpy as np
import pytest

from wildfire.metrics import compute_metrics


def test_perfect_predictions_have_perfect_threshold_metrics():
    y_true = np.array([0, 1, 1, 0, 1], dtype=np.uint8)
    y_score = np.array([0.1, 0.9, 0.8, 0.2, 0.95])

    result = compute_metrics(y_true, y_score, threshold=0.5)

    assert result["f1"] == pytest.approx(1.0)
    assert result["iou"] == pytest.approx(1.0)
    assert result["auprc"] == pytest.approx(1.0)


def test_mask_excludes_invalid_pixels_from_metrics():
    y_true = np.array([0, 1, 1, 0])
    y_score = np.array([0.1, 0.9, 0.1, 0.9])
    valid = np.array([True, True, False, False])

    result = compute_metrics(y_true, y_score, mask=valid, threshold=0.5)

    assert result["f1"] == pytest.approx(1.0)
    assert result["iou"] == pytest.approx(1.0)


def test_threshold_changes_binary_metrics():
    y_true = np.array([0, 1, 1, 0])
    y_score = np.array([0.4, 0.6, 0.8, 0.7])

    low = compute_metrics(y_true, y_score, threshold=0.5)
    high = compute_metrics(y_true, y_score, threshold=0.75)

    assert low["f1"] != high["f1"]
    assert low["iou"] != high["iou"]


def test_metric_inputs_must_have_matching_shapes():
    with pytest.raises(ValueError):
        compute_metrics(np.array([0, 1]), np.array([0.2, 0.8, 0.4]))
