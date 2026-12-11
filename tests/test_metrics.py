"""Tests for the histogram-based metrics in wildfire.metrics (RegionalMetrics).

Scores are binned in logit space, so results are compared with exact numpy
computations to a small tolerance rather than bit-for-bit.
"""
import numpy as np
import pytest

from wildfire.metrics import RegionalMetrics, pr_curve, prob_to_index, probs_to_logits


def summarize(y_true, y_score, mask=None, threshold=0.5, regions=None):
    """Global metrics of one map of probabilities."""
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    regions = regions or {"global": np.ones(y_true.shape, dtype=bool)}
    acc = RegionalMetrics(regions, from_probs=True)
    acc.update(y_score, y_true, mask=mask)
    return acc.summary(threshold=threshold)


def exact_average_precision(y_true, y_score):
    """Step-wise average precision (scikit-learn definition), assuming no tied scores."""
    order = np.argsort(-y_score)
    hits = y_true[order].astype(bool)
    tp = np.cumsum(hits)
    precision = tp / np.arange(1, len(hits) + 1)
    return float(precision[hits].sum() / hits.sum())


def exact_scores(y_true, y_score, threshold):
    pred = y_score >= threshold
    t = y_true.astype(bool)
    tp, fp, fn = np.sum(pred & t), np.sum(pred & ~t), np.sum(~pred & t)
    return {"f1": 2 * tp / (2 * tp + fp + fn), "iou": tp / (tp + fp + fn)}


def test_perfect_predictions_have_perfect_metrics():
    out = summarize([0, 1, 1, 0, 1], [0.1, 0.9, 0.8, 0.2, 0.95])["global"]

    assert out["f1"] == pytest.approx(1.0)
    assert out["iou"] == pytest.approx(1.0)
    assert out["auprc"] == pytest.approx(1.0)
    assert out["auroc"] == pytest.approx(1.0)
    assert out["n_pixels"] == 5
    assert out["n_fire"] == 3


def test_mask_excludes_invalid_pixels():
    # The two masked pixels are both wrong; with them excluded the prediction is perfect.
    out = summarize(
        [0, 1, 1, 0],
        [0.1, 0.9, 0.1, 0.9],
        mask=np.array([True, True, False, False]),
    )["global"]

    assert out["n_pixels"] == 2
    assert out["f1"] == pytest.approx(1.0)
    assert out["iou"] == pytest.approx(1.0)


def test_regions_only_count_their_own_pixels():
    y_true = np.array([1, 0, 1, 0])
    y_score = np.array([0.9, 0.1, 0.1, 0.9])  # right on the first half, wrong on the second
    first = np.array([True, True, False, False])
    regions = {"global": np.ones(4, dtype=bool), "first": first, "second": ~first}

    out = summarize(y_true, y_score, regions=regions)

    assert out["first"]["f1"] == pytest.approx(1.0)
    assert out["second"]["f1"] == pytest.approx(0.0)
    assert out["global"]["f1"] == pytest.approx(0.5)
    assert out["global"]["n_pixels"] == 4


def test_region_without_fire_has_undefined_scores():
    y_true = np.array([1, 0, 0, 0])
    y_score = np.array([0.9, 0.1, 0.9, 0.1])
    first = np.array([True, True, False, False])
    regions = {"global": np.ones(4, dtype=bool), "first": first, "no_fire": ~first}

    out = summarize(y_true, y_score, regions=regions)["no_fire"]

    assert out["n_fire"] == 0
    for key in ("auprc", "recall", "f1", "iou"):
        assert np.isnan(out[key])
    assert out["precision"] == pytest.approx(0.0)  # it predicted fire where there was none


def test_threshold_changes_binary_metrics():
    y_true = [0, 1, 1, 0]
    y_score = [0.4, 0.6, 0.8, 0.7]

    low = summarize(y_true, y_score, threshold=0.5)["global"]   # TP 2, FP 1, FN 0
    high = summarize(y_true, y_score, threshold=0.75)["global"]  # TP 1, FP 0, FN 1

    assert low["f1"] == pytest.approx(0.8)
    assert low["iou"] == pytest.approx(2 / 3)
    assert high["f1"] == pytest.approx(2 / 3)
    assert high["iou"] == pytest.approx(0.5)
    # AUPRC does not depend on the threshold.
    assert low["auprc"] == pytest.approx(high["auprc"])


def test_histogram_metrics_match_exact_computation():
    rng = np.random.default_rng(0)
    n = 5000
    y_true = (rng.random(n) < 0.05).astype(np.uint8)  # rare positives, as for fire
    logits = -3.0 + 2.5 * y_true + rng.standard_normal(n)  # continuous: no tied scores
    y_score = 1.0 / (1.0 + np.exp(-logits))

    out = summarize(y_true, y_score, threshold=0.2)["global"]
    exact = exact_scores(y_true, y_score, 0.2)

    assert out["auprc"] == pytest.approx(exact_average_precision(y_true, y_score), abs=1e-3)
    assert out["f1"] == pytest.approx(exact["f1"], abs=1e-3)
    assert out["iou"] == pytest.approx(exact["iou"], abs=1e-3)


def test_logits_and_probabilities_give_the_same_result():
    y_true = np.array([0, 1, 1, 0, 1, 0])
    probs = np.array([0.2, 0.7, 0.4, 0.1, 0.9, 0.6])

    from_probs = summarize(y_true, probs)["global"]
    acc = RegionalMetrics({"global": np.ones(6, dtype=bool)})
    acc.update(probs_to_logits(probs), y_true)
    from_logits = acc.summary(threshold=0.5)["global"]

    for key in ("auprc", "auroc", "f1", "iou"):
        assert from_logits[key] == pytest.approx(from_probs[key])


def test_accumulating_groups_equals_one_update():
    rng = np.random.default_rng(1)
    y_true = (rng.random((3, 50)) < 0.2).astype(np.uint8)
    y_score = rng.random((3, 50))
    land = np.ones(50, dtype=bool)

    per_step = RegionalMetrics({"global": land}, from_probs=True)
    for t in range(3):
        per_step.update(y_score[t], y_true[t], group=t)
    pooled = RegionalMetrics({"global": np.ones(150, dtype=bool)}, from_probs=True)
    pooled.update(y_score.ravel(), y_true.ravel())

    np.testing.assert_array_equal(per_step.hist("global"), pooled.hist("global"))
    np.testing.assert_array_equal(
        per_step.hist("global", groups=[0, 2]),
        per_step.hist("global", groups=[0]) + per_step.hist("global", groups=[2]),
    )
    lo, hi = per_step.bootstrap("global", "auprc", n_boot=50)
    assert 0.0 <= lo <= hi <= 1.0


def test_chosen_threshold_separates_separable_data():
    acc = RegionalMetrics({"global": np.ones(6, dtype=bool)}, from_probs=True)
    acc.update(np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.8]), np.array([0, 0, 0, 1, 1, 1]))

    thr = acc.threshold("global")

    assert 0.3 < thr <= 0.6
    assert acc.summary(threshold=thr)["global"]["f1"] == pytest.approx(1.0)


def test_threshold_needs_fire_pixels():
    acc = RegionalMetrics({"global": np.ones(3, dtype=bool)}, from_probs=True)
    acc.update(np.array([0.1, 0.5, 0.9]), np.zeros(3))

    with pytest.raises(ValueError):
        acc.threshold("global")


def test_scores_must_match_the_region_size():
    acc = RegionalMetrics({"global": np.ones(2, dtype=bool)}, from_probs=True)

    with pytest.raises(ValueError):
        acc.update(np.array([0.2, 0.8, 0.4]), np.array([0, 1, 0]))


def test_pr_curve_matches_summary_at_the_same_threshold():
    rng = np.random.default_rng(0)
    y = rng.random(500) < 0.1
    p = np.clip(0.3 * y + rng.random(500) * 0.7, 0.01, 0.99)
    acc = RegionalMetrics({"global": np.ones(500, dtype=bool)}, from_probs=True)
    acc.update(p, y)
    curve = pr_curve(acc.hist("global"))
    out = acc.summary(threshold=0.4)["global"]
    k = prob_to_index(0.4)

    for stat in ("precision", "recall", "f1", "iou"):
        assert curve[stat][k] == pytest.approx(out[stat])
    assert curve["threshold"][k] == pytest.approx(0.4, abs=1e-3)
