"""Memory-efficient metrics for rare-event pixel classification, global and per region.

A global test year has ~46 steps x 6.5 M pixels, too many to keep every score in memory
for an exact precision-recall curve. Instead, scores are accumulated into histograms
(fire / no-fire counts per score bin) from which AUPRC, AUROC, the best threshold, and
precision / recall / F1 / IoU at a threshold are computed. Bins are uniform in logit space
over [-15, 15] (20 000 bins by default, 0.0015 logit units wide), which resolves the very
small probabilities typical of rare fires. Results agree with scikit-learn to ~1e-3.

Counts are also kept per `group` (the time step), so confidence intervals can be obtained
with a block bootstrap over time.

Usage
-----
    acc = RegionalMetrics({"global": land, "africa": land & africa, ...})
    for t in test_steps:
        acc.update(logits_t, target_t, mask=land, group=t)
    thr = val_acc.threshold("global")                  # chosen on validation only
    acc.summary(threshold=thr)                         # AUPRC, F1, IoU, ... per region
    acc.bootstrap("canada", "auprc", block_size=4)     # 95 % CI
"""

from __future__ import annotations

import numpy as np
import torch

LOGIT_LO = -15.0
LOGIT_HI = 15.0
DEFAULT_BINS = 20_000
STATS = ("auprc", "auroc", "precision", "recall", "f1", "iou")


# --------------------------------------------------------------------------- conversions
def probs_to_logits(p, eps: float = 1e-7) -> torch.Tensor:
    p = torch.as_tensor(p).float().clamp(eps, 1.0 - eps)
    return torch.log(p) - torch.log1p(-p)


def _bin_step(n_bins: int) -> float:
    return (LOGIT_HI - LOGIT_LO) / n_bins


def index_to_prob(k: int, n_bins: int = DEFAULT_BINS) -> float:
    """Probability at the lower edge of bin k (a pixel is predicted fire if its bin >= k)."""
    return float(1.0 / (1.0 + np.exp(-(LOGIT_LO + k * _bin_step(n_bins)))))


def prob_to_index(p: float, n_bins: int = DEFAULT_BINS) -> int:
    p = float(np.clip(p, 1e-12, 1 - 1e-12))
    logit = np.log(p) - np.log1p(-p)
    k = int(np.floor((logit - LOGIT_LO) / _bin_step(n_bins) + 1e-6))
    return int(np.clip(k, 0, n_bins - 1))


# --------------------------------------------------------------------------- hist -> metrics
def _tails(hist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """TP[k], FP[k] = fire / no-fire pixels with bin >= k (i.e. predicted fire at threshold k)."""
    tp = hist[1][::-1].cumsum()[::-1].astype(np.float64)
    fp = hist[0][::-1].cumsum()[::-1].astype(np.float64)
    return tp, fp


def auprc(hist: np.ndarray) -> float:
    """Average precision (area under the PR curve, step-wise like scikit-learn)."""
    tp, fp = _tails(hist)
    n_pos = tp[0]
    if n_pos == 0:
        return float("nan")
    pred = tp + fp
    prec = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    rec = tp / n_pos
    prec, rec = prec[::-1], rec[::-1]  # increasing recall
    return float(np.sum(np.diff(rec, prepend=0.0) * prec))


def auroc(hist: np.ndarray) -> float:
    tp, fp = _tails(hist)
    n_pos, n_neg = tp[0], fp[0]
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    tpr = np.concatenate([[0.0], (tp / n_pos)[::-1]])
    fpr = np.concatenate([[0.0], (fp / n_neg)[::-1]])
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))


def scores_at(hist: np.ndarray, k: int) -> dict[str, float]:
    """Precision, recall, F1 and IoU of the fire class when predicting fire for bins >= k.

    Without any fire pixel recall, F1 and IoU are undefined: NaN (like AUPRC), so a region
    with no fire is left out of seed means instead of counting as a score of 0.
    """
    tp, fp = _tails(hist)
    tp_k, fp_k = tp[k], fp[k]
    fn_k = tp[0] - tp_k
    if tp[0] == 0:
        nan = float("nan")
        return {"precision": 0.0 if fp_k > 0 else nan, "recall": nan, "f1": nan, "iou": nan}
    safe = lambda a, b: float(a / b) if b > 0 else 0.0  # noqa: E731
    return {
        "precision": safe(tp_k, tp_k + fp_k),
        "recall": safe(tp_k, tp[0]),
        "f1": safe(2 * tp_k, 2 * tp_k + fp_k + fn_k),
        "iou": safe(tp_k, tp_k + fp_k + fn_k),
    }


def best_index(hist: np.ndarray, criterion: str = "f1") -> int | None:
    """Bin index maximising F1 (or IoU). Among equal scores the highest threshold wins."""
    tp, fp = _tails(hist)
    n_pos = tp[0]
    if n_pos == 0:
        return None
    fn = n_pos - tp
    if criterion == "f1":
        denom = 2 * tp + fp + fn
        score = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    elif criterion == "iou":
        denom = tp + fp + fn
        score = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)
    else:
        raise ValueError("criterion must be 'f1' or 'iou'")
    best = score.max()
    return int(np.flatnonzero(score >= best - 1e-12)[-1])


def pr_curve(hist: np.ndarray) -> dict[str, np.ndarray]:
    """Precision, recall, F1 and IoU at every bin threshold, for plotting curves.

    Entry k predicts fire for bins >= k; `threshold[k]` is the matching probability.
    Precision is NaN where nothing is predicted as fire.
    """
    tp, fp = _tails(hist)
    n_pos, n_bins = tp[0], hist.shape[1]
    fn = n_pos - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        recall = tp / n_pos if n_pos else np.full_like(tp, np.nan)
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        iou = np.where(tp + fp + fn > 0, tp / (tp + fp + fn), 0.0)
    threshold = 1.0 / (1.0 + np.exp(-(LOGIT_LO + np.arange(n_bins) * _bin_step(n_bins))))
    return {"threshold": threshold, "precision": precision, "recall": recall, "f1": f1, "iou": iou}


def stat_from_hist(hist: np.ndarray, stat: str, k: int | None = None) -> float:
    if stat == "auprc":
        return auprc(hist)
    if stat == "auroc":
        return auroc(hist)
    if stat in ("precision", "recall", "f1", "iou"):
        if k is None:
            raise ValueError(f"'{stat}' needs a threshold")
        return scores_at(hist, k)[stat]
    raise ValueError(f"Unknown stat {stat!r}; choose from {STATS}")


# --------------------------------------------------------------------------- accumulator
class RegionalMetrics:
    """Histogram accumulator for several regions at once.

    Args:
        regions: name -> (H, W) boolean mask. Include land in each mask (e.g.
            {"global": land, "africa": land & africa_mask}); an extra per-sample `mask`
            passed to `update` is applied on top.
        n_bins: number of logit bins.
        device: where the binning is done (a GPU speeds up full-grid evaluation).
        from_probs: scores passed to `update` are probabilities (baselines) instead of logits.
    """

    def __init__(self, regions: dict, n_bins: int = DEFAULT_BINS, device="cpu", from_probs=False):
        self.n_bins = n_bins
        self.device = torch.device(device)
        self.from_probs = from_probs
        self.regions = {
            name: torch.as_tensor(m, dtype=torch.bool, device=self.device).reshape(-1)
            for name, m in regions.items()
        }
        self._groups: dict[str, dict[int, np.ndarray]] = {name: {} for name in self.regions}

    # -- accumulation ------------------------------------------------------------------
    @torch.no_grad()
    def update(self, scores, target, mask=None, group: int = 0) -> None:
        """Add one map. scores/target/mask have H*W elements (any leading singleton dims)."""
        scores = torch.as_tensor(scores).to(self.device).float().reshape(-1)
        target = torch.as_tensor(target).to(self.device).reshape(-1) > 0.5
        base = None if mask is None else torch.as_tensor(mask).to(self.device).reshape(-1).bool()
        if scores.numel() != next(iter(self.regions.values())).numel():
            raise ValueError("scores do not match the region mask size (H*W)")
        if self.from_probs:
            scores = probs_to_logits(scores)

        idx = ((scores.clamp(LOGIT_LO, LOGIT_HI) - LOGIT_LO) / (LOGIT_HI - LOGIT_LO) * self.n_bins)
        idx = idx.floor().long().clamp_(0, self.n_bins - 1)

        for name, region in self.regions.items():
            sel = region if base is None else (region & base)
            neg = torch.bincount(idx[sel & ~target], minlength=self.n_bins)
            pos = torch.bincount(idx[sel & target], minlength=self.n_bins)
            h = torch.stack([neg, pos]).cpu().numpy().astype(np.int64)
            prev = self._groups[name].get(group)
            self._groups[name][group] = h if prev is None else prev + h

    # -- access -------------------------------------------------------------------------
    def hist(self, region: str, groups=None) -> np.ndarray:
        data = self._groups[region]
        keys = list(data) if groups is None else list(groups)
        if not keys:
            return np.zeros((2, self.n_bins), dtype=np.int64)
        return np.sum([data[g] for g in keys], axis=0)

    def threshold(self, region: str = "global", criterion: str = "f1") -> float:
        """Probability threshold maximising F1 (or IoU) on the data accumulated so far.
        Call it on the validation set only and reuse the value on the test set."""
        k = best_index(self.hist(region), criterion)
        if k is None:
            raise ValueError(f"Region {region!r} has no fire pixels; cannot choose a threshold")
        return index_to_prob(k, self.n_bins)

    # -- reporting ----------------------------------------------------------------------
    def summary(self, threshold: float | dict | None = None) -> dict[str, dict]:
        """Metrics per region.

        Args:
            threshold: probability threshold for precision / recall / F1 / IoU. A float is
                used for every region, a dict gives one per region. None = only the
                threshold-free metrics (AUPRC, AUROC).
        """
        out = {}
        for name in self.regions:
            h = self.hist(name)
            n_pos, n_neg = int(h[1].sum()), int(h[0].sum())
            n = n_pos + n_neg
            base_rate = n_pos / n if n else float("nan")
            ap = auprc(h)
            row = {
                "n_pixels": n,
                "n_fire": n_pos,
                "base_rate": base_rate,
                "auprc": ap,
                "auprc_lift": ap / base_rate if n_pos else float("nan"),
                "auroc": auroc(h),
            }
            thr = threshold.get(name) if isinstance(threshold, dict) else threshold
            if thr is not None:
                row["threshold"] = float(thr)
                row.update(scores_at(h, prob_to_index(thr, self.n_bins)))
            out[name] = row
        return out

    def bootstrap(
        self,
        region: str,
        stat: str = "auprc",
        threshold: float | None = None,
        n_boot: int = 200,
        block_size: int = 1,
        alpha: float = 0.05,
        seed: int = 0,
    ) -> tuple[float, float]:
        """Percentile CI of a statistic from a block bootstrap over time steps.

        Consecutive groups (sorted by group id) are merged into blocks of `block_size`
        steps, then blocks are resampled with replacement. Use block_size > 1 (e.g. 4-6)
        because fire activity is autocorrelated in time.
        """
        data = self._groups[region]
        keys = sorted(data)
        if not keys:
            return float("nan"), float("nan")
        blocks = np.stack(
            [np.sum([data[g] for g in keys[i : i + block_size]], axis=0)
             for i in range(0, len(keys), block_size)]
        )
        k = prob_to_index(threshold, self.n_bins) if threshold is not None else None
        rng = np.random.default_rng(seed)
        vals = []
        for _ in range(n_boot):
            pick = rng.integers(0, len(blocks), size=len(blocks))
            v = stat_from_hist(blocks[pick].sum(axis=0), stat, k)
            if not np.isnan(v):
                vals.append(v)
        if not vals:
            return float("nan"), float("nan")
        return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))
    