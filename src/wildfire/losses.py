"""Masked losses for dense, highly imbalanced burned-pixel prediction.

All losses take raw logits and ignore pixels where `mask` is False (ocean, NaN fill).

Shapes (B = batch):
    logits : (B, 1, H, W) or (B, H, W)
    target : same shape as logits, values in {0, 1}
    mask   : same shape, True = pixel counts (land); None = all pixels count
    weight : optional per-pixel weight, same shape (e.g. inverse region frequency)

Every loss is a weighted mean over valid pixels, so its scale does not depend on how many
pixels were masked out.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def suggest_pos_weight(fire_rate: float, power: float = 0.5) -> float:
    """Heuristic positive-class weight ((1 - r) / r) ** power.

    power=1 fully rebalances the classes (often too aggressive and hurts precision);
    power=0.5 is a common compromise. Tune on the validation year.
    """
    return float(((1.0 - fire_rate) / max(fire_rate, 1e-8)) ** power)


def _prepare(logits, target, mask, weight):
    """Cast to float32 and build the effective per-pixel weight w (0 where masked out)."""
    logits = logits.float()
    target = target.float().reshape(logits.shape)
    w = torch.ones_like(logits)
    if mask is not None:
        w = w * mask.reshape(logits.shape).float()
    if weight is not None:
        w = w * weight.reshape(logits.shape).float()
    return logits, target, w


def _wmean(values: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    denom = w.sum()
    if denom <= 0:  # nothing valid in this batch: zero loss that keeps the graph alive
        return values.sum() * 0.0
    return (values * w).sum() / denom


def masked_bce_with_logits(logits, target, mask=None, weight=None, pos_weight=None):
    """Binary cross-entropy; `pos_weight` > 1 up-weights fire pixels."""
    logits, target, w = _prepare(logits, target, mask, weight)
    pw = None if pos_weight is None else torch.as_tensor(pos_weight, device=logits.device)
    loss = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw, reduction="none")
    return _wmean(loss, w)


def masked_focal_loss(logits, target, mask=None, weight=None, gamma=2.0, alpha=0.25):
    """Focal loss (Lin et al., 2017). alpha weights fire pixels, (1 - alpha) the others."""
    logits, target, w = _prepare(logits, target, mask, weight)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * target + (1 - p) * (1 - target)
    alpha_t = alpha * target + (1 - alpha) * (1 - target)
    return _wmean(alpha_t * (1 - p_t) ** gamma * bce, w)


def masked_soft_dice(logits, target, mask=None, weight=None, smooth=1.0):
    """1 - soft Dice, computed over the whole batch (not per image), because most crops
    contain no fire and a per-image Dice would be undefined there."""
    logits, target, w = _prepare(logits, target, mask, weight)
    p = torch.sigmoid(logits)
    inter = (w * p * target).sum()
    denom = (w * p).sum() + (w * target).sum()
    return 1.0 - (2.0 * inter + smooth) / (denom + smooth)


def masked_soft_iou(logits, target, mask=None, weight=None, smooth=1.0):
    """1 - soft IoU (Jaccard), computed over the whole batch."""
    logits, target, w = _prepare(logits, target, mask, weight)
    p = torch.sigmoid(logits)
    inter = (w * p * target).sum()
    union = (w * p).sum() + (w * target).sum() - inter
    return 1.0 - (inter + smooth) / (union + smooth)


class WildfireLoss(nn.Module):
    """Pixel loss + overlap loss: `pixel_weight * (BCE | focal) + overlap_weight * (Dice | IoU)`.

    Args:
        pixel: "bce" or "focal".
        overlap: "dice", "iou" or None.
        pixel_weight / overlap_weight: mixing weights.
        pos_weight: BCE weight of fire pixels (see `suggest_pos_weight`). Ignored by focal.
        focal_gamma / focal_alpha: focal-loss parameters.
        smooth: smoothing term of Dice / IoU.
    """

    def __init__(
        self,
        pixel: str = "bce",
        overlap: str | None = "dice",
        pixel_weight: float = 1.0,
        overlap_weight: float = 1.0,
        pos_weight: float | None = None,
        focal_gamma: float = 2.0,
        focal_alpha: float = 0.25,
        smooth: float = 1.0,
    ):
        super().__init__()
        if pixel not in ("bce", "focal"):
            raise ValueError(f"pixel must be 'bce' or 'focal', got {pixel!r}")
        if overlap not in ("dice", "iou", None):
            raise ValueError(f"overlap must be 'dice', 'iou' or None, got {overlap!r}")
        self.pixel = pixel
        self.overlap = overlap
        self.pixel_weight = pixel_weight
        self.overlap_weight = overlap_weight
        self.pos_weight = pos_weight
        self.focal_gamma = focal_gamma
        self.focal_alpha = focal_alpha
        self.smooth = smooth

    def forward(self, logits, target, mask=None, weight=None) -> torch.Tensor:
        if self.pixel == "bce":
            loss = self.pixel_weight * masked_bce_with_logits(
                logits, target, mask, weight, self.pos_weight
            )
        else:
            loss = self.pixel_weight * masked_focal_loss(
                logits, target, mask, weight, self.focal_gamma, self.focal_alpha
            )
        if self.overlap == "dice":
            loss = loss + self.overlap_weight * masked_soft_dice(
                logits, target, mask, weight, self.smooth
            )
        elif self.overlap == "iou":
            loss = loss + self.overlap_weight * masked_soft_iou(
                logits, target, mask, weight, self.smooth
            )
        return loss


def build_loss(cfg: dict) -> WildfireLoss:
    """Build from the `loss` section of a YAML config."""
    return WildfireLoss(
        pixel=cfg.get("pixel", "bce"),
        overlap=cfg.get("overlap", "dice"),
        pixel_weight=cfg.get("pixel_weight", 1.0),
        overlap_weight=cfg.get("overlap_weight", 1.0),
        pos_weight=cfg.get("pos_weight"),
        focal_gamma=cfg.get("focal_gamma", 2.0),
        focal_alpha=cfg.get("focal_alpha", 0.25),
        smooth=cfg.get("smooth", 1.0),
    )