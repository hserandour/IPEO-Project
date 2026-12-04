"""Persistence baseline: the burned map at t is the forecast for t + 1.

Fires last several steps and spread to neighbouring pixels, so this is a hard baseline
to beat for the pixels that are already burning. Two variants:

- radius = 0: hard 0/1 forecast (exactly the previous burned map).
- radius > 0: soft score = fraction of burned pixels in a (2*radius+1)^2 window around
  each pixel. It ranks pixels near a burning area higher, which also gives AUPRC a
  meaningful curve (a hard 0/1 map yields a single operating point).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter


class Persistence:
    """Forecast burned[t + 1] with burned[t].

    Args:
        radius: half-width in pixels of the spatial window for the soft variant.
            0 = no smoothing.
    """

    def __init__(self, radius: int = 0):
        self.radius = radius

    def fit(self, *args, **kwargs):
        """No parameters to learn; present so that all baselines share one interface."""
        return self

    def predict(
        self,
        burned: np.ndarray,
        t_idx: np.ndarray,
        land: np.ndarray | None = None,
    ) -> np.ndarray:
        """Forecast maps for the target time t + 1 of each input time t.

        Args:
            burned: (T, H, W) burned-area array.
            t_idx: input times t.
            land: optional (H, W) land mask; the forecast is 0 outside land.

        Returns:
            (len(t_idx), H, W) float32 array in [0, 1].
        """
        t_idx = np.asarray(t_idx)
        land_b = None if land is None else np.asarray(land, dtype=bool)
        out = np.empty((len(t_idx), *burned.shape[-2:]), dtype=np.float32)

        for i, t in enumerate(t_idx):
            prev = (np.asarray(burned[t]) > 0).astype(np.float32)
            if self.radius > 0:
                prev = uniform_filter(prev, size=2 * self.radius + 1, mode="nearest")
            if land_b is not None:
                prev = prev * land_b
            out[i] = prev
        return out