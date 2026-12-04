"""Climatology baseline: per-pixel, per-step-of-year fire frequency.

For a target map at time t+1, the score of a pixel is the fraction of training years in
which that pixel burned at the same step of the year. SeasFire has 46 steps per year
(8-day resolution), so the step of year of a time index is `t % 46` when the time axis
starts on 1 January of the first year.

Conventions used by all baselines in this package
-------------------------------------------------
burned : (T, H, W) array, burned area per step (any value > 0 means burned)
t_idx  : integer indices of the *input* times t; the target of t is burned[t + 1]
land   : (H, W) boolean land mask (optional); predictions are 0 outside land
"""

from __future__ import annotations

import numpy as np

STEPS_PER_YEAR = 46


def step_of_year(t: np.ndarray | int, steps_per_year: int = STEPS_PER_YEAR) -> np.ndarray:
    """Step of the year (0..steps_per_year-1) of time index/indices t."""
    return np.asarray(t) % steps_per_year


class Climatology:
    """Per-pixel, per-step-of-year burn frequency estimated on the training years.

    Args:
        steps_per_year: number of time steps per year (46 for 8-day data).
        smooth_steps: half-width (in steps) of a circular moving average along the
            step-of-year axis. 0 = raw frequencies. A small value (1-2) reduces noise
            because only ~16 training years contribute to each step.
    """

    def __init__(self, steps_per_year: int = STEPS_PER_YEAR, smooth_steps: int = 0):
        self.steps_per_year = steps_per_year
        self.smooth_steps = smooth_steps
        self.freq_: np.ndarray | None = None  # (steps_per_year, H, W)

    def fit(self, burned: np.ndarray, t_idx: np.ndarray, land: np.ndarray | None = None):
        """Estimate frequencies from the training targets.

        Args:
            burned: (T, H, W) burned-area array.
            t_idx: input times t of the training samples. The targets burned[t + 1]
                are what is counted, so a training year never needs data after it.
            land: optional (H, W) land mask; frequencies are set to 0 outside land.
        """
        t_idx = np.asarray(t_idx)
        S = self.steps_per_year
        h, w = burned.shape[-2:]
        sums = np.zeros((S, h, w), dtype=np.float32)
        counts = np.zeros(S, dtype=np.int64)

        for t in t_idx:
            target = t + 1
            s = int(step_of_year(target, S))
            sums[s] += np.asarray(burned[target]) > 0
            counts[s] += 1

        if np.any(counts == 0):
            missing = np.flatnonzero(counts == 0).tolist()
            raise ValueError(f"No training sample for steps of year {missing}.")

        freq = sums / counts[:, None, None]

        if self.smooth_steps > 0:
            k = self.smooth_steps
            freq = sum(np.roll(freq, shift, axis=0) for shift in range(-k, k + 1)) / (2 * k + 1)

        if land is not None:
            freq = freq * np.asarray(land, dtype=bool)[None]
        self.freq_ = freq.astype(np.float32)
        return self

    def predict(self, t_idx: np.ndarray) -> np.ndarray:
        """Fire probability map for the target time t + 1 of each input time t.

        Returns:
            (len(t_idx), H, W) float32 array.
        """
        if self.freq_ is None:
            raise RuntimeError("Call fit() first.")
        steps = step_of_year(np.asarray(t_idx) + 1, self.steps_per_year)
        return self.freq_[steps]