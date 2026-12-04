"""Per-pixel LightGBM baseline.

Each land pixel is an independent sample: its predictors at time t (plus the step of the
year of the target as sin/cos) are mapped to "burned at t + 1". There is no spatial
context, so the gap to the U-Net shows what the spatial structure adds.

Fire pixels are very rare, so training uses all positives and a random subsample of
negatives. Subsampling shifts the predicted probabilities upward; `predict` can undo
that shift (`calibrate=True`). Ranking metrics such as AUPRC do not depend on it.

Conventions (same as the other baselines)
-----------------------------------------
X      : (T, C, H, W) predictors
burned : (T, H, W) burned area (> 0 means burned)
t_idx  : input times t; the target of t is burned[t + 1]
land   : (H, W) boolean land mask
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

STEPS_PER_YEAR = 46

DEFAULT_PARAMS = {
    "objective": "binary",
    "metric": "average_precision",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbosity": -1,
}


class PixelLGBM:
    """LightGBM classifier applied independently to every land pixel.

    Args:
        neg_per_pos: negatives kept per positive in each time step.
        min_neg_per_step: lower bound of negatives per step (steps with no fire still
            contribute some negatives).
        num_boost_round: maximum number of trees (early stopping if a validation set is given).
        add_season: add sin/cos of the target's step of the year as features.
        params: LightGBM parameters overriding DEFAULT_PARAMS.
        seed: seed for the negative subsampling and LightGBM.
    """

    def __init__(
        self,
        neg_per_pos: int = 20,
        min_neg_per_step: int = 500,
        num_boost_round: int = 500,
        add_season: bool = True,
        params: dict | None = None,
        steps_per_year: int = STEPS_PER_YEAR,
        seed: int = 0,
    ):
        self.neg_per_pos = neg_per_pos
        self.min_neg_per_step = min_neg_per_step
        self.num_boost_round = num_boost_round
        self.add_season = add_season
        self.steps_per_year = steps_per_year
        self.seed = seed
        self.params = {**DEFAULT_PARAMS, **(params or {}), "seed": seed}
        self.booster_: lgb.Booster | None = None
        self.neg_rate_: float = 1.0  # fraction of negatives kept in training

    # ------------------------------------------------------------------ features
    def _season_features(self, t: int, n: int) -> np.ndarray:
        angle = 2 * np.pi * ((t + 1) % self.steps_per_year) / self.steps_per_year
        return np.tile(np.array([np.sin(angle), np.cos(angle)], dtype=np.float32), (n, 1))

    def _features(self, X: np.ndarray, t: int, flat_idx: np.ndarray) -> np.ndarray:
        """Feature matrix (n_pixels, C [+ 2]) for the given flat pixel indices at time t."""
        xt = np.asarray(X[t])  # (C, H, W)
        feats = xt.reshape(xt.shape[0], -1)[:, flat_idx].T.astype(np.float32)
        if self.add_season:
            feats = np.concatenate([feats, self._season_features(t, len(flat_idx))], axis=1)
        return feats

    # ------------------------------------------------------------------ sampling
    def _build_dataset(
        self,
        X: np.ndarray,
        burned: np.ndarray,
        t_idx: np.ndarray,
        land: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, int, int]:
        """All positives + subsampled negatives. Also returns negatives kept / available."""
        land_flat = np.asarray(land, dtype=bool).ravel()
        feats, labels = [], []
        n_neg_kept = n_neg_total = 0

        for t in np.asarray(t_idx):
            pos_mask = (np.asarray(burned[t + 1]) > 0).ravel() & land_flat
            pos_idx = np.flatnonzero(pos_mask)
            neg_idx = np.flatnonzero(land_flat & ~pos_mask)

            n_keep = min(len(neg_idx), max(self.neg_per_pos * len(pos_idx), self.min_neg_per_step))
            neg_sel = rng.choice(neg_idx, size=n_keep, replace=False)
            n_neg_kept += n_keep
            n_neg_total += len(neg_idx)

            idx = np.concatenate([pos_idx, neg_sel])
            feats.append(self._features(X, t, idx))
            labels.append(np.concatenate([np.ones(len(pos_idx)), np.zeros(n_keep)]))

        return (
            np.concatenate(feats),
            np.concatenate(labels).astype(np.float32),
            n_neg_kept,
            n_neg_total,
        )

    # ------------------------------------------------------------------ fit / predict
    def fit(
        self,
        X: np.ndarray,
        burned: np.ndarray,
        t_idx: np.ndarray,
        land: np.ndarray,
        val_t_idx: np.ndarray | None = None,
    ):
        """Train on the input times t_idx; early-stop on val_t_idx if given (e.g. 2018)."""
        rng = np.random.default_rng(self.seed)
        Xtr, ytr, kept, total = self._build_dataset(X, burned, t_idx, land, rng)
        self.neg_rate_ = kept / max(total, 1)
        dtrain = lgb.Dataset(Xtr, label=ytr)

        callbacks, valid_sets = [], None
        if val_t_idx is not None:
            Xva, yva, _, _ = self._build_dataset(X, burned, val_t_idx, land, rng)
            valid_sets = [lgb.Dataset(Xva, label=yva, reference=dtrain)]
            callbacks.append(lgb.early_stopping(50, verbose=False))

        self.booster_ = lgb.train(
            self.params,
            dtrain,
            num_boost_round=self.num_boost_round,
            valid_sets=valid_sets,
            callbacks=callbacks,
        )
        return self

    def predict(
        self,
        X: np.ndarray,
        t_idx: np.ndarray,
        land: np.ndarray,
        calibrate: bool = True,
    ) -> np.ndarray:
        """Fire probability maps for the target time t + 1 of each input time t.

        Args:
            calibrate: undo the shift caused by negative subsampling so that the
                probabilities are comparable with the true fire rate. Only matters when
                a threshold or a probability (not just a ranking) is used.

        Returns:
            (len(t_idx), H, W) float32 array, 0 outside land.
        """
        if self.booster_ is None:
            raise RuntimeError("Call fit() or load() first.")
        land_flat = np.asarray(land, dtype=bool).ravel()
        land_idx = np.flatnonzero(land_flat)
        h, w = land.shape
        out = np.zeros((len(t_idx), h * w), dtype=np.float32)

        for i, t in enumerate(np.asarray(t_idx)):
            p = self.booster_.predict(
                self._features(X, t, land_idx),
                num_iteration=self.booster_.best_iteration or None,
            )
            if calibrate:
                p = p / (p + (1.0 - p) / self.neg_rate_)
            out[i, land_idx] = p
        return out.reshape(len(t_idx), h, w)

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        """Write the model to `path` and its settings to `path` + '.json'."""
        if self.booster_ is None:
            raise RuntimeError("Nothing to save.")
        path = Path(path)
        self.booster_.save_model(str(path), num_iteration=self.booster_.best_iteration or None)
        meta = {
            "neg_rate": self.neg_rate_,
            "add_season": self.add_season,
            "steps_per_year": self.steps_per_year,
        }
        Path(str(path) + ".json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, path: str | Path) -> "PixelLGBM":
        path = Path(path)
        meta = json.loads(Path(str(path) + ".json").read_text())
        model = cls(add_season=meta["add_season"], steps_per_year=meta["steps_per_year"])
        model.booster_ = lgb.Booster(model_file=str(path))
        model.neg_rate_ = meta["neg_rate"]
        return model

    def feature_importance(self, feature_names: list[str] | None = None) -> dict[str, float]:
        """Gain-based importance per feature (useful to compare with the U-Net inputs)."""
        if self.booster_ is None:
            raise RuntimeError("Call fit() or load() first.")
        gains = self.booster_.feature_importance(importance_type="gain")
        n_feat = len(gains)
        names = list(feature_names) if feature_names else [f"x{i}" for i in range(n_feat)]
        if self.add_season:
            names = names[: n_feat - 2] + ["season_sin", "season_cos"]
        return dict(zip(names, gains.tolist()))