"""PyTorch datasets built on the processed cube.

    data = WildfireData("data/processed")
    out  = build_datasets("data/processed", cfg)       # see the config below

`out` holds everything `train()` and `evaluate_model()` need:
    out["train"]            CropDataset: random crops, sample = {x, y, mask, weight?, t}
    out["sample_weights"]   per-sample probabilities for make_train_loader(sample_weights=...)
    out["val"], out["test"] GridDataset: one full-grid time step per item (+ "t")
    out["regions"]          {"global", "africa", "north_america", "canada"} masks for evaluation
    out["n_channels"]       number of input channels (use as UNet in_channels)
    out["info"]             what was selected (years, pixels kept, fire share, ...)

Alignment: the input for index t is built from predictors at t (and earlier steps when
history > 1); the target is burned[t + 1]. Burned area is NOT an input unless
`use_burned_input` is set.

Config (all keys optional)
--------------------------
crop: 32                  # crop size in pixels (32 deg on the 1 deg 180 x 360 grid)
jitter: true              # random shift of the crop inside its cell
augment: false            # random flips (leave off if add_latlon is true)
features:
  variables: null         # subset of predictors, null = all
  history: 1              # 1 = only step t; 3 = also t-1 and t-2
  history_variables: null # variables that get lagged copies, null = all
  add_season: true        # sin/cos of the step of year of the target
  add_latlon: false       # sin/cos of latitude and longitude
  use_burned_input: false # add burned[t] as a channel
stats: train_all          # normalisation stats: "train_all" (2002-2017) or "train_selected"
train:
  years: {strategy: all|most_recent|random|explicit|top_score, k: 3, seed: 0,
          explicit: [..], scores: {year: score}}
  spatial: {mode: all|exclude|only|random_removal, region: africa,
            match: pixels|fire, patch: 16, seed: 0}
  sampling: {fire_fraction: 0.5, region_balanced: false, region_quota: null}
  loss_weights: {factors: {africa: 0.5}}  or  {inverse_frequency: true, power: 0.5}
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info

from wildfire.data.masks import load_masks
from wildfire.data.preprocessing import Normalizer, load_time_stats
from wildfire.data.sampling import (
    CropIndex,
    build_crop_index,
    inverse_frequency_weight_map,
    loss_weight_map,
    make_sample_weights,
)
from wildfire.data.splits import (
    DEFAULT_SPLITS,
    build_train_mask,
    count_fire,
    select_years,
    split_times,
    split_years,
    valid_input_times,
)


class WildfireData:
    """Memory-mapped access to a processed cube (see `preprocess_cube`)."""

    def __init__(self, processed_dir):
        d = Path(processed_dir)
        self.dir = d
        meta = json.loads((d / "meta.json").read_text())
        self.variables: list[str] = meta["variables"]
        self.years = np.asarray(meta["years"])
        self.step_of_year = np.asarray(meta["step_of_year"])
        self.steps_per_year = int(self.step_of_year.max()) + 1
        self.lat = np.asarray(meta["lat"])
        self.lon = np.asarray(meta["lon"])
        self.predictors = np.load(d / "predictors.npy", mmap_mode="r")  # (T, C, H, W)
        self.burned = np.load(d / "burned.npy", mmap_mode="r")          # (T, H, W)
        self.time_stats = load_time_stats(d)
        self.T, _, self.H, self.W = self.predictors.shape
        if (d / "masks.npz").exists():
            self.land, self.region_ids, self.regions = load_masks(d / "masks.npz")
        else:  # no continent masks built yet: global evaluation only
            self.land = np.load(d / "land.npy")
            self.region_ids = np.zeros(self.land.shape, dtype=np.int16)
            self.regions = {"global": self.land}

    def normalizer(self, t_idx) -> Normalizer:
        """Standardisation statistics from the given time steps only."""
        return Normalizer.from_time_stats(self.time_stats, t_idx, self.variables)


class FeatureBuilder:
    """Assembles the input channels for a time step and a spatial window.

    The same instance (hence the same channels and normalisation) is used for training
    crops and for full-grid evaluation.
    """

    def __init__(
        self,
        data: WildfireData,
        normalizer: Normalizer,
        variables=None,
        history: int = 1,
        history_variables=None,
        add_season: bool = True,
        add_latlon: bool = False,
        use_burned_input: bool = False,
    ):
        names = data.variables
        self.data, self.norm = data, normalizer
        self.var_idx = np.array([names.index(v) for v in (variables or names)])
        hv = history_variables if history_variables is not None else [names[i] for i in self.var_idx]
        self.hist_idx = np.array([names.index(v) for v in hv], dtype=int)
        self.history = history
        self.add_season, self.add_latlon, self.use_burned_input = add_season, add_latlon, use_burned_input

        self.channel_names = [names[i] for i in self.var_idx]
        self.channel_names += [f"{names[i]}@t-{lag}" for lag in range(1, history) for i in self.hist_idx]
        if add_season:
            self.channel_names += ["season_sin", "season_cos"]
        if add_latlon:
            self.channel_names += ["lat_sin", "lat_cos", "lon_sin", "lon_cos"]
            la, lo = np.deg2rad(data.lat)[:, None], np.deg2rad(data.lon)[None, :]
            ones = np.ones((data.H, data.W), dtype=np.float32)
            self._latlon = np.stack([np.sin(la) * ones, np.cos(la) * ones,
                                     np.sin(lo) * ones, np.cos(lo) * ones]).astype(np.float32)
        if use_burned_input:
            self.channel_names.append("burned@t")

    @property
    def n_channels(self) -> int:
        return len(self.channel_names)

    def _predictors(self, t: int, idx: np.ndarray, win) -> np.ndarray:
        arr = np.asarray(self.data.predictors[t, :, win[0], win[1]])[idx].astype(np.float32)
        return self.norm(arr, idx)

    def __call__(self, t: int, win=(slice(None), slice(None))) -> np.ndarray:
        """(C, h, w) float32 input for forecasting burned[t + 1] from step t."""
        parts = [self._predictors(t, self.var_idx, win)]
        for lag in range(1, self.history):
            parts.append(self._predictors(max(t - lag, 0), self.hist_idx, win))
        h, w = parts[0].shape[-2:]
        if self.add_season:
            angle = 2 * np.pi * self.data.step_of_year[t + 1] / self.data.steps_per_year
            parts.append(np.broadcast_to(np.array([np.sin(angle), np.cos(angle)], np.float32)[:, None, None], (2, h, w)))
        if self.add_latlon:
            parts.append(self._latlon[:, win[0], win[1]])
        if self.use_burned_input:
            parts.append((np.asarray(self.data.burned[t, win[0], win[1]]) > 0).astype(np.float32)[None])
        return np.concatenate(parts, axis=0)


class CropDataset(Dataset):
    """Random training crops. Item i is entry i of the CropIndex (time step + cell).

    Returns {"x": (C,c,c), "y": (c,c), "mask": (c,c) bool, "weight": (c,c)?, "t": int}.
    `mask` is land AND the spatial training mask, so excluded regions do not enter the loss.
    """

    def __init__(
        self,
        features: FeatureBuilder,
        index: CropIndex,
        valid: np.ndarray,
        loss_weights: np.ndarray | None = None,
        jitter: bool = True,
        augment: bool = False,
        seed: int = 0,
    ):
        self.f, self.index, self.valid = features, index, np.asarray(valid, bool)
        self.loss_weights, self.jitter, self.augment, self.seed = loss_weights, jitter, augment, seed
        self.crop = index.crop
        if min(features.data.H, features.data.W) < self.crop:
            raise ValueError(f"crop={self.crop} larger than the grid {features.data.H}x{features.data.W}")
        self._rng = None

    def __len__(self) -> int:
        return len(self.index)

    def _get_rng(self):
        if self._rng is None:
            info = get_worker_info()
            self._rng = np.random.default_rng([self.seed, info.id if info else 0, torch.initial_seed() % 2**31])
        return self._rng

    def __getitem__(self, i: int) -> dict:
        rng, c = self._get_rng(), self.crop
        t, gy, gx = int(self.index.t[i]), int(self.index.gy[i]), int(self.index.gx[i])
        y0, x0 = gy * c, gx * c
        if self.jitter:
            y0 += int(rng.integers(-c // 2, c // 2 + 1))
            x0 += int(rng.integers(-c // 2, c // 2 + 1))
        y0 = int(np.clip(y0, 0, self.f.data.H - c))
        x0 = int(np.clip(x0, 0, self.f.data.W - c))
        win = (slice(y0, y0 + c), slice(x0, x0 + c))

        x = self.f(t, win)
        y = (np.asarray(self.f.data.burned[t + 1, win[0], win[1]]) > 0).astype(np.float32)
        mask = self.valid[win]
        arrays = {"x": x, "y": y, "mask": mask}
        if self.loss_weights is not None:
            arrays["weight"] = self.loss_weights[win]
        if self.augment:
            for axis_flag, axis in ((rng.random() < 0.5, -1), (rng.random() < 0.5, -2)):
                if axis_flag:
                    arrays = {k: np.flip(v, axis=axis) for k, v in arrays.items()}
        out = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in arrays.items()}
        out["t"] = t
        return out


class GridDataset(Dataset):
    """One full-grid time step per item, for validation / test (use batch_size=1).

    Returns {"x": (C,H,W), "y": (H,W), "mask": (H,W) bool land, "t": int}.
    """

    def __init__(self, features: FeatureBuilder, t_idx):
        self.f, self.t_idx = features, np.asarray(t_idx)

    def __len__(self) -> int:
        return len(self.t_idx)

    def __getitem__(self, i: int) -> dict:
        t = int(self.t_idx[i])
        d = self.f.data
        return {
            "x": torch.from_numpy(self.f(t)),
            "y": torch.from_numpy((np.asarray(d.burned[t + 1]) > 0).astype(np.float32)),
            "mask": torch.from_numpy(d.land.copy()),
            "t": t,
        }


def build_datasets(processed_dir, cfg: dict | None = None) -> dict:
    """Build train / val / test datasets from a config dict (see the module docstring)."""
    cfg = cfg or {}
    data = WildfireData(processed_dir)
    tr = cfg.get("train", {})

    # temporal selection
    pool = [y for y in split_years("train") if y in set(data.years.tolist())]
    ycfg = dict(tr.get("years", {"strategy": "all"}))
    years = select_years(pool, ycfg.pop("strategy", "all"), **ycfg)
    train_t = valid_input_times(data.years, years)
    val_t, test_t = split_times(data.years, "val"), split_times(data.years, "test")

    # spatial selection
    scfg = dict(tr.get("spatial", {"mode": "all"}))
    fire = count_fire(data.burned, train_t)
    train_mask, spatial_info = build_train_mask(data.land, data.regions, fire_counts=fire, **scfg)

    # normalisation statistics: fixed choice shared by all experiments
    stats_t = valid_input_times(data.years, pool) if cfg.get("stats", "train_all") == "train_all" else train_t
    features = FeatureBuilder(data, data.normalizer(stats_t), **cfg.get("features", {}))

    # sampling and loss weights
    crop = cfg.get("crop", 32)
    index = build_crop_index(data.burned, train_t, train_mask, crop, data.region_ids)
    samp = tr.get("sampling", {})
    weights = make_sample_weights(index, samp.get("fire_fraction"), samp.get("region_balanced", False),
                                  samp.get("region_quota"))
    lw_cfg, loss_w = tr.get("loss_weights"), None
    if lw_cfg:
        if "factors" in lw_cfg:
            loss_w = loss_weight_map(train_mask, data.regions, lw_cfg["factors"])
        elif lw_cfg.get("inverse_frequency"):
            loss_w = inverse_frequency_weight_map(data.region_ids, train_mask, power=lw_cfg.get("power", 1.0))

    train_ds = CropDataset(features, index, train_mask, loss_w, cfg.get("jitter", True),
                           cfg.get("augment", False), seed=tr.get("seed", 0))
    return {
        "train": train_ds,
        "sample_weights": weights,
        "val": GridDataset(features, val_t),
        "test": GridDataset(features, test_t),
        "regions": data.regions,
        "n_channels": features.n_channels,
        "channel_names": features.channel_names,
        "features": features,
        "data": data,
        "info": {
            "train_years": years, "n_train_steps": int(len(train_t)), "n_crops": len(index),
            "n_val_steps": int(len(val_t)), "n_test_steps": int(len(test_t)), **spatial_info,
        },
    }