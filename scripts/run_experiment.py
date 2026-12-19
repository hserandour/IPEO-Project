"""Train and evaluate one experiment, defined by a YAML config, for one or more seeds.

Usage:
    python scripts/run_experiment.py --config configs/spatial/no_africa.yaml --seed 0
    python scripts/run_experiment.py --config configs/spatial/random_removal.yaml --seed 0 1 2
    python scripts/run_experiment.py --config configs/spatial/all.yaml --dry-run
    python scripts/run_experiment.py --config configs/spatial/all.yaml --eval-only
    python scripts/run_experiment.py --config configs/spatial/all.yaml --eval-only --eval-train
    python scripts/run_experiment.py --config configs/spatial/all.yaml \
        --set train.iterations=200 --set train.eval_every=100 --set eval.max_samples=4  # smoke test

Config
------
A config names its parent with `base:` (a path relative to the config file) and overrides
only what differs; dictionaries are merged key by key, everything else is replaced
(a `model` with another `type` replaces the parent's model section).
`--set a.b.c=value` applies last (value parsed as YAML). See configs/base.yaml for every key:

    name, group      run name (default: file name) and group (default: parent folder)
    data             passed to wildfire.data.dataset.build_datasets (+ processed_dir)
    model            type: unet | climatology | persistence | pixel_lgbm, and its options
    loss             wildfire.losses.build_loss (U-Net only)
    loader           batch_size, num_workers
    train            wildfire.train.TrainConfig (out_dir, seed, run_name are set here)
    eval             checkpoint (last | best), threshold choice, bootstrap, max_samples,
                     save_predictions
    init_checkpoint  optional weights to start from; "{seed}" is replaced by the seed

Seeds: `--seed` sets the training seed, the loader seed and the crop RNG. It also sets
`data.train.years.seed` and `data.train.spatial.seed` unless the config fixes them, so
random year draws and random removals change with the seed (average over seeds).

Year strategy "top_score" (similarity_k) takes `target_year`; the scores come from
data/processed/year_scores.json (scripts/compute_stats.py --year-scores) or are computed.

Outputs per seed
----------------
    checkpoints/<group>/<name>/seed<k>/   last.pt, best.pt, history.json (+ test_probs.npy)
    results/metrics/<group>/<name>/seed<k>.csv   one row per (split, region), val and test
    results/metrics/<group>/<name>/seed<k>.json  resolved config, data info, timings, rows

Thresholds (F1, IoU) are chosen on the validation year (2018) and applied to the test year
(2019). The val rows use their own threshold, so their F1 / IoU are optimistic.

--eval-train also scores the run on its own training years (all land, the threshold of 2018)
and adds rows with split "train", to measure the gap between training and held-out years.
It is slow for the U-Net (one full-grid pass per training step, ~15 min for 16 years on a GPU).
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_RESULTS = ROOT / "results" / "metrics"
DEFAULT_CHECKPOINTS = ROOT / "checkpoints"
BASELINES = ("climatology", "persistence", "pixel_lgbm")


# --------------------------------------------------------------------------- config
def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: Path, _seen: tuple = ()) -> dict:
    path = path.resolve()
    if path in _seen:
        raise ValueError(f"Circular `base:` chain: {' -> '.join(map(str, (*_seen, path)))}")
    cfg = yaml.safe_load(path.read_text()) or {}
    parent = cfg.pop("base", None)
    if parent:
        base = load_config(path.parent / parent, (*_seen, path))
        new_type = (cfg.get("model") or {}).get("type")
        if new_type and new_type != (base.get("model") or {}).get("type"):
            base.pop("model", None)  # another model type: do not inherit the U-Net options
        cfg = deep_merge(base, cfg)
    return cfg


def apply_override(cfg: dict, item: str) -> None:
    """--set a.b.c=value"""
    if "=" not in item:
        raise ValueError(f"--set expects key=value, got {item!r}")
    key, raw = item.split("=", 1)
    node = cfg
    *parents, leaf = key.split(".")
    for k in parents:
        if not isinstance(node.get(k), dict):  # missing or null in the config
            node[k] = {}
        node = node[k]
    node[leaf] = yaml.safe_load(raw)


def resolve(cfg_path: Path, overrides: list[str], seed: int) -> dict:
    cfg = load_config(cfg_path)
    for item in overrides:
        apply_override(cfg, item)
    cfg.setdefault("name", cfg_path.stem)
    cfg.setdefault("group", cfg_path.parent.name)
    cfg["seed"] = seed
    cfg.setdefault("train", {})["seed"] = seed
    dtrain = cfg.setdefault("data", {}).setdefault("train", {})
    dtrain["seed"] = seed  # crop jitter / flips
    for key in ("years", "spatial"):
        if isinstance(dtrain.get(key), dict):
            dtrain[key].setdefault("seed", seed)
    return cfg


def year_scores_for(target: int, processed_dir: Path) -> dict[int, float]:
    path = processed_dir / "year_scores.json"
    if path.exists():
        cached = json.loads(path.read_text())
        if str(target) in cached:
            return {int(y): float(s) for y, s in cached[str(target)].items()}
    print(f"[years] no cached scores for {target} in {path}; computing them (reads the cube)")
    from wildfire.selection.years_selection import year_scores

    return year_scores(target)


def prepare_data_cfg(cfg: dict) -> tuple[Path, dict]:
    """Split off processed_dir and fill in similarity scores for the top_score strategy."""
    data_cfg = copy.deepcopy(cfg["data"])
    processed_dir = ROOT / data_cfg.pop("processed_dir", "data/processed")
    years = data_cfg.get("train", {}).get("years") or {}
    if years.get("strategy") == "top_score" and "scores" not in years:
        if "target_year" not in years:
            raise ValueError("years strategy top_score needs `target_year` (or explicit `scores`)")
        years["scores"] = year_scores_for(int(years["target_year"]), processed_dir)
    years.pop("target_year", None)
    return processed_dir, data_cfg


# --------------------------------------------------------------------------- helpers
def git_revision() -> str:
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return rev + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def rel(path: Path) -> str:
    """Path relative to the repository when inside it (keeps records portable)."""
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def grid_loader(dataset, num_workers: int):
    from torch.utils.data import DataLoader

    return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=num_workers)


def reports(val_acc, test_acc, ecfg: dict, seed: int, train_acc=None) -> list[dict]:
    from wildfire.evaluate import make_report

    kw = dict(threshold_region=ecfg.get("threshold_region", "global"),
              threshold_mode=ecfg.get("threshold_mode", "global"),
              criterion=ecfg.get("criterion", "f1"),
              n_boot=ecfg.get("n_boot", 200), block_size=ecfg.get("block_size", 4), seed=seed)
    rows = [{"split": "val", **r} for r in make_report(val_acc, val_metrics=val_acc, **kw)]
    rows += [{"split": "test", **r} for r in make_report(test_acc, val_metrics=val_acc, **kw)]
    if train_acc is not None:
        rows += [{"split": "train", **r} for r in make_report(train_acc, val_metrics=val_acc, **kw)]
    return rows


def train_grid(ds: dict):
    """Full-grid dataset over the run's own training years (for --eval-train)."""
    from wildfire.data.dataset import GridDataset
    from wildfire.data.splits import valid_input_times

    return GridDataset(ds["features"], valid_input_times(ds["data"].years, ds["info"]["train_years"]))


# --------------------------------------------------------------------------- U-Net
def run_unet(cfg: dict, ds: dict, ckpt_dir: Path, eval_only: bool, device: str | None,
             eval_train: bool = False) -> dict:
    import torch

    from wildfire.evaluate import evaluate_model, predict_logits
    from wildfire.losses import build_loss
    from wildfire.models.unet import build_unet
    from wildfire.train import TrainConfig, load_checkpoint, make_train_loader, seed_everything, train

    seed, ecfg, lcfg = cfg["seed"], cfg.get("eval", {}), cfg.get("loader", {})
    num_workers = lcfg.get("num_workers", 4)
    mcfg = {k: v for k, v in cfg.get("model", {}).items() if k != "type"}
    seed_everything(seed)  # before building: the initial weights depend on the seed too
    model = build_unet({**mcfg, "in_channels": ds["n_channels"]})
    n_params = sum(p.numel() for p in model.parameters())

    tdict = {**cfg.get("train", {}), "out_dir": str(ckpt_dir),
             "run_name": f"{cfg['group']}/{cfg['name']}/seed{seed}"}
    if device:
        tdict["device"] = device
    tcfg = TrainConfig.from_dict(tdict)
    crop = cfg["data"].get("crop", 32)
    if tcfg.eval_tile + 2 * tcfg.eval_overlap != crop:
        print(f"[warn] eval window {tcfg.eval_tile} + 2 x {tcfg.eval_overlap} != training crop {crop}")

    val_loader = grid_loader(ds["val"], num_workers)
    test_loader = grid_loader(ds["test"], num_workers)
    timings, summary = {}, None

    if not eval_only:
        if cfg.get("init_checkpoint"):
            init = ROOT / str(cfg["init_checkpoint"]).format(seed=seed)
            print(f"[init] {init}")
            load_checkpoint(init, model)
        loader = make_train_loader(ds["train"], batch_size=lcfg.get("batch_size", 16),
                                   num_workers=num_workers, seed=seed,
                                   sample_weights=ds["sample_weights"])
        t0 = time.time()
        summary = train(model, loader, build_loss(cfg.get("loss", {})), tcfg,
                        val_loader=val_loader, regions=ds["regions"])
        timings["train_sec"] = time.time() - t0
        summary = {k: v for k, v in summary.items() if k != "history"}  # history.json has it

    which = ecfg.get("checkpoint", "last")
    path = ckpt_dir / f"{which}.pt"
    if not path.exists():
        sys.exit(f"Checkpoint not found: {path}" + (" (train first, without --eval-only)" if eval_only else ""))
    meta = load_checkpoint(path, model)
    print(f"[eval] {path} (step {meta.get('step')})")

    t0 = time.time()
    kw = dict(device=tcfg.device, tile=tcfg.eval_tile, overlap=tcfg.eval_overlap, amp=tcfg.amp,
              max_samples=ecfg.get("max_samples"))
    val_acc = evaluate_model(model, val_loader, ds["regions"], **kw)
    test_acc = evaluate_model(model, test_loader, ds["regions"], **kw)
    timings["eval_sec"] = time.time() - t0
    train_acc = None
    if eval_train:
        t0 = time.time()
        train_acc = evaluate_model(model, grid_loader(train_grid(ds), num_workers), ds["regions"], **kw)
        timings["eval_train_sec"] = time.time() - t0

    if ecfg.get("save_predictions"):
        dev = torch.device(tcfg.device)
        model.eval().to(dev)
        probs = []
        with torch.no_grad():
            for i, batch in enumerate(test_loader):
                if ecfg.get("max_samples") is not None and i >= ecfg["max_samples"]:
                    break
                logits = predict_logits(model, batch["x"].to(dev), tcfg.eval_tile, tcfg.eval_overlap)
                probs.append(torch.sigmoid(logits.float()).cpu().numpy().astype(np.float16))
        np.save(ckpt_dir / "test_probs.npy", np.stack(probs))
        np.save(ckpt_dir / "test_t.npy", np.asarray(ds["test"].t_idx[: len(probs)]))
        print(f"[eval] test probabilities -> {ckpt_dir / 'test_probs.npy'}")

    return {"val": val_acc, "test": test_acc, "train": train_acc, "timings": timings,
            "extra": {"n_params": n_params, "device": str(tcfg.device), "checkpoint": rel(path),
                      "checkpoint_step": meta.get("step"), "train_summary": summary}}


# --------------------------------------------------------------------------- baselines
def _lgbm_fit_predict(processed_dir, opts, seed, steps_per_year, train_t, train_mask, land,
                      splits: dict, save_path) -> dict:
    """Fit PixelLGBM and predict, in a child process that never imports torch: on macOS the
    pip wheels of torch and lightgbm each ship their own libomp and crash in one process."""
    from wildfire.baselines.pixel_lgbm import PixelLGBM

    X = np.load(Path(processed_dir) / "predictors.npy", mmap_mode="r")
    burned = np.load(Path(processed_dir) / "burned.npy", mmap_mode="r")
    model = PixelLGBM(seed=seed, steps_per_year=steps_per_year, **opts)
    t0 = time.time()
    model.fit(X, burned, train_t, train_mask, val_t_idx=splits["val"])
    fit_sec = time.time() - t0
    model.save(save_path)
    probs, predict_sec = {}, {}
    for split, t_idx in splits.items():
        t0 = time.time()
        probs[split] = model.predict(X, t_idx, land)
        predict_sec[split] = time.time() - t0
    return probs, fit_sec, predict_sec


def run_baseline(cfg: dict, ds: dict, ckpt_dir: Path, eval_train: bool = False) -> dict:
    from wildfire.data.splits import valid_input_times
    from wildfire.evaluate import evaluate_arrays

    kind = cfg["model"]["type"]
    opts = {k: v for k, v in cfg["model"].items() if k != "type"}
    data = ds["data"]
    train_t = valid_input_times(data.years, ds["info"]["train_years"])
    train_mask = ds["train"].valid  # land AND the spatial training mask
    max_n = cfg.get("eval", {}).get("max_samples")
    splits = {"val": np.asarray(ds["val"].t_idx)[:max_n], "test": np.asarray(ds["test"].t_idx)[:max_n]}
    if eval_train:
        splits["train"] = np.asarray(train_t)[:max_n]

    def timed(predict):  # {split: probs}, {split: seconds}
        probs, sec = {}, {}
        for split, t in splits.items():
            t0 = time.time()
            probs[split] = predict(t)
            sec[split] = time.time() - t0
        return probs, sec

    t0 = time.time()
    if kind == "climatology":
        from wildfire.baselines.climatology import Climatology

        model = Climatology(steps_per_year=data.steps_per_year, **opts).fit(data.burned, train_t, train_mask)
        fit_sec = time.time() - t0
        probs, predict_sec = timed(model.predict)
    elif kind == "persistence":
        from wildfire.baselines.persistence import Persistence

        model = Persistence(**opts).fit()
        fit_sec = time.time() - t0
        probs, predict_sec = timed(lambda t: model.predict(data.burned, t, data.land))
    elif kind == "pixel_lgbm":
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        ckpt_dir.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
            probs, fit_sec, predict_sec = pool.submit(
                _lgbm_fit_predict, data.dir, opts, cfg["seed"], data.steps_per_year,
                train_t, train_mask, data.land, splits, ckpt_dir / "model.txt").result()
    else:
        raise ValueError(f"Unknown model type {kind!r}")
    timings = {"fit_predict_sec": time.time() - t0, "fit_sec": fit_sec,
               "predict_sec": predict_sec, "n_steps": {k: int(len(v)) for k, v in splits.items()}}

    t0 = time.time()
    accs = {split: evaluate_arrays(probs[split], np.asarray(data.burned[t + 1]), ds["regions"], t, mask=data.land)
            for split, t in splits.items()}
    timings["eval_sec"] = time.time() - t0
    return {"train": None, **accs, "timings": timings, "extra": {}}


# --------------------------------------------------------------------------- main
def run_one(cfg_path: Path, seed: int, args) -> dict | None:
    """Run one seed; returns {"rows", "val", "test", ...} (the metric accumulators), None on --dry-run."""
    from wildfire.data.dataset import build_datasets
    from wildfire.evaluate import format_rows, save_rows

    cfg = resolve(cfg_path, args.set, seed)
    name, group, kind = cfg["name"], cfg["group"], cfg.get("model", {}).get("type", "unet")
    ckpt_dir = args.checkpoints / group / name / f"seed{seed}"
    out_base = args.results / group / name / f"seed{seed}"
    print(f"\n=== {group}/{name}  seed {seed}  model {kind} ===")

    processed_dir, data_cfg = prepare_data_cfg(cfg)
    t0 = time.time()
    ds = build_datasets(processed_dir, data_cfg)
    info = ds["info"]
    print(f"[data] {time.time() - t0:.0f} s  years {info['train_years']}  "
          f"train pixels {info['train_pixels']:,d} / {info['land_pixels']:,d}  crops {info['n_crops']:,d}  "
          f"channels {ds['n_channels']}")
    if args.dry_run:
        print(json.dumps(to_jsonable({"channels": ds["channel_names"], **info}), indent=2))
        return None

    if kind == "unet":
        res = run_unet(cfg, ds, ckpt_dir, args.eval_only, args.device, getattr(args, "eval_train", False))
    elif kind in BASELINES:
        res = run_baseline(cfg, ds, ckpt_dir, getattr(args, "eval_train", False))
    else:
        raise ValueError(f"model.type must be 'unet' or one of {BASELINES}, got {kind!r}")

    rows = reports(res["val"], res["test"], cfg.get("eval", {}), seed, res.get("train"))
    print("\nTest (threshold from validation):")
    print(format_rows([r for r in rows if r["split"] == "test"]))

    extra = {"experiment": name, "group": group, "model": kind, "seed": seed}
    old_json = out_base.with_suffix(".json")
    if kind == "unet" and args.eval_only and old_json.exists():  # keep the record of the training run
        old = json.loads(old_json.read_text())
        if "train_sec" in old.get("timings", {}):
            res["timings"] = {"train_sec": old["timings"]["train_sec"], **res["timings"]}
        if res["extra"].get("train_summary") is None:
            res["extra"]["train_summary"] = old.get("train_summary")
    save_rows(rows, out_base.with_suffix(".csv"), extra=extra)
    record = {
        **extra,
        "config_file": rel(cfg_path),
        "git": git_revision(),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": cfg,
        "data_info": info,
        "channels": ds["channel_names"],
        "timings": res["timings"],
        **res["extra"],
        "rows": rows,
    }
    out_base.with_suffix(".json").write_text(json.dumps(to_jsonable(record), indent=2))
    print(f"[done] {out_base.with_suffix('.csv')}")
    return {"rows": rows, **res}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True, help="experiment YAML")
    p.add_argument("--seed", type=int, nargs="+", default=[0], help="one or more seeds (run one after the other)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config value, e.g. --set train.iterations=500 (repeatable)")
    p.add_argument("--device", help="cpu, cuda, mps (default: cuda if available, else cpu)")
    p.add_argument("--eval-only", action="store_true", help="skip training, evaluate the existing checkpoint")
    p.add_argument("--eval-train", action="store_true",
                   help="also score the training years (split 'train'; slow for the U-Net)")
    p.add_argument("--dry-run", action="store_true", help="build the datasets, print what would be trained, stop")
    p.add_argument("--results", type=Path, default=DEFAULT_RESULTS, help=f"metrics folder (default: {DEFAULT_RESULTS})")
    p.add_argument("--checkpoints", type=Path, default=DEFAULT_CHECKPOINTS,
                   help=f"checkpoint folder (default: {DEFAULT_CHECKPOINTS})")
    args = p.parse_args()

    if not args.config.exists():
        sys.exit(f"Config not found: {args.config}")
    for seed in args.seed:
        run_one(args.config, seed, args)


if __name__ == "__main__":
    main()
