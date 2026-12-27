"""Extra evidence for the report, from the existing checkpoints (nothing is retrained).

    python report/analysis/extra_analysis.py       # needs data/processed and checkpoints/spatial (3 seeds)

Writes to report/analysis/ only:
    extra_analysis.json   paired block-bootstrap differences, Africa north / south of the equator,
                          U-Net + climatology blend, fire counts by latitude band
    na_step.npz           forecasts of one test step in North America (figures/na_maps.py)

Paired bootstrap: the 45 test steps are cut into blocks of 4 (about a month); the same resampled
blocks are used for both models and all seeds, and the difference is taken on the seed means.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from run_experiment import prepare_data_cfg, resolve  # noqa: E402
from wildfire.baselines.climatology import Climatology  # noqa: E402
from wildfire.baselines.persistence import Persistence  # noqa: E402
from wildfire.data.dataset import build_datasets  # noqa: E402
from wildfire.data.splits import valid_input_times  # noqa: E402
from wildfire.evaluate import evaluate_arrays  # noqa: E402
from wildfire.metrics import auprc, best_index, pr_curve, scores_at  # noqa: E402
from wildfire.models.unet import build_unet  # noqa: E402
from wildfire.train import load_checkpoint  # noqa: E402

DEV = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
RUNS = ("all", "no_africa", "random_removal", "region_balanced", "na_only", "africa_only", "finetune_na")
SEEDS = (0, 1, 2)
N_BOOT, BLOCK = 2000, 4

cfg = resolve(ROOT / "configs/spatial/all.yaml", [], 0)
ds = build_datasets(*prepare_data_cfg(cfg))          # inputs and normalisation are the same for every run
data = ds["data"]
lat = np.asarray(data.lat)[:, None] * np.ones((1, data.W))
regions = {**data.regions, "africa_north": data.regions["africa"] & (lat > 0),
           "africa_south": data.regions["africa"] & (lat < 0)}
T = {s: np.asarray(ds[s].t_idx) for s in ("val", "test")}
X = {s: [ds[s][i]["x"] for i in range(len(ds[s]))] for s in T}
Y = {s: np.asarray(data.burned[T[s] + 1]) > 0 for s in T}


def score(probs):
    return {s: evaluate_arrays(probs[s], Y[s], regions, T[s], mask=data.land) for s in T}


def windows(n, tile=16, win=32):
    """(core start, core end, window start) along one axis, as wildfire.evaluate.predict_logits cuts them."""
    return [(a, min(a + tile, n), min(max(a - (win - tile) // 2, 0), n - win)) for a in range(0, n, tile)]


WIN = [(y, x) for y in windows(data.H) for x in windows(data.W)]


def predict(model, x):
    """Same forecast as predict_logits, all windows in one batch (group norm acts on each window alone)."""
    z = model(torch.stack([x[:, y[2]:y[2] + 32, c[2]:c[2] + 32] for y, c in WIN]).to(DEV))[:, 0]
    z = torch.sigmoid(z.float()).cpu().numpy()
    out = np.empty((data.H, data.W), np.float32)
    for k, (y, c) in enumerate(WIN):
        out[y[0]:y[1], c[0]:c[1]] = z[k, y[0] - y[2]:y[1] - y[2], c[0] - c[2]:c[1] - c[2]]
    return out


@torch.no_grad()
def unet_probs(run, seed):
    mcfg = {k: v for k, v in cfg["model"].items() if k != "type"}
    model = build_unet({**mcfg, "in_channels": ds["n_channels"]})
    load_checkpoint(ROOT / f"checkpoints/spatial/{run}/seed{seed}/last.pt", model)
    model.eval().to(DEV)
    return {s: np.stack([predict(model, x) for x in X[s]]) for s in T}


def committed(run, seed, region):
    path = ROOT / f"results/metrics/spatial/{run}/seed{seed}.csv"
    return next(float(r["auprc"]) for r in csv.DictReader(path.open()) if r["split"] == "test" and r["region"] == region)


# --------------------------------------------------------------------------- predictions
train_t = valid_input_times(data.years, range(2002, 2018))
clim = Climatology(steps_per_year=data.steps_per_year, smooth_steps=1).fit(data.burned, train_t, data.land)
pers = Persistence(radius=1).fit()
P = {("climatology", 0): {s: clim.predict(T[s]) for s in T},
     ("persistence", 0): {s: pers.predict(data.burned, T[s], data.land) for s in T}}
for run in RUNS:
    for seed in SEEDS:
        P[run, seed] = unet_probs(run, seed)
        print(run, seed, flush=True)
ACC = {k: score(p) for k, p in P.items()}
for run in RUNS:                                      # same scores as the committed runs
    for seed in SEEDS:
        for r in data.regions:
            assert abs(auprc(ACC[run, seed]["test"].hist(r)) - committed(run, seed, r)) < 2e-3, (run, seed, r)


# --------------------------------------------------------------------------- blend with climatology
def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p) - np.log1p(-p)


def blend(key, w):
    out = {}
    for s in T:
        z = (1 - w) * logit(P[key][s]) + w * logit(P["climatology", 0][s])
        out[s] = 1 / (1 + np.exp(-z))
    return out


weights = {}
for name, src, seeds in (("blend", "all", SEEDS), ("blend_persistence", "persistence", (0,))):
    for seed in seeds:                                # weight chosen on 2018, applied to 2019
        cand = {w: score(blend((src, seed), w)) for w in np.round(np.arange(0, 1.01, 0.1), 1)}
        w = max(cand, key=lambda w: auprc(cand[w]["val"].hist("global")))
        ACC[name, seed] = cand[w]
        weights[f"{name}/{seed}"] = float(w)
print("blend weights", weights)


# --------------------------------------------------------------------------- paired bootstrap
def seeds_of(run):
    return [s for r, s in ACC if r == run]


def blocks(run, seed, region):
    g = ACC[run, seed]["test"]._groups[region]
    h = np.stack([g[k] for k in sorted(g)])
    return np.stack([h[i:i + BLOCK].sum(0) for i in range(0, len(h), BLOCK)])


PICK = np.random.default_rng(0).integers(0, -(-len(T["test"]) // BLOCK), (N_BOOT, -(-len(T["test"]) // BLOCK)))
COUNT = np.stack([np.bincount(p, minlength=PICK.shape[1]) for p in PICK]).astype(float)   # draws x blocks
COUNT = np.vstack([np.ones(PICK.shape[1]), COUNT])                                        # row 0 = the full year
CACHE = {}


def boot(run, region):
    """(AUPRC, F1), each (1 + N_BOOT,): mean over the seeds, on the full year then on every resample."""
    if (run, region) not in CACHE:
        vals = []
        for s in seeds_of(run):
            h = blocks(run, s, region)
            k = best_index(ACC[run, s]["val"].hist("global"))
            tail = h[:, :, ::-1].cumsum(-1).astype(float)            # fires / non-fires above each bin
            ap = []
            for c in np.array_split(COUNT, 20):
                fp, tp = c @ tail[:, 0], c @ tail[:, 1]
                prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=tp + fp > 0)
                ap.append((np.diff(tp, axis=1, prepend=0) * prec).sum(1) / tp[:, -1])
            j = tail.shape[-1] - 1 - k
            tpk, fpk, pos = COUNT @ tail[:, 1, j], COUNT @ tail[:, 0, j], COUNT @ tail[:, 1, -1]
            vals.append((np.concatenate(ap), 2 * tpk / (tpk + fpk + pos)))
        CACHE[run, region] = np.mean(vals, axis=0)
    return CACHE[run, region]


def paired(a, b, region, f1=False):
    d = boot(a, region)[int(f1)] - boot(b, region)[int(f1)]
    return {"diff": d[0], "lo": np.nanquantile(d[1:], .025), "hi": np.nanquantile(d[1:], .975)}


out = {"weights": weights, "scores": {}, "paired_auprc": {}, "paired_f1": {}}
for run in dict.fromkeys(r for r, _ in ACC):
    for r in regions:
        v, f = [], []
        for s in seeds_of(run):
            h = ACC[run, s]["test"].hist(r)
            v.append(auprc(h))
            f.append(scores_at(h, best_index(ACC[run, s]["val"].hist("global"))))
        sd = lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else 0.0  # noqa: E731
        out["scores"][f"{run}/{r}"] = {"auprc": np.mean(v), "auprc_sd": sd(v),
                                       **{m: np.mean([x[m] for x in f]) for m in ("precision", "recall", "f1", "iou")},
                                       "f1_sd": sd([x["f1"] for x in f])}
out["f1_na_threshold"] = {}                            # threshold tuned on North America 2018 instead of all land
for run in dict.fromkeys(r for r, _ in ACC):
    for r in ("north_america", "canada"):
        v = [scores_at(ACC[run, s]["test"].hist(r), best_index(ACC[run, s]["val"].hist("north_america")))["f1"]
             for s in seeds_of(run)]
        out["f1_na_threshold"][f"{run}/{r}"] = [np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0.0]
PAIRS = [(r, "all") for r in (*RUNS[1:], "climatology", "persistence", "blend")]
PAIRS += [("climatology", "na_only"), ("na_only", "finetune_na"), ("blend", "climatology"),
          ("blend_persistence", "climatology"), ("blend", "blend_persistence")]
for a, b in PAIRS:
    for r in data.regions:
        out["paired_auprc"][f"{a}-{b}/{r}"] = paired(a, b, r)
        out["paired_f1"][f"{a}-{b}/{r}"] = paired(a, b, r, f1=True)
    print(a, "-", b, flush=True)

# --------------------------------------------------------------------------- where and when training pixels burn
soy = np.asarray(data.step_of_year)[train_t + 1]
novfeb = (soy >= 38) | (soy < 7)                       # targets from 1 Nov to about 25 Feb
burn = {}
for name, sel in {"all_year": np.ones_like(novfeb), "nov_feb": novfeb}.items():
    c = np.zeros((data.H, data.W))
    for t in train_t[sel]:
        c += np.asarray(data.burned[t + 1]) > 0
    burn[name] = c
af, land = data.regions["africa"], data.land
band = (lat > 0) & (lat < 20)
out["fires"] = {f"{k}/{n}": float(c[m].sum()) for k, c in burn.items() for n, m in {
    "global": land, "africa": af, "africa_north": af & (lat > 0), "africa_south": af & (lat < 0),
    "tropics_n_africa": af & band, "tropics_n_other": land & ~af & band}.items()}

# --------------------------------------------------------------------------- one step for the map
na = data.regions["north_america"]
i = int(np.argmax([(y & na).sum() for y in Y["test"]]))
j = int(np.argmax([(y & data.regions["canada"]).sum() for y in Y["test"]]))
target = {k: int(T["test"][n] + 1) for k, n in (("na", i), ("canada", j))}
out["map_steps"] = {k: {"t": t, "year": int(data.years[t]), "step": int(np.asarray(data.step_of_year)[t])} for k, t in target.items()}
np.savez_compressed(HERE / "na_step.npz", burned=Y["test"][j], land=land, na=na, canada=data.regions["canada"],
                    step=np.asarray(data.step_of_year)[target["canada"]],
                    **{k: P[k, 0]["test"][j].astype(np.float16) for k in ("all", "na_only", "climatology")})
curves = {}
for k in ("all", "climatology", "persistence"):
    c = pr_curve(ACC[k, 0]["test"].hist("global"))
    keep = np.unique(np.searchsorted(-c["recall"], -np.linspace(0, 1, 400)).clip(0, len(c["recall"]) - 1))
    curves[k] = np.stack([c["recall"][keep], c["precision"][keep]])
np.savez_compressed(HERE / "pr_curves.npz", **curves)
(HERE / "extra_analysis.json").write_text(json.dumps(out, indent=1, default=float))
print("done")
