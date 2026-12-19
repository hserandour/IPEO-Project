# Spatial and temporal distribution shift in wildfire forecasting (SeasFire)

IPEO deep learning project, topic 4. A U-Net predicts which pixels burn in the next 8-day step from the predictors of the SeasFire cube (1°, 8-day). We test how the composition of the training data changes skill in Africa, North America and Canada (spatial direction: E0–E3 and transfer runs) and which training years serve a target year best (temporal direction, bonus). Train 2002–2017, validation 2018, test 2019. The report is `report/report.pdf`.

## Repository

```
IPEO-Project/
├── README.md
├── requirements.txt
├── .gitignore
│
├── configs/                   # one YAML per run (spatial/, temporal/, baselines/)
│   ├── base.yaml              # model, optimizer, iterations, crop size, loss
│   ├── spatial/
│   │   ├── all.yaml
│   │   ├── no_africa.yaml
│   │   ├── random_removal.yaml   # matches Africa's size (pixels or fire pixels)
│   │   ├── na_only.yaml
│   │   ├── africa_only.yaml
│   │   ├── region_balanced.yaml
│   │   └── finetune_na.yaml
│   └── temporal/
│       ├── all_years.yaml
│       ├── most_recent_k.yaml
│       ├── random_k.yaml
│       ├── similarity_k.yaml
│       ├── similarity_k_2018.yaml
│       └── single_year.yaml
│
├── data/                      # gitignored, see Data below
│   ├── raw/                   # SeasFire cube (zarr) and seas_npy (countries.geojson)
│   └── processed/             # arrays, masks.npz, stats.json, year_scores.json
│
├── src/wildfire/
│   ├── data/
│   │   ├── dataset.py         # crop sampler, train/val/test Dataset
│   │   ├── preprocessing.py   # log transforms, normalization (train stats only)
│   │   ├── masks.py           # land, Africa, North America, Canada
│   │   ├── splits.py          # year/region subsets, random removal
│   │   └── sampling.py        # region-balanced / fire-aware sampling
│   ├── models/
│   │   └── unet.py
│   ├── losses.py              # masked BCE / focal / Dice
│   ├── metrics.py             # AUPRC, F1, IoU, per-region, bootstrap CI
│   ├── train.py               # fixed-iteration training loop
│   ├── evaluate.py            # full-grid inference, per-region metrics
│   ├── baselines/
│   │   ├── climatology.py
│   │   ├── persistence.py
│   │   └── pixel_lgbm.py
│   └── selection/
│       ├── similarity.py      # paired RMSE of standardised predictors (no fire labels)
│       └── years_selection.py # similarity score of each training year to a target year
│
├── scripts/
│   ├── download_data.py
│   ├── compute_stats.py       # normalization stats from training years
│   ├── run_experiment.py      # --config configs/spatial/no_africa.yaml --seed 0
│   └── aggregate_results.py   # all runs → summary CSV and markdown tables over seeds
│
├── notebooks/                 # exploration and analysis only, no core logic
│   ├── common.py              # shared helpers (puts src/ and scripts/ on the path)
│   ├── 00_data_exploration.ipynb
│   ├── 01_label_alignment_check.ipynb
│   ├── 02_baselines.ipynb
│   ├── 03_threshold_and_loss_tuning_2018.ipynb
│   ├── 04_spatial_analysis.ipynb
│   ├── 05_temporal_analysis.ipynb
│   └── 06_figures_for_report.ipynb
│
├── tests/
│   ├── test_label_alignment.py    # predictors at t vs burned area at t+1
│   ├── test_masks.py
│   ├── test_metrics.py
│   └── test_splits.py             # no leakage, same-size subsets
│
├── results/
│   ├── metrics/               # small CSV/JSON per run (committed)
│   └── summary/               # tables over seeds (aggregate_results.py, committed)
│
├── checkpoints/               # gitignored, except the two notebook 06 re-evaluates
└── report/                    # report.tex, report.pdf; figures/ = figures and tables of notebook 06
```

## Setup

Python 3.12. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest tests                       # optional: label alignment, masks, metrics, splits
```

Training picks CUDA when available, otherwise the CPU; on a Mac pass `--device mps` (about twice as fast as the CPU). The final runs took about 56 min each on an Apple M4 Pro GPU.

## Data

The data is not in git (`data/` is gitignored). To download it into `data/raw/` (~2.3 GB):

```bash
python scripts/download_data.py              # both datasets
python scripts/download_data.py --only npy   # only the preprocessed tiles (seas_npy)
```

- `data/raw/seasfire_1deg_subset.zarr`: full SeasFire cube, 1° grid, 8-day steps
- `data/raw/seas_npy`: preprocessed 20×20 tiles split into train/val/test, plus `countries.geojson`

If Google Drive refuses the download (quota), get the two zips by hand from the links in `moodle_docs/deep_learning_projects.pdf` (p. 8) and unzip them into `data/raw/`.

Then build `data/processed/` (~1.9 GB, needed by every experiment and notebook) from both raw datasets:

```bash
python scripts/compute_stats.py --year-scores 2018 2019
```

It writes `predictors.npy`, `burned.npy`, `land.npy`, `time_stats.npz`, `meta.json` (from the cube), `masks.npz` (regions, from `countries.geojson`), `stats.json` and `year_scores.json` (used by `temporal/similarity_k` and notebook 05). Rebuild it rather than copying it between machines, so everyone has identical files.

## Running experiments

```bash
python scripts/compute_stats.py --year-scores 2018 2019   # data/processed, masks, stats.json, year scores

# Spatial (notebooks 04, 06). spatial/all must come before finetune_na (it starts from its checkpoint).
for c in all no_africa random_removal region_balanced na_only africa_only finetune_na; do
  python scripts/run_experiment.py --config configs/spatial/$c.yaml --seed 0 1 2
done

# Temporal (notebook 05)
for c in all_years most_recent_k random_k similarity_k similarity_k_2018 single_year; do
  python scripts/run_experiment.py --config configs/temporal/$c.yaml --seed 0 1 2
done

# Baselines (notebook 02 refits them itself)
for c in climatology persistence pixel_lgbm; do
  python scripts/run_experiment.py --config configs/baselines/$c.yaml
done

python scripts/aggregate_results.py --reference spatial/all   # tables in results/summary/
```

Every run needs 3 seeds for a mean ± std. Seed 0 alone is enough for the notebooks to run, except `random_removal` and `random_k`, whose spread over seeds is the control, so they need seeds 0 1 2. The notebooks call `aggregate_results.py --group <group>`, which stops if that group has no run yet.

- Each experiment config inherits `configs/base.yaml` (`base:`) and changes only what it studies. `--set key=value` overrides one value, e.g. a smoke test: `--set train.iterations=200 --set eval.max_samples=4`. `--dry-run` shows the selected years, pixels and channels without training.
- Spatial: `all` (E0), `no_africa` (E1), `random_removal` (E2, seeds 0 1 2), `region_balanced` (E3), `na_only`, `africa_only`, `finetune_na` (needs `spatial/all` with the same seed first). Temporal: `all_years`, `most_recent_k`, `random_k`, `similarity_k` (years closest to 2019, the test year), `similarity_k_2018` (years closest to 2018: the validation check of the rule), `single_year`. Baselines: `climatology`, `persistence`, `pixel_lgbm`.
- `--eval-train` (with `--eval-only` for a trained U-Net) also scores the run on its training years and adds rows with split `train`; the final results have them for `spatial/all` and the baselines.
- Outputs: checkpoints in `checkpoints/<group>/<experiment>/seed<k>/`, metrics per run in `results/metrics/<group>/<experiment>/seed<k>.csv` (+ `.json` with the resolved config). F1 / IoU thresholds are chosen on 2018 and applied to 2019.

## Notebooks

Open them from `notebooks/` (they import `notebooks/common.py`, which puts `src/` and `scripts/` on the path).

| notebook                                              | needs                                                          |
| ----------------------------------------------------- | -------------------------------------------------------------- |
| `00_data_exploration`, `01_label_alignment_check` | `data/processed` (and the raw cube for 01)                   |
| `02_baselines`                                      | fits the three baselines itself                                |
| `03_threshold_and_loss_tuning_2018`                 | trains its short tuning runs itself (GPU advised)              |
| `04_spatial_analysis`, `05_temporal_analysis`     | the `spatial/` or `temporal/` runs in `results/metrics/` |
| `06_figures_for_report`                             | all runs, seed-0 checkpoints of E0 and E1; writes `report/figures/` |
