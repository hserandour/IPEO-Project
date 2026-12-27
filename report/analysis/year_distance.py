"""Which predictors make up the distance used by the year-selection rule (wildfire.selection.similarity).

    python report/analysis/year_distance.py        # writes year_distance.json

Same distance as the rule, with precipitation read back from data/processed (stored there as log(1 + mm)),
and checked against the scores the experiments used (data/processed/year_scores.json).
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROC = HERE.parents[1] / "data" / "processed"
sys.path.insert(0, str(HERE.parents[1] / "src"))
from wildfire.selection.similarity import load_cube, standardisation, year_array  # noqa: E402
from wildfire.selection.years_selection import CUBE, TRAIN_YEARS  # noqa: E402

ds = load_cube(CUBE)
meta = json.loads((PROC / "meta.json").read_text())
logtp = np.load(PROC / "predictors.npy", mmap_mode="r")[:, meta["variables"].index("tp")]
ds["tp"] = (("time", "latitude", "longitude"), np.expm1(np.asarray(logtp)))
ds = ds[sorted(ds.data_vars)]
stats = standardisation(ds, TRAIN_YEARS)
with ThreadPoolExecutor(4) as pool:
    arr = dict(zip((*TRAIN_YEARS, 2018, 2019), pool.map(lambda y: year_array(ds, y, stats), (*TRAIN_YEARS, 2018, 2019))))
out = {}
for target in (2018, 2019):
    mse = []
    for y in TRAIN_YEARS:
        ok = np.isfinite(arr[y]).all(0) & np.isfinite(arr[target]).all(0)
        mse.append(((arr[y] - arr[target])[:, ok] ** 2).mean(1))
    mse = np.array(mse)                               # years x variables
    rmse = np.sqrt(mse.mean(1))
    used = json.loads((PROC / "year_scores.json").read_text())[str(target)]
    err = max(abs(r + used[str(y)]) for r, y in zip(rmse, TRAIN_YEARS))
    assert err < 1e-3, f"distances differ from the ones used by the experiments ({err:.4f})"
    out[target] = {"rmse_min": rmse.min(), "rmse_max": rmse.max(),
                   "share": dict(zip(stats, mse.mean(0) / mse.mean(0).sum()))}
(HERE / "year_distance.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(out, indent=1, default=float))
