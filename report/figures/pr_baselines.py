"""Precision-recall curves on all land, 2019 (Fig. fig:pr, left): U-Net E0 (seed 0), climatology, persistence."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from style import new, save  # noqa: E402

A = Path(__file__).parents[1] / "analysis"
z, scores = np.load(A / "pr_curves.npz"), json.loads((A / "extra_analysis.json").read_text())["scores"]
fig, ax = new()
for k, ls, label in [("climatology", "-.", "Climatology"), ("persistence", "--", "Persistence"), ("all", "-", "U-Net E0")]:
    ax.plot(*z[k], "k" + ls, lw=1.2, label=f"{label} (AUPRC {scores[k + '/global']['auprc']:.3f})")
ax.axhline(0.0934, color="k", ls=":", lw=0.8, label="No skill (burned rate 0.093)")
ax.set(xlabel="Recall [-]", ylabel="Precision [-]", xlim=(0, 1), ylim=(0, 1.02))
ax.grid(True, color="0.8", lw=0.4)
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.12), fancybox=False, framealpha=1, edgecolor="none")
save(fig, __file__)
