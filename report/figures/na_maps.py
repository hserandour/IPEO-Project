"""North America, busiest test step (Fig. fig:namaps): climatology, E0 and the North America only model."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from style import HALF, MM, save  # noqa: E402

z = np.load(Path(__file__).parents[1] / "analysis" / "na_step.npz")
land, ext = z["land"], (-180, 180, -90, 90)
fig, axes = plt.subplots(1, 4, figsize=(2 * HALF, 50 * MM), width_ratios=[1, 1, 1, 0.035])
for ax, (k, title) in zip(axes, [("climatology", "Climatology"), ("all", "E0 all regions"), ("na_only", "N. America only")]):
    im = ax.imshow(np.where(land, z[k].astype(float), np.nan), extent=ext, cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
    kw = dict(levels=[0.5], extent=ext, origin="upper")
    ax.contour((~land).astype(float), colors="k", linewidths=0.3, **kw)
    ax.contour(z["canada"].astype(float), colors="k", linewidths=0.7, linestyles="--", **kw)
    ax.contour((z["burned"] & land).astype(float), colors="C3", linewidths=0.5, **kw)
    ax.set(xlim=(-168, -52), ylim=(8, 75), title=title)
    ax.title.set_fontsize(8)
    ax.set_axis_off()
fig.colorbar(im, cax=axes[3], label="burn probability [-]")
save(fig, __file__)
