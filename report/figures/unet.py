"""U-Net architecture (Fig. fig:unet): one box per resolution level, sizes from src/wildfire/models/unet.py."""
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

sys.path.insert(0, str(Path(__file__).parent))
from style import HALF, MM, save  # noqa: E402

W, H = 2 * HALF / MM, 50.0                       # drawing size in mm (full text width)
fig = plt.figure(figsize=(W * MM, H * MM))
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, W), ylim=(0, H), aspect="equal")
ax.set_axis_off()

HEIGHT = {32: 11.0, 16: 8.0, 8: 6.0, 4: 4.5}     # box height per resolution
YC = {32: 39.0, 16: 26.5, 8: 15.5, 4: 6.0}       # box centre per resolution
WIDTH = {1: 1.5, 10: 2.5, 32: 5.0, 64: 8.0, 128: 12.0, 256: 18.0}


def box(xc, ch, px, fill="0.85"):
    w, h = WIDTH[ch], HEIGHT[px]
    ax.add_patch(Rectangle((xc - w / 2, YC[px] - h / 2), w, h, fc=fill, ec="k", lw=0.7))
    ax.text(xc, YC[px] + h / 2 + 0.6, f"{ch}", fontsize=7, ha="center", va="bottom")
    return xc - w / 2, xc + w / 2


def arrow(p, q, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color="k", shrinkA=0, shrinkB=0,
                                 **{"lw": 0.7, **kw}))


enc = {32: (32, 34.0), 16: (64, 47.0), 8: (128, 62.0), 4: (256, 80.0)}
dec = {8: (128, 98.0), 16: (64, 113.0), 32: (32, 126.0)}
xin, xout = box(17.0, 10, 32, "white"), box(143.0, 1, 32, "white")
E = {px: box(x, ch, px) for px, (ch, x) in enc.items()}
D = {px: box(x, ch, px) for px, (ch, x) in dec.items()}

arrow((xin[1], YC[32]), (E[32][0], YC[32]))
arrow((D[32][1], YC[32]), (xout[0], YC[32]))
for a, b in ((32, 16), (16, 8), (8, 4)):          # down: leave below the box, enter from the left
    xa = enc[a][1]
    ax.plot([xa, xa], [YC[a] - HEIGHT[a] / 2, YC[b]], "k", lw=0.7)
    arrow((xa, YC[b]), (E[b][0], YC[b]))
right = {4: E[4][1], 8: D[8][1], 16: D[16][1]}
for a, b in ((4, 8), (8, 16), (16, 32)):          # up: leave to the right, enter from below
    xb = dec[b][1]
    ax.plot([right[a], xb], [YC[a], YC[a]], "k", lw=0.7)
    arrow((xb, YC[a]), (xb, YC[b] - HEIGHT[b] / 2))
for px in (32, 16, 8):                            # skip connections
    arrow((E[px][1], YC[px]), (D[px][0], YC[px]), ls=(0, (4, 2)))
ax.text(80, YC[32] + 1, "skip connections (concatenation)", fontsize=6.5, ha="center", va="bottom", style="italic")

for px in (32, 16, 8, 4):
    ax.text(0, YC[px], f"{px}×{px} px", fontsize=7, va="center")
ax.text(17, YC[32] - 6.5, "8 predictors\n+ season", fontsize=6.5, ha="center", va="top", linespacing=1.2)
ax.text(146, YC[32], "burn logit per pixel\n(sigmoid: probability)", fontsize=6.5, va="center", linespacing=1.2)
ax.text(132, 17.5, "Grey box: 2 × (3×3 convolution,\ngroup norm, ReLU)\nDown: 2×2 max pooling\n"
                   "Up: bilinear upsampling ×2\nLast arrow: 1×1 convolution", fontsize=6.5, va="center", linespacing=1.35)
warnings.filterwarnings("ignore", message="This figure includes Axes")
save(fig, __file__)
