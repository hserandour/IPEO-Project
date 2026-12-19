"""Pipeline flowchart (Fig. fig:pipeline): data preparation once, then the same chain for every experiment."""
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).parent))
from style import HALF, MM, save  # noqa: E402

W, H = 2 * HALF / MM, 64.5          # drawing size in mm (full text width)
BW, BH, GAP = 39.0, 23.0, 5.3       # box width / height, horizontal gap
TOP_Y, MID_Y, BASE_Y = 37.5, 5.5, 0.4    # bottom edge of the two rows, baseline of the footnote

fig = plt.figure(figsize=(W * MM, H * MM))
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, W), ylim=(0, H), aspect="equal")
ax.set_axis_off()


def box(x, y, title, body, w=BW, h=BH, fill="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=fill, ec="k", lw=0.7))
    ax.text(x + 1.8, y + h - 1.8, title, fontsize=7, fontweight="bold", va="top", ha="left")
    ax.text(x + 1.8, y + h - 6.0, body, fontsize=6.2, va="top", ha="left", linespacing=1.3)


def arrow(points):
    """Polyline with an arrow head at the last point."""
    xs, ys = zip(*points)
    if len(points) > 2:
        ax.plot(xs[:-1], ys[:-1], color="k", lw=0.7, solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=7,
                                 lw=0.7, color="k", shrinkA=0, shrinkB=0))


col = [i * (BW + GAP) for i in range(4)]

# --- data preparation, once
ax.text(0, TOP_Y + BH + 0.8, "Data preparation (once)", fontsize=7, style="italic", va="bottom")
box(col[0], TOP_Y, "1  SeasFire cube",
    "1° grid, 8-day steps,\n2001–2021\n8 predictors: weather,\nNDVI, population\nTarget: GWIS burned area")
box(col[1], TOP_Y, "2  Preprocessing",
    "log(1+x) of precipitation\nand population\nStandardised on 2002–2017\n+ season (sin, cos): 10 ch.\nTarget: burned at t+1")
box(col[2], TOP_Y, "3  Splits and regions",
    "Train 2002–2017\nValidation 2018\nTest 2019\nLand, Africa, N. America,\nCanada (Natural Earth)")
box(col[3], TOP_Y, "Baselines",
    "Fitted on the training years:\nclimatology, persistence,\npixel-wise LightGBM\n(same inputs, no context)", fill="0.92")
for i in range(2):
    arrow([(col[i] + BW, TOP_Y + BH / 2), (col[i + 1], TOP_Y + BH / 2)])
arrow([(col[2] + BW, TOP_Y + BH / 2), (col[3], TOP_Y + BH / 2)])

# --- every experiment
ax.text(col[0] + BW / 2 + 2.0, MID_Y + BH + 0.8, "Each experiment, 3 seeds", fontsize=7, style="italic", va="bottom")
box(col[0], MID_Y, "4  Training set",
    "Pixels: all, w/o Africa,\nrandom patches, one region\nCrops: natural or balanced\nYears: all, 3 recent,\n3 random, 3 similar, 1")
box(col[1], MID_Y, "5  U-Net training",
    "32×32 crops, half with fire\nBCE + Dice loss, AdamW\n20 000 iterations\n(same for every run)")
box(col[2], MID_Y, "6  Full-grid prediction",
    "32-px windows, central\n16 px kept\nVal 2018, test 2019\n(and training years)")
box(col[3], MID_Y, "7  Evaluation",
    "AUPRC; F1 at the threshold\nchosen on 2018\nGlobal and per region\nMean ± std over seeds")
for i in range(3):
    arrow([(col[i] + BW, MID_Y + BH / 2), (col[i + 1], MID_Y + BH / 2)])

# 3 -> 4: down from the splits, left above the second row, down into the training set
y_mid = TOP_Y - 2.0   # above the label of the second row
x3 = col[2] + BW / 2
arrow([(x3, TOP_Y), (x3, y_mid), (col[0] + BW / 2, y_mid), (col[0] + BW / 2, MID_Y + BH)])
# baselines -> evaluation (same metrics)
arrow([(col[3] + BW / 2, TOP_Y), (col[3] + BW / 2, MID_Y + BH)])

ax.text(W / 2, BASE_Y, "Every model is scored with the same masks, splits and metrics; "
        "only the training pixels, crops or years change between experiments.",
        fontsize=6.2, style="italic", ha="center", va="bottom")
warnings.filterwarnings("ignore", message="This figure includes Axes")  # one full-figure axes
save(fig, __file__)
