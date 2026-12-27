"""LaTeX tables built from results/metrics/ and report/analysis/extra_analysis.json (standard library only)."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

FIG = Path(__file__).resolve().parent
ROOT = FIG.parents[1]
X = json.loads((FIG.parent / "analysis" / "extra_analysis.json").read_text())
REG = ("global", "africa", "north_america", "canada")
HEAD = ("Global", "Africa", "N. America", "Canada")


def runs(run, split, region, metric):
    out = []
    for p in sorted((ROOT / "results" / "metrics" / run).glob("seed*.csv")):
        out += [float(r[metric]) for r in csv.DictReader(p.open()) if r["split"] == split and r["region"] == region]
    return out


def pm(v, sd=None):
    sd = sd if sd is not None else (stdev(v) if len(v) > 1 else 0)
    m = v if isinstance(v, float) else mean(v)
    return f"{m:.3f}" + (f"\\,{{\\scriptsize$\\pm${sd:.3f}}}" if sd else "")


def write(name, spec, head, rows):
    lines = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule", *head, r"\midrule",
             *(r if r.startswith("\\") else r + r" \\" for r in rows), r"\bottomrule", r"\end{tabular}"]
    (FIG / f"{name}.tex").write_text("\n".join(lines) + "\n")
    print(f"saved {name}.tex")


# --- paired differences to E0
def diff(d):
    s = f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]".replace("-", "\\textminus ")
    return s if d["lo"] * d["hi"] > 0 else rf"\textcolor{{black!55}}{{{s}}}"


rows = [(f"{lab}", k) for lab, k in (("E1 w/o Africa", "no_africa"), ("E2 random removal", "random_removal"),
        ("E3 balanced", "region_balanced"), ("N. America only", "na_only"), ("Africa only", "africa_only"),
        ("E0 + N. America fine-tune", "finetune_na"), ("Climatology", "climatology"), ("Persistence", "persistence"))]
body = [" & ".join([lab, *(diff(X["paired_auprc"][f"{k}-all/{r}"]) for r in REG)]) for lab, k in rows]
body.insert(6, r"\midrule")
write("table_paired", "lcccc", ["Run minus E0 & " + " & ".join(HEAD) + r" \\"], body)

# --- transfer: AUPRC everywhere, F1 in North America with the two thresholds
T = (("E0 all regions", "all"), ("N. America only", "na_only"), ("Africa only", "africa_only"),
     ("E0 + N. America fine-tune", "finetune_na"), ("Climatology", "climatology"))
body = []
for lab, k in T:
    run = ("baselines/" if k == "climatology" else "spatial/") + k
    body.append(" & ".join([lab, *(pm(runs(run, "test", r, "auprc")) for r in ("north_america", "canada", "africa")),
                            pm(runs(run, "test", "north_america", "f1")),
                            pm(*X["f1_na_threshold"][f"{k}/north_america"])]))
body.insert(4, r"\midrule")
write("table_transfer_f1", "lccccc",
      [r"& \multicolumn{3}{c}{AUPRC} & \multicolumn{2}{c}{F1 in N. America, threshold from} \\",
       r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}", r"Run & N. America & Canada & Africa & all land & N. America \\"], body)

# --- train / validation / test
G = (("Climatology", "baselines/climatology"), ("Persistence", "baselines/persistence"),
     ("Pixel-wise LightGBM", "baselines/pixel_lgbm"), ("U-Net E0", "spatial/all"),
     ("U-Net E1 w/o Africa", "spatial/no_africa"), ("U-Net E2 random removal", "spatial/random_removal"),
     ("U-Net E3 balanced", "spatial/region_balanced"), ("U-Net N. America only", "spatial/na_only"))
body = []
for lab, run in G:
    cells = [runs(run, s, r, "auprc") for r in REG for s in ("train", "val", "test")]
    body.append(" & ".join([lab, *(f"{mean(c):.3f}" if c else "--" for c in cells)]))
write("table_splits", "l" + "ccc" * 4,
      ["& " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{h}}}" for h in HEAD) + r" \\",
       "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(4)),
       "Run & " + " & ".join(["Train", "Val", "Test"] * 4) + r" \\"], body)
