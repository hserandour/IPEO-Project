#!/bin/sh
# Build the report: report.tex -> report.pdf. The result figures and tables (figures/*.pdf,
# figures/table_*.tex) are written by notebooks/06_figures_for_report.ipynb from results/metrics/;
# any extra figures/*.py script is run first. Needs a TeX distribution (pdflatex).
# Run from anywhere: sh report/build.sh
set -e
cd "$(dirname "$0")"
for f in figures/*.py; do [ "$(basename "$f")" = style.py ] || [ ! -e "$f" ] || PYTHONDONTWRITEBYTECODE=1 python3 "$f"; done
for i in 1 2 3; do  # extra passes resolve the contents, references and page count
  pdflatex -interaction=batchmode -halt-on-error report.tex >/dev/null || { tail -20 report.log; exit 1; }
done
rm -f report.aux report.log report.out report.toc
echo "built report.pdf ($(pdfinfo report.pdf 2>/dev/null | awk '/Pages/{print $2}') pages)"
