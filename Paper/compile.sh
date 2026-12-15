#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "Compiling main.tex..."
pdflatex -interaction=nonstopmode main.tex >/dev/null
bibtex main
pdflatex -interaction=nonstopmode main.tex >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null

echo "Compiling supplementary.tex..."
pdflatex -interaction=nonstopmode supplementary.tex >/dev/null
pdflatex -interaction=nonstopmode supplementary.tex >/dev/null

echo "Build complete: Paper/main.pdf and Paper/supplementary.pdf generated successfully."
