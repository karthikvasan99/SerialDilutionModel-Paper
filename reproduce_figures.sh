#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "1. Reproducing Figure 1 empirical panels (Venturelli et al., K=8 best seed 116)..."
"$PYTHON_BIN" src/venturelli_figure.10.py

echo "2. Reproducing Figure 2 (Jin et al., zero-shot Plain Agar, K=4 best seed 105)..."
"$PYTHON_BIN" src/pollard_figure.10.py

echo "3. Reproducing Figure 3 (Plata et al., cross-host prediction & mechanism, K=3 1:11/1:26+2K best seed 108)..."
"$PYTHON_BIN" src/rumen_figure3.05.py

echo "4. Reproducing Supplementary Figure 1 (Venturelli K-selection CV)..."
"$PYTHON_BIN" src/supp_venturelli_K.py

echo "5. Reproducing Supplementary Figure 2 (Pollard vessel breakdown & contrast ceiling)..."
"$PYTHON_BIN" src/supp_pollard_vessels.py

echo "6. Reproducing Supplementary Figure 3 (Rumen cross-host BC, abundance parity, & enrichment contrast)..."
"$PYTHON_BIN" src/supp_rumen_validation.py

echo "7. Reproducing Supplementary Figure 4 (Rumen competitor counterfactual & cutoff sensitivity)..."
"$PYTHON_BIN" src/supp_rumen_competitors.py

echo "8. Compiling Paper/main.pdf and Paper/supplementary.pdf..."
(cd Paper && bash compile.sh)

echo "Done! All manuscript figures, SI figures, and PDFs built successfully."
