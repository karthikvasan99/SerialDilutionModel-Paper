#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "1. Reproducing Figure 1 (Neural ODE Architecture Schematic)..."
"$PYTHON_BIN" "src/figure schematic.py"

echo "2. Reproducing Figure 2 (Venturelli et al., K=7)..."
"$PYTHON_BIN" src/plot_ophelia_three_panel_k4.py

echo "3. Reproducing Figure 3 (Jin et al., Zero-Shot Plain Agar K=5)..."
"$PYTHON_BIN" src/plot_figure2_twopanel.py

echo "4. Reproducing Figure 4 (Plata et al., Livestock Rumen K=3)..."
"$PYTHON_BIN" src/recreate_german_theta_tma_niche_competition.py

echo "5. Reproducing Supplementary Figure S1..."
"$PYTHON_BIN" src/plot_german_appendix_resource_allocation.py

echo "6. Compiling Paper PDF..."
(cd Paper && ./compile.sh)

echo "Done! All manuscript figures and Paper/main.pdf built successfully."
