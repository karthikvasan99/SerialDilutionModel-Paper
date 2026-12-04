#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "1. Reproducing Figure 1 (Neural ODE Architecture Schematic)..."
"$PYTHON_BIN" "src/figure schematic.py"

echo "2. Reproducing Figure 2 (Venturelli et al., K=8)..."
"$PYTHON_BIN" src/plot_ophelia_three_panel_k4.py

echo "3. Reproducing Figure 3 (Jin et al., Zero-Shot Plain Agar K=4)..."
"$PYTHON_BIN" src/plot_figure2_twopanel.py

echo "4. Reproducing Figure 4 (Plata et al., Cross-Host Zero-Shot Prediction K=3)..."
"$PYTHON_BIN" src/plot_german_crosshost_prediction.py

echo "5. Reproducing Figure 5 (Plata et al., Contrast-Defined Competitor Mechanism K=3)..."
"$PYTHON_BIN" src/plot_german_competitor_mechanism.py

echo "6. Reproducing Supplementary Figure S1..."
"$PYTHON_BIN" src/plot_german_appendix_resource_allocation.py

echo "7. Compiling Paper PDF..."
(cd Paper && ./compile.sh)

echo "Done! All manuscript figures and Paper/main.pdf built successfully."
