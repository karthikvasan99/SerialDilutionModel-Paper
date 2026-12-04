# Latent Low-Dimensional Consumer-Resource Dynamics Predict Microbial Assembly and Interventions

Code, preprocessed data, trained model checkpoints, and LaTeX manuscript sources accompanying the paper:

> **Latent low-dimensional consumer-resource dynamics predict microbial assembly and interventions**  
> Karthik Srinivasan, Michael Chung, Germán Plata, and Purushottam Dixit

## Repository Structure

```text
.
├── Data/                   # Preprocessed benchmark datasets, CV search tables, and frozen checkpoints
├── Paper/                  # Manuscript LaTeX sources, compiled PDF, and publication figures
├── src/                    # Model definitions, training, CV, evaluation, and plotting scripts
├── requirements.txt        # Python package requirements
└── reproduce_figures.sh    # End-to-end verification script for manuscript figures and Paper PDF
```

## Environment Setup

```bash
pip install -r requirements.txt
```

All commands below assume execution from the repository root (`python3 src/...`). Model training can run on CPU or CUDA GPU automatically.

## Quick Verification (Reproduce All Paper Figures & PDF)

To regenerate the empirical figures (**Figs. 2–5**), Supplementary Figure **S1**, and compile `Paper/main.pdf` (including **Fig. 1**, model schematic) from the included frozen checkpoints (~20–40 seconds):

```bash
bash reproduce_figures.sh
```

## Benchmark Pipelines (Train from Scratch)

### 1. Combinatorial Gut Assembly — Venturelli et al. (Figure 2, Table S1)
- **Data:** `Data/train_data.mat` (102 training consortia), `Data/test_data.mat` (73 held-out consortia), $S=12$ isolates over $t \in [0, 60]\,\text{h}$ with 24-hour $1:20$ serial transfers.
- **5-Fold Cross-Validation ($K \in \{2\dots 8\}, c_w \in \{0.20\dots 0.80\}, \lambda_\alpha \in \{0.0, 10^{-4}, 10^{-3}, 10^{-2}\}$):**
  ```bash
  python3 src/search_ophelia_heldout_kl.py
  ```
  Outputs `Data/Ophelia_HeldOut_KL_5Fold_Search_Results.csv` (112 configs trained with Generalized KL, Dixit 2020 Eq. B1; selects $K=8, c_w=0.80, \lambda_\alpha=0.0, \text{lr}=0.020$ across 75% every-12h scheduled teacher forcing and Euler $\Delta t = 0.01$: Simplex KL $= 0.1378 \pm 0.0110$ nats, GKL $= 0.1126$, `0/10` Euler stress NaNs).
- **Train Final $K=8$ Ensemble (Min Open-Loop GKL Seed Selection) & Invariance Tests:**
  ```bash
  python3 src/train_ophelia_winning_ensemble.py
  ```
  Outputs `Data/Ophelia_Physical_ODE_Winning_K8.pth`, `Data/Ophelia_Test_Community_Accuracy_Features_K8.csv`, and `Data/Ophelia_DualTheta_MultiRun_10Seeds_K8.pt`.
- **Plot Figure 2:**
  ```bash
  python3 src/plot_ophelia_three_panel_k4.py
  ```
- **Reproduce 2022 LSTM Baseline Comparison (Table S1):**
  ```bash
  python3 src/benchmark_lstm_ophelia.py
  ```
  Reproduces the `nn.LSTMCell(12, 2048)` baseline from `Data/data_handling_LSTM_cell.ipynb` and writes `Data/Ophelia_LSTM_Benchmark_Summary.csv`.

### 2. Spatially Structured Hydrogel Metacommunities — Jin et al. (Figure 3)
- **Preprocess Raw Data ($S=50$ prevalent core strains):**
  ```bash
  python3 src/prepare_pollard_averaged_dataset.py
  ```
  Reads `Data/SupplementaryDataS2.csv` and produces `Data/Pollard_Averaged_Vessel_Tensors.pt`.
- **3-Fold Leave-One-Vessel-Out CV (No Carrier + Mucin Agar):**
  ```bash
  python3 src/thorough_loocv_fixed_b0.py
  ```
  Enforces additive mucin capacity ($R_0^{\text{mucin}} = R_0^{\text{base}} + \text{softplus}(a_\delta)$) and selects $K=4, c_w=0.85, b_{0,\text{init}}=2.0, \lambda_\alpha=2\times 10^{-5}$ (unified Euler $\Delta t=0.01$, learnable $B_0$ & $\log c$, $1:15{,}000$ No-Carrier dilution, $20\%$ bead-only carrier transfer into fresh medium with no $\mathbf{\Theta}$ or $W$ penalty; validation KL $= 0.1591 \pm 0.0064$ nats; `Data/LOOCV_StrainSpecific_FixedB0_Search.csv`).
- **Train Frozen Zero-Shot Model (5-Seed Min-Loss Ensemble) & Evaluate Unseen Plain Agar:**
  ```bash
  python3 src/train_and_plot_loocv_winner_figure2.py
  python3 src/plot_figure2_twopanel.py
  ```
  Produces `Data/Winning_LOOCV_ModularCRM_K4.pt`, summary CSVs, and `Paper/figures/Figure2_PlainAgar_ZeroShot_Transfer.png`.
- **Train Joint All-Condition Model (for Strain Trait $\mathbf{\Theta}$ Genome Mapping):**
  ```bash
  python3 src/train_joint_all_pollard_k4.py
  ```
  Exports `Data/Joint_AllConditions_ModularCRM_K4.pt`, `Data/Pollard_Joint_AllConditions_Theta_K4.csv`, and `Data/Pollard_Joint_AllConditions_FitSummary_K4.csv`.

### 3. Livestock Rumen Cross-Host Interventions — Plata et al. (Figures 4–5, Fig. S1)
- **Data:** `Data/German_processed_data.pt` ($12$ trajectories: 2 donors $\times$ 3 media $\times$ 2 pressures, quality-filtered to $S=74$ core taxa non-zero at $T_1$ in at least one Cow OSU trajectory; $D=500$ passaging with $\epsilon_{\text{seed}} = 10^{-6}$ from $T_1 \to T_6$).
- **Train Cow OSU $K=3, c_w=0.80$ Ensemble & Export Checkpoints / 5-bar Contrast Projections:**
  ```bash
  python3 src/analyze_german_contrast_vectors.py
  ```
  Outputs `Data/German_champion_model_params.pt` and `Data/German_Contrast_Vector_Strain_Affinities.csv`.
- **5-Seed Cow BRRS 30-bar Validation Grid Search ($K \in \{2,3,4\} \times c_w \in \{0.20 \dots 0.80\}$):**
  ```bash
  python3 src/run_german_brrs30bar_cv_unified.py
  ```
  Outputs `Data/German_BRRS30bar_CV_Unified_D500.csv` (selects $K=3, c_w=0.80, \text{lr}=0.015, \lambda_\alpha=0.0$; ensemble KL $= 0.7111$ nats, individual-seed mean $= 0.7969 \pm 0.0379$ nats).
- **Plot Figures 4–5 and Supplementary Figure S1:**
  ```bash
  python3 src/plot_german_crosshost_prediction.py
  python3 src/plot_german_competitor_mechanism.py
  python3 src/plot_german_appendix_resource_allocation.py
  ```

## Manuscript Compilation

```bash
cd Paper && bash compile.sh
```
