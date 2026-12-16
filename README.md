# Low-Dimensional Neural ODEs Forecast Microbiome Assembly and Explain Interventions

Code, preprocessed data, locked 20-seed checkpoints, and LaTeX manuscript sources accompanying the paper:

> **Low-dimensional neural ODEs forecast microbiome assembly and explain interventions**  
> Karthik Srinivasan, Michael Chung, Germán Plata, and Purushottam Dixit

## Repository Structure

```text
.
├── Data/                   # Preprocessed benchmark datasets, CV search tables, and 20-seed checkpoints
├── Paper/                  # Manuscript LaTeX sources (main.tex, supplementary.tex, sections/, figures/)
├── src/                    # Model definitions, CV searches, 20-seed training, and plotting scripts
├── requirements.txt        # Python package requirements
└── reproduce_figures.sh    # End-to-end verification script for manuscript/SI figures and PDFs
```

## Environment Setup

```bash
pip install -r requirements.txt
```

All commands below assume execution from the `paper_release` root (`python3 src/...`). Training and batched shuffle controls run on CPU or CUDA GPU automatically.

## Quick Verification (Reproduce All Figures & PDFs)

To regenerate the main-text empirical figures (**Figs. 1d–g, 2, 3**), all four Supplementary Figures (**S1–S4**), and compile `Paper/main.pdf` and `Paper/supplementary.pdf` from the included 20-seed checkpoints:

```bash
bash reproduce_figures.sh
```

## Benchmark Pipelines (Train from Scratch, $\Delta t = 0.01$)

Across all three datasets, models train across **20 random seeds** (`[42, 101..119]`) with Euler step $\Delta t = 0.01$ and 75% linear teacher-forcing annealing, and select the single representative seed minimizing the non-test selection objective (minimum open-loop training divergence where all non-test trajectories are pooled [Venturelli `seed 116`, Jin `seed 105`]; minimum held-out `30 psi` BRRS validation KL in Plata [`seed 108`]), while using the 20 seeds to verify initialization robustness.

### 1. Combinatorial Gut Assembly — Venturelli et al. (Fig. 1, Fig. S1, Table S1)
- **Data:** `Data/train_data.mat` (102 training consortia), `Data/test_data.mat` (73 held-out consortia), $S=12$ isolates over $t \in [0, 60]\,\text{h}$ with 24-hour $1:20$ serial transfers.
- **5-Fold Cross-Validation ($K \in \{2\dots 8\}, c_w \in \{0.20\dots 0.80\}, \lambda_\alpha \in \{0.0, 10^{-4}, 10^{-3}, 10^{-2}\}$):**
  ```bash
  python3 src/search_ophelia_heldout_kl.py
  ```
  Outputs `Data/Ophelia_HeldOut_KL_5Fold_Search_Results.csv` (112 configs, zero NaNs; selects $K=8, c_w=0.80, \lambda_\alpha=0.0, \text{lr}=0.020$: held-out simplex KL $= 0.1378 \pm 0.0110$ nats).
- **Train 20 Seeds ($K=8$, Select `best_seed = 116`) & $K \in \{2\dots 8\}$ Sweep:**
  ```bash
  python3 src/train_ophelia_20seeds.py
  python3 src/run_ophelia_k_sweep.py
  ```
  Outputs `Data/Ophelia_DualTheta_MultiRun_20Seeds_K8.pt` and `Data/Ophelia_K_Sweep_Test_Accuracy.csv`.
- **Plot Fig. 1d–g and Fig. S1:**
  ```bash
  python3 src/venturelli_figure.10.py
  python3 src/supp_venturelli_K.py
  ```
- **Reproduce 2022 LSTM Benchmark & Supplementary Table 1:**
  ```bash
  python3 src/benchmark_lstm_ophelia.py
  ```
  Compares the `nn.LSTMCell(12, 2048)` (`Data/data_handling_LSTM_cell.ipynb`) and regularized `156`-parameter gLV ODE baselines against the selected $K=8$ NICHE model (`seed 116`) and updates `Data/Ophelia_LSTM_Benchmark_Summary.csv`.

### 2. Spatially Structured Hydrogel Metacommunities — Jin et al. (Fig. 2, Fig. S2)
- **Preprocess Raw Data ($S=50$ prevalent core strains):**
  ```bash
  python3 src/prepare_pollard_averaged_dataset.py
  ```
  Reads `Data/SupplementaryDataS2.csv` and produces `Data/Pollard_Averaged_Vessel_Tensors.pt`.
- **3-Fold Leave-One-Vessel-Out CV (No Carrier + Mucin Agar):**
  ```bash
  python3 src/thorough_loocv_fixed_b0.py
  ```
  Selects $K=4, c_w=0.85, b_{0,\text{init}}=2.0, \lambda_\alpha=2\times 10^{-5}$ ($\Delta t=0.01$, validation KL $= 0.1591 \pm 0.0064$ nats).
- **Train 20 Seeds ($K=4$, Select `best_seed = 105`, Zero-Shot Plain Agar):**
  ```bash
  python3 src/train_pollard_20seeds.py
  ```
  Outputs `Data/Pollard_LOOCV_20Seeds_K4.pt`.
- **Plot Fig. 2 and Fig. S2:**
  ```bash
  python3 src/pollard_figure.10.py
  python3 src/supp_pollard_vessels.py
  ```

### 3. Livestock Rumen Cross-Host Interventions — Plata et al. (Fig. 3, Figs. S3–S4, Table S3)
- **Data:** `Data/German_processed_data.pt` ($12$ trajectories: 2 donors $\times$ 3 media $\times$ 2 pressures [$5\,\text{psi} = 34.5\,\text{kPa}$, $30\,\text{psi} = 207\,\text{kPa}$], $S=74$ core taxa; two-branch $1{:}11$ tube propagation and $1{:}26$ harvest transfer with pressure-specific $+2K$ headspace-gas offset $\Delta_{\text{gas}}$, $\epsilon_{\text{seed}} = 10^{-6}$ from $T_1 \to T_6$).
- **48-Config Coarse Search & 20-Seed Held-Out BRRS 30-psi Selection ($K=3, c_w=0.80, \text{lr}=0.020, \Delta t=0.01$):**
  ```bash
  python3 src/search_german_brrs30psi_5seed_coarse.py
  python3 src/run_german_brrs30psi_cv_11_26_gas2K.py
  ```
  Outputs `Data/German_BRRS30psi_CV_11_26_gas2K.csv` ($b_{0,\mathrm{init}} \in \{0.5, 0.75, 1.0, 1.5\}$, $c_{\mathrm{init}} \in \{5.0, 7.0, 8.0, 10.0\}$, $\lambda_\alpha \in \{0.01, 0.03, 0.05\}$ across 5 seeds) followed by `Data/German_BRRS30psi_CV_11_26_gas2K_20Seeds.csv` across the 20-seed interior grid ($b_{0,\mathrm{init}} \in \{1.0, 1.5, 2.0\}$, $c_{\mathrm{init}} \in \{8.0, 10.0, 12.0\}$, $\lambda_\alpha \in \{0.01, 0.03, 0.05\}$; selects $b_{0,\mathrm{init}} = 1.5, c_{\mathrm{init}} = 10.0, \lambda_\alpha = 0.05$ by minimum non-collapsed 20-seed ensemble held-out 30-psi KL $= 0.8170$, mean $= 0.8738$, $0/20$ collapsed seeds).
- **Train 20 Seeds (`11_26_gas2K`, Select `best_seed = 108` by Held-Out 30-psi KL) & Export Affinities:**
  ```bash
  python3 src/train_german_20seeds.py
  ```
  Outputs `Data/German_11_26_gas2K_20Seeds.pt`, `Data/German_champion_model_params.pt`, and `Data/German_Contrast_Vector_Strain_Affinities.csv`.
- **Plot Fig. 3 and Figs. S3–S4:**
  ```bash
  python3 src/rumen_figure3.05.py
  python3 src/supp_rumen_validation.py
  python3 src/supp_rumen_competitors.py
  ```

## Manuscript Compilation

```bash
cd Paper && bash compile.sh
```
