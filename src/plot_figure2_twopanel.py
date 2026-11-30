"""
Generate Publication Figure 3 (1-row 3-panel) for Pollard (Jin et al.) Dataset
Uses strictly zero-shot 3-fold LOOCV Winner (Winning_LOOCV_ModularCRM_K5.pt; K=5, c_w=0.75, learnable B0 & log_c)
Panel a: Experimental carrier metacommunity protocol schematic (passaging + exchange/sequencing)
Panel b: Zero-shot parity plotted in Log10 Scale, reporting linear-scale Pearson r
Panel c: Passage-by-passage predictive fidelity (P1 to P6) in linear Pearson r with Inoculum Null
Saves to Paper/figures/Figure2_PlainAgar_ZeroShot_Transfer.png
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import pearsonr
import shutil

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
ARTIFACT_DIR = '/home/karthik/.gemini/antigravity-cli/brain/d9158df9-e2d4-40ea-b5ee-83194049b143'
PAPER_FIG_DIR = os.path.join(PROJECT_ROOT, 'Paper', 'figures')

device = torch.device('cpu')
print(f"Using compute device: {device}", flush=True)

# 1. Load Data
data_path = os.path.join(PROJECT_ROOT, 'Data', 'Pollard_Averaged_Vessel_Tensors.pt')
data = torch.load(data_path, map_location=device, weights_only=False)

plain_c_tensor = data['plain_c_tensor'].to(device) # (3, 6, 50)
plain_s_tensor = data['plain_s_tensor'].to(device) # (3, 6, 50)
strains = data['strains']

# Load inoculum P0
df_s2 = pd.read_csv(os.path.join(PROJECT_ROOT, 'Data', 'SupplementaryDataS2.csv'))
sums = df_s2.groupby(['sampleType', 'passage', 'replicate'])['Read_Fraction'].sum()
df_s2['Relative_Abundance'] = df_s2['Read_Fraction'] / 100.0 if sums.mean() > 50 else df_s2['Read_Fraction']
inoc = df_s2[df_s2['sampleType'] == 'inoculum'].pivot_table(index='replicate', columns='Strain_Name', values='Relative_Abundance', fill_value=0.0).reindex(columns=strains, fill_value=0.0)
inoc_norm = inoc.div(inoc.sum(axis=1), axis=0)
p0 = torch.tensor(inoc_norm.mean(axis=0).values, dtype=torch.float32, device=device).unsqueeze(0).expand(3, -1)

# Import strictly blind LOOCV-selected model architecture & schematic panel drawers
sys.path.append(SCRIPT_DIR)
from thorough_loocv_fixed_b0 import ModularCRM
from pollard_metacommunity_schematic_mockup import draw_combined_schematic

# Load 100% zero-shot LOOCV winner checkpoint
ckpt_path = os.path.join(PROJECT_ROOT, 'Data', 'Winning_LOOCV_ModularCRM_K5.pt')
ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
model = ModularCRM(
    N=50, K=ckpt['K'], c_w=ckpt['c_w'], b0_val=ckpt.get('b0_val', 2.00)
).to(device)
model.load_state_dict(ckpt['state_dict'])
model.eval()
print(f"Loaded {ckpt_path} (K={ckpt['K']}, c_w={ckpt['c_w']}, b0={ckpt['b0_val']})")

with torch.no_grad():
    pred_pl_c, pred_pl_s = model.forward_carrier(p0, is_mucin=False, tf_ratio=0.0)

obs_s = plain_s_tensor.cpu().numpy() # (3, 6, 50)
pred_s = pred_pl_s.cpu().numpy()     # (3, 6, 50)
obs_c = plain_c_tensor.cpu().numpy() # (3, 6, 50)
pred_c = pred_pl_c.cpu().numpy()     # (3, 6, 50)

flat_obs_s = obs_s.flatten()
flat_pred_s = pred_s.flatten()
flat_obs_c = obs_c.flatten()
flat_pred_c = pred_c.flatten()

# Linear correlations (primary metric)
r_s_lin, _ = pearsonr(flat_obs_s, flat_pred_s)
r_c_lin, _ = pearsonr(flat_obs_c, flat_pred_c)
r_comb_lin, _ = pearsonr(np.concatenate([flat_obs_s, flat_obs_c]), np.concatenate([flat_pred_s, flat_pred_c]))

print(f"Overall Linear Pearson: Sup={r_s_lin:.4f}, Car={r_c_lin:.4f}, Comb={r_comb_lin:.4f}")

# Compute per-passage Linear Pearson r metrics
p0_np = p0.mean(dim=0).cpu().numpy()
passages = [f'P{p+1}' for p in range(6)]
per_passage_lin = []

for p in range(6):
    os_p, prs_p = obs_s[:, p, :].flatten(), pred_s[:, p, :].flatten()
    oc_p, prc_p = obs_c[:, p, :].flatten(), pred_c[:, p, :].flatten()
    otot_p = np.concatenate([os_p, oc_p])
    prtot_p = np.concatenate([prs_p, prc_p])
    
    null_p = np.concatenate([np.tile(p0_np, (3, 1)).flatten(), np.tile(p0_np, (3, 1)).flatten()])
    
    r_s_p = pearsonr(os_p, prs_p)[0]
    r_c_p = pearsonr(oc_p, prc_p)[0]
    r_comb_p = pearsonr(otot_p, prtot_p)[0]
    r_null_p = pearsonr(otot_p, null_p)[0]
    
    per_passage_lin.append({
        'Passage': passages[p],
        'Supernatant_r': r_s_p,
        'Carrier_r': r_c_p,
        'Combined_r': r_comb_p,
        'Null_Comb_r': r_null_p
    })

df_lin_passage = pd.DataFrame(per_passage_lin)
print("Per-Passage Linear Pearson r:")
print(df_lin_passage)

# 2. Styling
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['mathtext.fontset'] = 'dejavusans'
plt.rcParams['axes.linewidth'] = 1.3
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['grid.linestyle'] = '--'
plt.rcParams['grid.alpha'] = 0.35

# Color definitions
col_sup = '#2980b9'    # Deep Blue for supernatant
col_car = '#e67e22'    # Warm Amber for carrier biofilm
col_comb = '#27ae60'   # Green for combined
col_null = '#2c3e50'   # Charcoal for static inoculum null

fig = plt.figure(figsize=(21.5, 6.8), dpi=300)
fig.patch.set_facecolor('white')

# 1-row x 3-panel layout: schematic (a) | parity scatter (b) | per-passage correlation (c)
ax_a = fig.add_axes([0.015, 0.040, 0.365, 0.880])
draw_combined_schematic(ax_a)
fig.text(0.012, 0.942, 'a', fontsize=24, fontweight='bold', color='#182230', va='bottom', ha='left')

gs_plots = gridspec.GridSpec(
    1, 2, figure=fig,
    left=0.435, right=0.990, bottom=0.130, top=0.905,
    wspace=0.22
)
ax1 = fig.add_subplot(gs_plots[0, 0])
ax2 = fig.add_subplot(gs_plots[0, 1])

# =========================================================================
# PANEL b: Zero-shot Parity in Log10 Scale, reporting Linear Pearson r
# =========================================================================
fig.text(0.398, 0.942, 'b', fontsize=24, fontweight='bold', color='#182230', va='bottom', ha='left')
line_id = ax1.plot([1e-6, 1.0], [1e-6, 1.0], 'k--', lw=2.2, alpha=0.8, label='$y = x$', zorder=2)[0]

sc_s = ax1.scatter(flat_obs_s, flat_pred_s, color=col_sup, alpha=0.50, s=42, edgecolors='none',
                   label=f'Supernatant (Pearson $r = {r_s_lin:.3f}$)', zorder=3)
sc_c = ax1.scatter(flat_obs_c, flat_pred_c, color=col_car, alpha=0.50, s=42, edgecolors='none',
                   label=f'Carrier Biofilm (Pearson $r = {r_c_lin:.3f}$)', zorder=3)

ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.set_xlim(1e-6, 1.0)
ax1.set_ylim(1e-6, 1.0)
ax1.set_xlabel('Observed Abundance', fontsize=18.0, fontweight='bold')
ax1.set_ylabel('Predicted Abundance', fontsize=18.0, fontweight='bold')
ax1.tick_params(axis='both', which='major', labelsize=14.5)

ax1.legend(handles=[sc_s, sc_c, line_id],
           labels=[f'Supernatant ($r = {r_s_lin:.3f}$)',
                   f'Carrier Biofilm ($r = {r_c_lin:.3f}$)',
                   '$y = x$'],
           loc='upper left', frameon=True, facecolor='white', framealpha=0.94,
           edgecolor='#cccccc', fontsize=14.0)

# =========================================================================
# PANEL c: Passage-by-Passage Predictive Fidelity (P1 to P6) in Linear Pearson r
# =========================================================================
fig.text(0.695, 0.942, 'c', fontsize=24, fontweight='bold', color='#182230', va='bottom', ha='left')
x = np.arange(len(passages))
width = 0.24

rects1 = ax2.bar(x - width, df_lin_passage['Supernatant_r'], width, label='Supernatant',
                 color=col_sup, alpha=0.88, edgecolor='black', lw=0.8, zorder=3)
rects2 = ax2.bar(x, df_lin_passage['Carrier_r'], width, label='Carrier Biofilm',
                 color=col_car, alpha=0.88, edgecolor='black', lw=0.8, zorder=3)
rects3 = ax2.bar(x + width, df_lin_passage['Combined_r'], width, label='Combined',
                 color=col_comb, alpha=0.88, edgecolor='black', lw=0.8, zorder=3)

line_null = ax2.plot(x, df_lin_passage['Null_Comb_r'], color=col_null, linestyle=':', lw=2.4, marker='x',
                     ms=9, markeredgewidth=2.2, label='Static Inoculum Null ($p_0$)', zorder=4)[0]

ax2.axhline(0, color='gray', linestyle='-', lw=0.8, zorder=2)
ax2.set_xticks(x)
ax2.set_xticklabels(passages, fontsize=14.5, fontweight='bold')
ax2.set_xlabel('Serial Dilution Passage', fontsize=18.0, fontweight='bold')
ax2.set_ylabel('Pearson Correlation', fontsize=18.0, fontweight='bold')
ax2.set_ylim(-0.08, 1.24)
ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax2.tick_params(axis='both', which='major', labelsize=14.5)
ax2.grid(True, linestyle='--', alpha=0.35, axis='y')

ax2.legend(handles=[rects1, rects2, rects3, line_null],
           labels=['Supernatant', 'Carrier Biofilm', 'Combined', 'Static Inoculum Null ($p_0$)'],
           loc='upper left', ncol=2, frameon=True, facecolor='white', framealpha=0.94,
           edgecolor='#cccccc', fontsize=13.5, columnspacing=0.9)

# Save figures
out_paper = os.path.join(PAPER_FIG_DIR, 'Figure2_PlainAgar_ZeroShot_Transfer.png')
out_artifact = os.path.join(ARTIFACT_DIR, 'Figure2_PlainAgar_ZeroShot_Transfer.png')
out_opt_artifact = os.path.join(ARTIFACT_DIR, 'Figure2_PlainAgar_OptimalCRM_Predictions.png')

fig.savefig(out_paper, dpi=300, bbox_inches='tight', pad_inches=0.08, facecolor='white')
fig.savefig(out_artifact, dpi=300, bbox_inches='tight', pad_inches=0.08, facecolor='white')
fig.savefig(out_opt_artifact, dpi=300, bbox_inches='tight', pad_inches=0.08, facecolor='white')
plt.close(fig)

print(f"Saved publication-quality 1x3 figure to: {out_paper}")
