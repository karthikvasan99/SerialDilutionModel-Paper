"""
Generate Publication Figure 1 for Venturelli et al. (Ophelia) Dataset with CV-Validated K=7 Architecture
and Explicit 24-Hour 1:20 Serial Dilution Transfers.

Panel A: Scatter parity plot on Log10 scale (inoculated taxa plotted), reporting linear Pearson r across all 12 taxa
Panel B: Trajectory linear Pearson r (all 12 taxa) vs. Initial Shannon Entropy
Panel C: Trajectory linear Pearson r (all 12 taxa) vs. Mean Bray-Curtis Dissimilarity
Saves Paper/figures/Figure1_Ophelia_ThreePanel_Publication.png at 300 dpi.
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.stats import pearsonr, linregress, t as student_t

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from search_ophelia_heldout_kl import OpheliaByproductODE

device = torch.device('cpu')
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.linewidth'] = 1.3
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['grid.linestyle'] = '--'
plt.rcParams['grid.alpha'] = 0.35

t_colors = ['#2c3e50', '#2980b9', '#16a085', '#e67e22', '#c0392b']
t_labels = ['12 h', '24 h', '36 h', '48 h', '60 h']

test_mat = loadmat(os.path.join(PROJECT_ROOT, 'Data', 'test_data.mat'))['test_data']
test_valid = [
    np.nan_to_num(test_mat[i], nan=0.0)
    for i in range(test_mat.shape[0])
    if not np.isnan(test_mat[i][0]).any() and np.sum(test_mat[i][0]) > 1e-4
]
val_tensor = torch.tensor(np.array(test_valid), dtype=torch.float32, device=device)

ckpt_path = os.path.join(PROJECT_ROOT, 'Data', 'Ophelia_Physical_ODE_Winning_K8.pth')
ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
K = ckpt.get('K', 8)
cw = ckpt.get('c_w', 0.80)
dil = ckpt.get('dilution_factor', 20.0)
dt = ckpt.get('dt', 0.01)
print(f"Loaded checkpoint from {ckpt_path} (K={K}, c_w={cw}, D={dil:.0f}, dt={dt})")

model = OpheliaByproductODE(K=K, max_crossfeed=cw, dilution_factor=dil).to(device)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

with torch.no_grad():
    val_pred = model(val_tensor[:, 0, :], dt=dt)

val_true_np = val_tensor.cpu().numpy()
val_pred_np = val_pred.cpu().numpy()
N_test = val_true_np.shape[0]

features_path = os.path.join(PROJECT_ROOT, 'Data', f'Ophelia_Test_Community_Accuracy_Features_K{K}.csv')
df_features = pd.read_csv(features_path)

lin_traj_r = []
richness_vals = []
for i in range(N_test):
    pres = np.where(val_true_np[i, 0, :] > 0)[0]
    richness_vals.append(len(pres))
    yt_all_i = val_true_np[i, 1:, :].flatten()
    yp_all_i = val_pred_np[i, 1:, :].flatten()
    lin_traj_r.append(pearsonr(yt_all_i, yp_all_i)[0])

lin_traj_r = np.array(lin_traj_r)
richness_vals = np.array(richness_vals)

fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.5), dpi=300)

# PANEL A
axA = axes[0]
te_all_true_inoc, te_all_pred_inoc = [], []
te_all_true_full, te_all_pred_full = [], []

for idx, t_idx in enumerate(range(1, 6)):
    te_all_true_full.append(val_true_np[:, t_idx, :].flatten())
    te_all_pred_full.append(val_pred_np[:, t_idx, :].flatten())

    yt_t, yp_t = [], []
    for i in range(N_test):
        pres = np.where(val_true_np[i, 0, :] > 0)[0]
        yt_t.extend(val_true_np[i, t_idx, pres])
        yp_t.extend(val_pred_np[i, t_idx, pres])
    yt_t = np.array(yt_t)
    yp_t = np.array(yp_t)
    te_all_true_inoc.append(yt_t)
    te_all_pred_inoc.append(yp_t)

    axA.scatter(yt_t, yp_t, color=t_colors[idx], alpha=0.45, s=32, edgecolors='none', label=f'$t = {t_labels[idx]}$', zorder=3)

vt_full_flat = np.concatenate(te_all_true_full)
vp_full_flat = np.concatenate(te_all_pred_full)
vt_inoc_flat = np.concatenate(te_all_true_inoc)
vp_inoc_flat = np.concatenate(te_all_pred_inoc)

r_lin_all12, _ = pearsonr(vt_full_flat, vp_full_flat)
r_lin_inoc, _ = pearsonr(vt_inoc_flat, vp_inoc_flat)

axA.plot([1e-5, 2.0], [1e-5, 2.0], 'k--', lw=2.0, alpha=0.8, label='$y = x$', zorder=2)
axA.set_xscale('log')
axA.set_yscale('log')
axA.set_xlim(1e-5, 2.0)
axA.set_ylim(1e-5, 2.0)
axA.set_xlabel('Observed Abundance', fontsize=16, fontweight='bold')
axA.set_ylabel('Predicted Abundance', fontsize=16, fontweight='bold')
axA.tick_params(axis='both', which='major', labelsize=13)

badge_A = f"Pearson $r = {r_lin_all12:.3f}$\n$N = {len(vt_full_flat):,}$ (all taxa)"
axA.text(0.05, 0.95, badge_A, transform=axA.transAxes, fontsize=14.5, fontweight='bold',
         verticalalignment='top', bbox=dict(boxstyle='round,pad=0.45', facecolor='#F0F4F8', edgecolor='#2c3e50', alpha=0.92, lw=1.3))
axA.legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.95, edgecolor='#cccccc', fontsize=12)

def plot_linear_ci(ax, x_vals, y_vals):
    """Plot OLS linear fit and exact 95% t-confidence band of the mean response."""
    slope, intercept, r_val, p_val, _ = linregress(x_vals, y_vals)
    n = len(x_vals)
    x_mean = np.mean(x_vals)
    ssx = np.sum((x_vals - x_mean) ** 2)
    s_res = np.sqrt(np.sum((y_vals - (slope * x_vals + intercept)) ** 2) / (n - 2))
    t_crit = float(student_t.ppf(0.975, df=n - 2))
    x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
    y_line = slope * x_line + intercept
    y_err = t_crit * s_res * np.sqrt(1.0 / n + (x_line - x_mean) ** 2 / ssx)
    ax.plot(x_line, y_line, color='#2c3e50', linestyle='--', lw=2.2, zorder=4, label='Linear Fit')
    ax.fill_between(x_line, y_line - y_err, y_line + y_err, color='#2c3e50', alpha=0.15, zorder=2)
    return r_val, p_val


# PANEL B
axB = axes[1]
x_shannon = df_features['Initial_Shannon_H'].values
y_traj_r = lin_traj_r

axB.scatter(x_shannon, y_traj_r, color='#2980b9', s=78, edgecolors='black', linewidth=0.8, alpha=0.85, zorder=3)
r_b, p_b = plot_linear_ci(axB, x_shannon, y_traj_r)

badge_B = f"Pearson $r = {r_b:+.3f}$\n($p = {p_b:.3f}$)"
axB.text(0.95, 0.06, badge_B, transform=axB.transAxes, fontsize=15, fontweight='bold',
         ha='right', va='bottom', bbox=dict(boxstyle='round,pad=0.45', facecolor='#F8F9FA', edgecolor='#cccccc', alpha=0.92, lw=1.3))
axB.set_xlabel('Shannon Entropy', fontsize=16, fontweight='bold')
axB.set_ylabel('Trajectory Pearson Correlation', fontsize=16, fontweight='bold')
axB.tick_params(axis='both', which='major', labelsize=13)
axB.set_ylim(0.38, 1.05)

# PANEL C
axC = axes[2]
x_dist = df_features['Mean_Bray_Curtis'].values
scC = axC.scatter(x_dist, y_traj_r, c=richness_vals, cmap='plasma', s=78, edgecolors='black', linewidth=0.8, alpha=0.88, zorder=3)
r_c, p_c = plot_linear_ci(axC, x_dist, y_traj_r)

badge_C = f"Pearson $r = {r_c:+.3f}$\n($p = {p_c:.3f}$)"
axC.text(0.05, 0.08, badge_C, transform=axC.transAxes, fontsize=15, fontweight='bold',
         verticalalignment='bottom', bbox=dict(boxstyle='round,pad=0.45', facecolor='#F8F9FA', edgecolor='#cccccc', alpha=0.92, lw=1.3))
axC.set_xlabel('Bray-Curtis Dissimilarity', fontsize=16, fontweight='bold')
axC.set_ylabel('Trajectory Pearson Correlation', fontsize=16, fontweight='bold')
axC.tick_params(axis='both', which='major', labelsize=13)
axC.set_ylim(0.38, 1.05)

cbarC = fig.colorbar(scC, ax=axC, pad=0.03, shrink=0.92)
cbarC.set_label('Species Richness ($S$)', fontsize=15, fontweight='bold')
cbarC.ax.tick_params(labelsize=13)

plt.tight_layout()
out_fig = os.path.join(PROJECT_ROOT, 'Paper', 'figures', 'Figure1_Ophelia_ThreePanel_Publication.png')
plt.savefig(out_fig, dpi=300, bbox_inches='tight')
print(f"Panel A Linear r (all 12 taxa, N={len(vt_full_flat)}): {r_lin_all12:.4f} | Linear r (inoculated, N={len(vt_inoc_flat)}): {r_lin_inoc:.4f}")
print(f"Panel B Trajectory Linear r vs Shannon H: r={r_b:+.4f}, p={p_b:.4f}")
print(f"Panel C Trajectory Linear r vs Bray-Curtis: r={r_c:+.4f}, p={p_c:.4f}")
print(f"Saved publication-quality 3-panel figure to: {out_fig}")
