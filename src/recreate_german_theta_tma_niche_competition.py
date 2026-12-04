"""
Generate Publication Figure 4 for Plata et al. (BiomEdit Rumen Dataset, K=3, D=500, eps_seed=1e-6)
Styled consistently in compact Nature/Science style (170 mm x 64 mm, DejaVu Sans 7 pt, open spines):
(a) Cross-host prediction of Methanomicrobium sp. (T1 -> T6, 5 bar) across Cow OSU & unseen Cow BRRS
(b) Within-condition total competition faced z(C_total) across 74 core taxa + inset T6 vs z(C_total)
(c) Learned 5-bar chemical niche trade-off (theta_i^MeOH vs theta_i^TMA, colored by theta_i^H2:CO2) with 95% OLS band
Saves to Paper/figures/German_Theta_TMA_Niche_Competition.{png,pdf} (and DirectionSpecific variant if requested).
"""

import os
import torch
import numpy as np
import scipy.stats as stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
PAPER_FIG_DIR = os.path.join(PROJECT_ROOT, 'Paper', 'figures')
os.makedirs(PAPER_FIG_DIR, exist_ok=True)

# 1. Load frozen checkpoint and compute 5-bar contrast projections
params_path = os.path.join(PROJECT_ROOT, 'Data', 'German_champion_model_params.pt')
params = torch.load(params_path, map_location='cpu', weights_only=False)
Theta_t = params['Theta']
W_t = params['W']
alpha_t = params['alpha']
R0_t = params['R0_table']
B0_t = params['B0']
c_t = params.get('c', torch.tensor(1.0))
DILUTION_FACTOR = float(params.get('dilution_factor', 500.0))
EPS_SEED = float(params.get('eps_seed', 1e-6))
DT = float(params.get('dt', 0.01))
ENS_PREDS = params.get('ensemble_preds', None)

Theta = Theta_t.numpy()
R0_table = R0_t.numpy()
strains_81 = params['strains_81']
N = len(strains_81)

r_basal = R0_table[0]
delta_meoh_5b = R0_table[2] - r_basal
delta_tma_5b = R0_table[4] - r_basal
v_meoh = delta_meoh_5b / np.linalg.norm(delta_meoh_5b)
v_tma = delta_tma_5b / np.linalg.norm(delta_tma_5b)
u_h2co2 = r_basal / np.linalg.norm(r_basal)

proj_meoh = Theta @ v_meoh
proj_tma = Theta @ v_tma
proj_h2co2 = Theta @ u_h2co2

# 2. Load preprocessed trajectory data (S=74)
data_path = os.path.join(PROJECT_ROOT, 'Data', 'German_processed_data.pt')
raw_data = torch.load(data_path, weights_only=False)
raw_traj = torch.stack(list(raw_data['trajectories'].values()), dim=0)

peaks = raw_traj.amax(dim=(0, 1))
mask_1pct = peaks >= 0.01
data_91 = raw_traj[:, :, mask_1pct]

shared_mask = (data_91[:6].sum(dim=(0, 1)) > 0) & (data_91[6:].sum(dim=(0, 1)) > 0)
raw_81 = data_91[:, :, shared_mask]
rel_81 = raw_81 / raw_81.sum(dim=-1, keepdim=True)
osu_t1_mask = (rel_81[6:, 0, :] > 0).any(dim=0)
raw_74 = raw_81[:, :, osu_t1_mask]
rel_raw = raw_74 / raw_74.sum(dim=-1, keepdim=True)

floored_data = rel_raw
floored_np = rel_raw.numpy()
target_idx = 0  # Methanomicrobium sp.


def simulate_condition_trajectory(cond_idx):
    if ENS_PREDS is not None:
        return ENS_PREDS[cond_idx].numpy()
    N_curr = floored_data[cond_idx:cond_idx + 1, 0, :] * B0_t
    R0 = R0_t[cond_idx % 6:cond_idx % 6 + 1]
    R_prev = R0
    preds = []
    inv_D = 1.0 / DILUTION_FACTOR
    fresh_frac = (DILUTION_FACTOR - 1.0) / DILUTION_FACTOR
    n_steps = int(round(1.0 / DT))
    Th_t = Theta_t.t()
    with torch.no_grad():
        for p in range(1, 6):
            N_t = torch.clamp(N_curr * inv_D, min=0.0) + EPS_SEED * (B0_t * inv_D)
            R_t = (R_prev * inv_D + fresh_frac * R0) if p > 1 else R0
            for _ in range(n_steps):
                N_t = torch.clamp(N_t, min=0.0)
                R_t = torch.clamp(R_t, min=0.0)
                dN = N_t * torch.matmul(R_t, Th_t) - alpha_t * (N_t * N_t)
                flux = c_t * R_t * torch.matmul(N_t, Theta_t)
                dR = -flux + torch.matmul(flux, W_t)
                N_t = N_t + DT * dN
                R_t = R_t + DT * dR
            N_final = torch.clamp(N_t, min=0.0)
            R_prev = torch.clamp(R_t, min=0.0)
            preds.append(N_final / (N_final.sum(dim=-1, keepdim=True) + 1e-12))
            N_curr = N_final
    return torch.cat(preds, dim=0).numpy()


def fitband(axx, xv, yv):
    sl, ic, _, _, _ = stats.linregress(xv, yv)
    n = len(xv)
    xm = xv.mean()
    ssx = ((xv - xm) ** 2).sum()
    sres = np.sqrt(((yv - (sl * xv + ic)) ** 2).sum() / (n - 2))
    tc = stats.t.ppf(0.975, n - 2)
    xl = np.linspace(xv.min(), xv.max(), 100)
    yl_ = sl * xl + ic
    er = tc * sres * np.sqrt(1 / n + (xl - xm) ** 2 / ssx)
    axx.fill_between(xl, yl_ - er, yl_ + er, color='#d9d9d9', lw=0, zorder=1)
    axx.plot(xl, yl_, color='#7a7a7a', lw=0.8, ls=(0, (3, 2)), zorder=2)


def generate_figure(comp_type="total"):
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 7,
        'axes.linewidth': 0.6,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.major.size': 2.5,
        'ytick.major.size': 2.5,
        'xtick.minor.size': 1.5,
        'ytick.minor.size': 1.5,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'pdf.fonttype': 42,
    })

    fig, axes = plt.subplots(1, 3, figsize=(170 / 25.4, 65 / 25.4), gridspec_kw=dict(width_ratios=[1.05, 1.15, 1.05]))
    ax1, ax2, ax3 = axes

    # =========================================================================
    # Panel (a): Cross-Host Prediction of Methanomicrobium sp. (5 bar)
    # =========================================================================
    cases_a = ["OSU\n+MeOH", "OSU\n+TMA", "BRRS\n+MeOH", "BRRS\n+TMA"]
    eval_cases_idx = [8, 10, 2, 4]
    obs_t1_cases = floored_np[eval_cases_idx, 0, target_idx] * 100
    obs_t6_cases = floored_np[eval_cases_idx, -1, target_idx] * 100
    x_pred_t6 = np.array([simulate_condition_trajectory(c_idx)[-1, target_idx] * 100.0 for c_idx in eval_cases_idx])
    print("Simulated T6 Methanomicrobium (%):", np.round(x_pred_t6, 2))

    x_a = np.arange(len(cases_a)) * 1.15
    bar_w = 0.27
    y_floor = 0.1

    h_t1 = np.maximum(obs_t1_cases - y_floor, 0.0)
    h_obs = np.array([max(obs_t6_cases[0] - y_floor, 0.0), max(obs_t6_cases[1] - y_floor, 0.0), 0.0, max(obs_t6_cases[3] - y_floor, 0.0)])
    h_pred = np.maximum(x_pred_t6 - y_floor, 0.0)

    ax1.bar(x_a - bar_w, h_t1, width=bar_w, bottom=y_floor, color='#bdbdbd', edgecolor='white', lw=0.4, label='Measured $T_1$', zorder=3)
    ax1.bar(x_a, h_obs, width=bar_w, bottom=y_floor, color='#4d4d4d', edgecolor='white', lw=0.4, label='Measured $T_6$', zorder=3)
    ax1.bar(x_a[:2] + bar_w, h_pred[:2], width=bar_w, bottom=y_floor, color='#2f7fb8', edgecolor='white', lw=0.4, label='NICHE fit ($T_6$)', zorder=3)
    ax1.bar(x_a[2:] + bar_w, h_pred[2:], width=bar_w, bottom=y_floor, color='#e67e22', edgecolor='white', lw=0.4, label='NICHE zero-shot ($T_6$)', zorder=3)

    for i in range(len(cases_a)):
        vt1 = obs_t1_cases[i]
        ax1.text(x_a[i] - bar_w, max(vt1, y_floor) * (1.52 if i == 0 else 1.22), f"{vt1:.1f}%",
                 ha='center', va='bottom', fontsize=4.8, color='#6f6f6f')
        if i == 2:
            ax1.text(x_a[i], 0.125, "0.0%", ha='center', va='bottom', fontsize=4.8, color='#4d4d4d')
        else:
            vobs = obs_t6_cases[i]
            ax1.text(x_a[i], max(vobs, y_floor) * (1.12 if i == 0 else 1.20), f"{vobs:.1f}%", ha='center', va='bottom', fontsize=4.8, color='#4d4d4d')
        vprd = x_pred_t6[i]
        col = '#2f7fb8' if i < 2 else '#b35f12'
        ax1.text(x_a[i] + bar_w, max(vprd, y_floor) * 1.20, f"{vprd:.1f}%", ha='center', va='bottom', fontsize=4.8, color=col)

    ax1.set_yscale('log')
    ax1.set_xlim(-0.55, x_a[-1] + 0.55)
    ax1.set_ylim(0.1, 650)
    ax1.set_yticks([0.1, 1, 10, 100])
    ax1.set_yticklabels(['0.1%', '1%', '10%', '100%'])
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(cases_a, fontsize=6.5)
    ax1.set_ylabel(r'$\it{Methanomicrobium\ sp.}$ (%)')
    ax1.legend(loc='upper center', bbox_to_anchor=(0.52, 1.02), ncol=2, fontsize=5.2, frameon=False,
               handlelength=1.0, handletextpad=0.35, columnspacing=0.8, labelspacing=0.22)

    # =========================================================================
    # Panel (b): Competitive Burden Faced z(C_total) + Inset
    # =========================================================================
    positions_d = [0.75, 1.20, 2.35, 2.80]
    colors_4 = ['#6baed6', '#2980b9', '#f5b041', '#e67e22']
    cond_info = [
        ('OSU (+MeOH)', 8, R0_table[8 % 6], proj_meoh, colors_4[0], 'o'),
        ('BRRS (+MeOH)', 2, R0_table[2 % 6], proj_meoh, colors_4[1], 'o'),
        ('OSU (+TMA)', 10, R0_table[10 % 6], proj_tma, colors_4[2], '^'),
        ('BRRS (+TMA)', 4, R0_table[4 % 6], proj_tma, colors_4[3], '^'),
    ]

    all_comp_data, target_comp_vals, inset_data = [], [], []
    for label, c_idx, r0_vec, p_dir, host_col, marker in cond_info:
        x_mean = np.mean(floored_np[c_idx, :, :], axis=0)
        x_t6 = floored_np[c_idx, -1, :]
        if comp_type == "total":
            proj_tot = Theta @ r0_vec
            c_val = np.array([np.sum(x_mean[np.arange(N) != i] * proj_tot[np.arange(N) != i]) for i in range(N)])
        else:
            c_val = np.array([np.sum(x_mean[np.arange(N) != i] * p_dir[np.arange(N) != i]) for i in range(N)])
        z_val = (c_val - np.mean(c_val)) / np.std(c_val)
        r_lin, p_lin = stats.pearsonr(z_val, x_t6)
        all_comp_data.append(z_val)
        target_comp_vals.append(z_val[target_idx])
        print(f"  [{comp_type}] {label}: linear Pearson r = {r_lin:.4f} (p = {p_lin:.2e})")
        inset_data.append({'label': label, 'z_val': z_val, 't6_pct': x_t6 * 100, 'color': host_col, 'marker': marker, 'r_lin': r_lin})

    vp = ax2.violinplot(all_comp_data, positions=positions_d, widths=0.34, showmeans=False, showmedians=True, showextrema=False)
    for i, body in enumerate(vp['bodies']):
        body.set_facecolor(colors_4[i])
        body.set_edgecolor('#4d4d4d')
        body.set_linewidth(0.5)
        body.set_alpha(0.45)
    vp['cmedians'].set_color('#2b2b2b')
    vp['cmedians'].set_linewidth(0.8)

    rng = np.random.default_rng(42)
    for i, data in enumerate(all_comp_data):
        jitter = rng.normal(0, 0.035, size=len(data))
        ax2.scatter(positions_d[i] + jitter, data, color=colors_4[i], alpha=0.45, s=6, edgecolor='none', zorder=3)

    ax2.axhline(0, color='#9a9a9a', linestyle=(0, (3, 2)), linewidth=0.7, zorder=2)

    if comp_type == "total":
        ax2.set_ylim(-9.2, 10.5)
        ax2.set_ylabel(r'Competitive burden $z(C_{\mathrm{total}})$')
        callouts = [
            (positions_d[0], target_comp_vals[0], 0.14, 0.0, 'left', 'center'),
            (positions_d[1], target_comp_vals[1], 0.10, -0.65, 'left', 'top'),
            (positions_d[2], target_comp_vals[2], -0.10, 0.55, 'right', 'bottom'),
            (positions_d[3], target_comp_vals[3], 0.14, -0.45, 'left', 'top'),
        ]
    else:
        ax2.set_ylim(-9.2, 12.0)
        ax2.set_ylabel(r'Direction competition $z(C_{\mathbf{v}})$')
        callouts = [
            (positions_d[0], target_comp_vals[0], 0.14, 0.0, 'left', 'center'),
            (positions_d[1], target_comp_vals[1], 0.10, -0.65, 'left', 'top'),
            (positions_d[2], target_comp_vals[2], -0.10, 0.55, 'right', 'bottom'),
            (positions_d[3], target_comp_vals[3], 0.14, 0.0, 'left', 'center'),
        ]

    for pos, t_val, dx, dy, ha, va in callouts:
        ax2.scatter(pos, t_val, color='#c0392b', edgecolor='white', linewidth=0.4, s=26, marker='D', zorder=10)
        ax2.text(pos + dx, t_val + dy, f'{t_val:+.2f}', fontsize=5.6, color='#c0392b', fontweight='bold', ha=ha, va=va, zorder=11)

    ax2.set_xticks([0.975, 2.575])
    ax2.set_xticklabels(['Methanol (5 bar)', 'TMA (5 bar)'], fontsize=6.5)
    ax2.set_xlim(0.25, 3.35)

    leg_b = [
        Patch(facecolor=colors_4[0], alpha=0.55, label='OSU +MeOH'),
        Patch(facecolor=colors_4[1], alpha=0.55, label='BRRS +MeOH'),
        Patch(facecolor=colors_4[2], alpha=0.55, label='OSU +TMA'),
        Patch(facecolor=colors_4[3], alpha=0.55, label='BRRS +TMA'),
        Line2D([0], [0], marker='D', color='none', markerfacecolor='#c0392b', markeredgecolor='white', markersize=4.0, label=r'$\it{M.\ sp.}$'),
    ]
    ax2.legend(handles=leg_b, loc='upper left', bbox_to_anchor=(-0.02, 1.02), fontsize=4.9, frameon=False,
               handlelength=0.9, handletextpad=0.3, labelspacing=0.18)

    # Clean inset in open upper-right region (z > 2.0)
    ax_ins = inset_axes(ax2, width='42%', height='35%', loc='upper right', borderpad=0.2)
    for d_in in inset_data:
        ax_ins.scatter(d_in['z_val'], d_in['t6_pct'], color=d_in['color'], alpha=0.55, s=4.0, marker=d_in['marker'], edgecolor='none', zorder=3)
    ax_ins.set_yscale('log')
    ax_ins.set_xlim(-9.8, 1.8)
    ax_ins.set_ylim(0.008, 120)
    ax_ins.set_yticks([0.01, 1, 100])
    ax_ins.set_yticklabels(['0.01%', '1%', '100%'], fontsize=4.7)
    ax_ins.tick_params(axis='x', labelsize=4.7, width=0.4, length=2, pad=1)
    ax_ins.tick_params(axis='y', labelsize=4.7, width=0.4, length=2, pad=1)
    for sp in ('top', 'right'):
        ax_ins.spines[sp].set_visible(False)
    for sp in ('bottom', 'left'):
        ax_ins.spines[sp].set_linewidth(0.5)
    ax_ins.set_xlabel(r'$z(C_{\mathrm{total}})$' if comp_type == "total" else r'$z(C_{\mathbf{v}})$', fontsize=5.0, labelpad=1)
    ax_ins.set_ylabel(r'$T_6$ (%)', fontsize=5.0, labelpad=0.5)

    text_cols_ins = ['#2f7fb8', '#1b5e8a', '#c97a16', '#b35f12']
    for k_idx, d_in in enumerate(inset_data):
        short_lbl = d_in['label'].replace(' (', ' ').replace(')', '').replace('MeOH', 'M').replace('TMA', 'T').replace('+', '')
        ax_ins.text(0.02, 0.40 - k_idx * 0.105, f"{short_lbl}: r={d_in['r_lin']:.2f}",
                    transform=ax_ins.transAxes, fontsize=4.1, color=text_cols_ins[k_idx], fontweight='bold', va='center')

    # =========================================================================
    # Panel (c): Learned Affinity Trade-off along 5-bar Contrasts
    # =========================================================================
    sc = ax3.scatter(
        proj_meoh, proj_tma,
        c=proj_h2co2,
        cmap=matplotlib.colors.ListedColormap(plt.cm.Blues(np.linspace(0.28, 1.0, 256))),
        s=12, edgecolor='#2b2b2b', linewidth=0.3, zorder=3,
    )
    ax3.axhline(0, color='#d0d0d0', lw=0.5, zorder=0)
    ax3.axvline(0, color='#d0d0d0', lw=0.5, zorder=0)
    fitband(ax3, proj_meoh, proj_tma)

    r_val, p_val = stats.pearsonr(proj_meoh, proj_tma)
    rho_val, rho_p = stats.spearmanr(proj_meoh, proj_tma)
    print(f"Trade-off MeOH vs TMA: Pearson r = {r_val:.4f} (p = {p_val:.2e}), Spearman rho = {rho_val:.4f} (p = {rho_p:.2e})")

    ax3.scatter(proj_meoh[target_idx], proj_tma[target_idx], color='#c0392b', edgecolor='white', linewidth=0.5, s=30, marker='D', zorder=10)
    ax3.text(proj_meoh[target_idx] - 0.05, proj_tma[target_idx] + 0.09, r'$\it{Methanomicrobium}$' + '\n' + r'$\it{sp.}$',
             fontsize=5.5, color='#c0392b', ha='center', va='bottom', zorder=11)

    ax3.text(0.04, 0.97, f'r = {r_val:.2f} (p = {p_val:.1e})', transform=ax3.transAxes, fontsize=6.0, color='#2b2b2b', va='top')

    x_span = float(proj_meoh.max() - proj_meoh.min())
    y_span = float(proj_tma.max() - proj_tma.min())
    ax3.set_xlim(min(-0.15, float(proj_meoh.min()) - 0.15 * x_span), float(proj_meoh.max()) + 0.25 * x_span)
    ax3.set_ylim(min(-0.10, float(proj_tma.min()) - 0.15 * y_span), float(proj_tma.max()) + 0.25 * y_span)
    ax3.set_xlabel(r'$\theta_i^{\mathrm{MeOH}}$')
    ax3.set_ylabel(r'$\theta_i^{\mathrm{TMA}}$')

    cb = fig.colorbar(sc, ax=ax3, fraction=0.05, pad=0.03)
    cb.set_label(r'$\theta_i^{\mathrm{H}_2:\mathrm{CO}_2}$', fontsize=6.5)
    cb.ax.tick_params(labelsize=5.8, width=0.5, length=2)
    cb.outline.set_linewidth(0.5)

    fig.subplots_adjust(left=0.086, right=0.935, bottom=0.17, top=0.89, wspace=0.38)
    fig.canvas.draw()
    ytop = max(a_.get_position().y1 for a_ in axes) + 0.025
    for lab, axx in (('a', ax1), ('b', ax2), ('c', ax3)):
        fig.text(axx.get_position().x0 - 0.058, ytop, lab, fontsize=8, fontweight='bold', color='#2b2b2b', va='bottom')

    stem = 'German_Theta_TMA_Niche_Competition' if comp_type == 'total' else 'German_Theta_TMA_Niche_Competition_DirectionSpecific'
    out_png = os.path.join(PAPER_FIG_DIR, f'{stem}.png')
    out_pdf = os.path.join(PAPER_FIG_DIR, f'{stem}.pdf')
    fig.savefig(out_png, dpi=300, bbox_inches='tight', pad_inches=0.04)
    fig.savefig(out_pdf, bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == '__main__':
    generate_figure("total")
