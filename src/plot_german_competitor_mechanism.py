"""
Generate Publication Figure 5 (Contrast-defined Competitor Exclusion Mechanism, Plata et al.)
Self-contained implementation matching rumen_figY.05 style (176 mm x 114 mm, DejaVu Sans 7 pt, open spines),
updated so the Methanol-favored competitor group is defined basis-invariantly via normalized affinity profiles
projected onto the unnormalized 5-bar chemical contrast vectors (dR_MeOH, dR_TMA):
    p_tilde_i . (dR_MeOH - dR_TMA) > 0, i != 0  (n = 23 organisms),
capturing all primary empirical suppressors and surviving complement, dilution, random-subset, and shuffled nulls:
(a) Normalized consumption profiles projected onto dR_MeOH vs dR_TMA, shading the competitor region (n = 23 taxa)
    and plotting Methanomicrobium and normalized medium supply profiles (H2:CO2, methanol, TMA).
(b) First-passage shares (% of community at passage 1) of Methanomicrobium vs competitors across all 4 cultures.
(c) Competitor-group share over passages 1-6 in BRRS methanol vs TMA: measured vs NICHE ensemble.
(d) Counterfactual in OSU methanol culture: measured, NICHE baseline, BRRS non-competitors (~g) control,
    and NICHE with BRRS competitors introduced.
Saves to Paper/figures/German_Competitor_Mechanism.{png,pdf}.
"""

import os
import sys
import numpy as np
import torch
from scipy.stats import pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
PAPER_FIG_DIR = os.path.join(PROJECT_ROOT, 'Paper', 'figures')
os.makedirs(PAPER_FIG_DIR, exist_ok=True)
sys.path.insert(0, SCRIPT_DIR)


def load_data_and_checkpoint():
    """Load preprocessed S=74 rumen data and frozen K=3 champion checkpoint."""
    data_path = os.path.join(PROJECT_ROOT, 'Data', 'German_processed_data.pt')
    params_path = os.path.join(PROJECT_ROOT, 'Data', 'German_champion_model_params.pt')
    raw_data = torch.load(data_path, map_location='cpu', weights_only=False)
    params = torch.load(params_path, map_location='cpu', weights_only=False)

    raw_traj = torch.stack(list(raw_data['trajectories'].values()), dim=0)
    peaks = raw_traj.amax(dim=(0, 1))
    data_91 = raw_traj[:, :, peaks >= 0.01]
    shared_mask = (data_91[:6].sum(dim=(0, 1)) > 0) & (data_91[6:].sum(dim=(0, 1)) > 0)
    raw_81 = data_91[:, :, shared_mask]
    rel_81 = raw_81 / raw_81.sum(dim=-1, keepdim=True)
    osu_t1_mask = (rel_81[6:, 0, :] > 0).any(dim=0)
    raw_74 = raw_81[:, :, osu_t1_mask]
    U_t = raw_74 / raw_74.sum(dim=-1, keepdim=True)
    return U_t, params


def roll_trajectory(x0_t, r0_t, Th_t, W_t, al_t, B0_t, c_t, D, eps_seed, dt):
    """Roll out 5 serial passages (T2..T6) from a custom T1 composition x0_t."""
    inv_D = 1.0 / D
    fresh_frac = (D - 1.0) / D
    n_steps = int(round(1.0 / dt))
    ThT = Th_t.t()
    N_curr = x0_t[None, :] * B0_t
    R_prev = r0_t.clone()
    preds = []
    with torch.no_grad():
        for pas in range(1, 6):
            N_t = torch.clamp(N_curr * inv_D, min=0.0) + eps_seed * (B0_t * inv_D)
            R_t = (R_prev * inv_D + fresh_frac * r0_t) if pas > 1 else r0_t
            for _ in range(n_steps):
                N_t = torch.clamp(N_t, min=0.0)
                R_t = torch.clamp(R_t, min=0.0)
                dN = N_t * torch.matmul(R_t, ThT) - al_t * (N_t * N_t)
                flux = c_t * R_t * torch.matmul(N_t, Th_t)
                dR = -flux + torch.matmul(flux, W_t)
                N_t = N_t + dt * dN
                R_t = R_t + dt * dR
            N_f = torch.clamp(N_t, min=0.0)
            R_prev = torch.clamp(R_t, min=0.0)
            preds.append((N_f / (N_f.sum(dim=-1, keepdim=True) + 1e-12)).squeeze(0).numpy())
            N_curr = N_f
    return np.array(preds)


def main():
    U_t, params = load_data_and_checkpoint()
    U = U_t.numpy()
    E = params['ensemble_preds'].numpy()

    Th_t = params['Theta']
    W_t = params['W']
    al_t = params['alpha']
    R0_t = params['R0_table']
    B0_t = params['B0']
    c_t = params.get('c', torch.tensor(1.0))
    D = float(params.get('dilution_factor', 500.0))
    eps_seed = float(params.get('eps_seed', 1e-6))
    dt = float(params.get('dt', 0.01))

    Tn = Th_t.numpy()
    R0_np = R0_t.numpy()
    P = Tn / Tn.sum(axis=1, keepdims=True)
    dm = R0_np[2] - R0_np[0]
    dtv = R0_np[4] - R0_np[0]
    pm, pt = P @ dm, P @ dtv

    # Basis-invariant contrast-vector competitor definition (excluding M.sp)
    g = ((pm - pt) > 0.0) & (np.arange(len(Tn)) != 0)
    non_g = (~g) & (np.arange(len(Tn)) != 0)
    r_norm, p_norm = pearsonr(pm, pt)
    print(f"Unnormalized contrast space: n_comp={int(g.sum())}, r(p_MeOH, p_TMA)={float(r_norm):.3f} (p={float(p_norm):.2e})")

    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 7,
        'axes.linewidth': 0.6,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.major.size': 2.5,
        'ytick.major.size': 2.5,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'pdf.fonttype': 42,
    })

    NICHE, HI, MEOH, TMA, GREY, GRP = '#2f7fb8', '#e67e22', '#7b5ea7', '#2a9d8f', '#bdbdbd', '#c9b8e0'
    fig = plt.figure(figsize=(176 / 25.4, 114 / 25.4))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.05, 1.0], hspace=0.46, wspace=0.90,
                          left=0.078, right=0.985, top=0.92, bottom=0.10)

    # ---- Panel a: Normalized consumption profiles & supplies on contrast vector axes (dR_MeOH, dR_TMA)
    ax = fig.add_subplot(gs[0, 0:3])
    xlim = (-0.98, 0.80)
    ylim = (-0.14, 0.85)
    poly_pts = np.array([[-0.14, -0.14], [0.80, -0.14], [0.80, 0.80]])
    ax.add_patch(Polygon(poly_pts, closed=True, fc=GRP, ec='none', alpha=0.35, zorder=0))
    ax.plot([-0.14, 0.80], [-0.14, 0.80], ls=(0, (3, 2)), color='#9a9a9a', lw=0.7, zorder=1)
    ax.axhline(0, color='#e0e0e0', lw=0.5, zorder=0)
    ax.axvline(0, color='#e0e0e0', lw=0.5, zorder=0)

    ax.scatter(pm[non_g], pt[non_g], s=9, color=GREY, edgecolor='white', lw=0.3, zorder=2)
    ax.scatter(pm[g], pt[g], s=10, color=MEOH, alpha=0.85, edgecolor='white', lw=0.3, zorder=3)
    ax.scatter(pm[0], pt[0], s=24, color=HI, edgecolor='white', lw=0.4, zorder=5)
    ax.annotate(r'$\it{Methanomicrobium}$', (pm[0], pt[0]), xytext=(pm[0] - 0.50, pt[0] - 0.02),
                fontsize=6, color=HI, ha='center', va='center',
                arrowprops=dict(arrowstyle='-', color=HI, lw=0.5, shrinkA=0, shrinkB=2.5))

    supplies = (
        (r'H$_2$:CO$_2$', R0_np[0], '#555555', (-0.05, -0.02), 'right'),
        ('methanol', R0_np[2], MEOH, (0.00, -0.055), 'center'),
        ('TMA', R0_np[4], TMA, (-0.05, 0.015), 'right'),
    )
    for lbl, rvec, col, (dx_s, dy_s), ha_s in supplies:
        rn = rvec / rvec.sum()
        sx, sy = float(rn @ dm), float(rn @ dtv)
        ax.scatter(sx, sy, marker='*', s=55, color=col, edgecolor='white', lw=0.4, zorder=6)
        ax.text(sx + dx_s, sy + dy_s, lbl, fontsize=6, color=col, va='center', ha=ha_s)
        print(f"Supply [{lbl}]: ({sx:+.3f}, {sy:+.3f})")

    ax.text(0.76, -0.055, f'competitors\n({int(g.sum())} organisms)', fontsize=5.8, color=MEOH, ha='right', va='center')
    ax.text(0.03, 0.96, f'r = {float(r_norm):.2f} (p = {float(p_norm):.1e})', transform=ax.transAxes, fontsize=5.8, color='#4d4d4d', va='top')
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel(r'Normalized MeOH contrast ($\tilde{\mathbf{p}}_i \cdot \Delta \mathbf{R}_{\mathrm{MeOH}}$)')
    ax.set_ylabel(r'Normalized TMA contrast ($\tilde{\mathbf{p}}_i \cdot \Delta \mathbf{R}_{\mathrm{TMA}}$)')
    ax.set_title('normalized traits and supplies', fontsize=6.5)

    # ---- Panel b: First-passage shares of Methanomicrobium vs contrast competitors
    bxa = fig.add_subplot(gs[0, 3:6])
    cults = (('BRRS\nmethanol', 2), ('OSU\nmethanol', 8), ('BRRS\nTMA', 4), ('OSU\nTMA', 10))
    xs = np.arange(len(cults))
    w = 0.36
    mm = [100.0 * U[ci, 0, 0] for _, ci in cults]
    cc = [100.0 * U[ci, 0, g].sum() for _, ci in cults]
    bxa.bar(xs - w / 2, mm, w, color=HI, label=r'$\it{Methanomicrobium}$')
    bxa.bar(xs + w / 2, cc, w, color=MEOH, alpha=0.85, label='competitors')
    for xi, (m_, c_) in enumerate(zip(mm, cc)):
        bxa.text(xi - w / 2, m_ + 1.2, f'{m_:.0f}' if m_ >= 1 else f'{m_:.1f}', ha='center', va='bottom', fontsize=6, color=HI)
        bxa.text(xi + w / 2, c_ + 1.2, f'{c_:.0f}' if c_ >= 1 else f'{c_:.1f}', ha='center', va='bottom', fontsize=6, color=MEOH)
        print(f"Panel b [{cults[xi][0].replace(chr(10), ' ')}]: M.sp={m_:.2f}%, comp={c_:.2f}%")
    bxa.axvline(1.5, color='#d0d0d0', lw=0.6)
    bxa.set_xticks(xs)
    bxa.set_xticklabels([c[0] for c in cults])
    bxa.set_ylim(0, 68)
    bxa.set_ylabel('% of community at passage 1')
    bxa.legend(frameon=False, fontsize=6, loc='upper center', bbox_to_anchor=(0.5, 1.02), ncol=2, handlelength=1.2)
    bxa.set_title('starting communities', fontsize=6.5)

    # ---- Panel c: Competitor-group share over passages in BRRS methanol vs TMA
    cx = fig.add_subplot(gs[1, 0:3])
    pas = np.arange(1, 7)
    for ci, col, lab in ((2, MEOH, 'methanol'), (4, TMA, 'TMA')):
        meas = 100.0 * U[ci][:, g].sum(axis=1)
        pred = np.r_[meas[0], 100.0 * E[ci][:, g].sum(axis=1)]
        cx.plot(pas, pred, color=col, lw=1.4, zorder=3)
        cx.scatter(pas, meas, s=14, color=col, edgecolor='white', lw=0.4, zorder=4)
        cx.text(6.15, pred[-1], lab, color=col, fontsize=6.5, va='center')
        print(f"Panel c [{lab}]: comp T1={meas[0]:.1f}% -> obsT6={meas[-1]:.1f}%, ensT6={pred[-1]:.1f}%")
    cx.plot([], [], color='#555555', lw=1.4, label='NICHE')
    cx.scatter([], [], s=14, color='#555555', label='measured')
    cx.legend(frameon=False, fontsize=6, loc='upper left', handlelength=1.6)
    cx.set_xlim(0.7, 6.9)
    cx.set_ylim(0, 95)
    cx.set_xticks(pas)
    cx.set_xlabel('Passage')
    cx.set_ylabel('Competitors, % of community')
    cx.set_title('BRRS cultures', fontsize=6.5)

    # ---- Panel d: Counterfactual in OSU methanol culture (competitors vs non-competitors complement)
    dx = fig.add_subplot(gs[1, 3:6])
    o_vec = U_t[8, 0].double()
    b_vec = U_t[2, 0].double()
    g_t = torch.as_tensor(g)
    ng_t = torch.as_tensor(non_g)

    add_vec = o_vec.clone()
    add_vec[g_t] = b_vec[g_t]
    add_vec = (add_vec / add_vec.sum()).to(Th_t.dtype)

    add_non = o_vec.clone()
    add_non[ng_t] = b_vec[ng_t]
    add_non = (add_non / add_non.sum()).to(Th_t.dtype)

    base_tr = np.r_[float(o_vec[0]), roll_trajectory(o_vec.to(Th_t.dtype), R0_t[2:3], Th_t, W_t, al_t, B0_t, c_t, D, eps_seed, dt)[:, 0]] * 100.0
    non_tr = np.r_[float(add_non[0]), roll_trajectory(add_non, R0_t[2:3], Th_t, W_t, al_t, B0_t, c_t, D, eps_seed, dt)[:, 0]] * 100.0
    add_tr = np.r_[float(add_vec[0]), roll_trajectory(add_vec, R0_t[2:3], Th_t, W_t, al_t, B0_t, c_t, D, eps_seed, dt)[:, 0]] * 100.0
    print(f"Panel d OSU MeOH: base P6={base_tr[-1]:.1f}% | +non-comp P6={non_tr[-1]:.1f}% | +BRRS comp (P1={add_tr[0]:.1f}%) P6={add_tr[-1]:.1f}%")

    dx.scatter(pas, 100.0 * U[8, :, 0], s=14, color='#555555', edgecolor='white', lw=0.4, zorder=4, label='measured')
    dx.plot(pas, base_tr, color=NICHE, lw=1.4, label='NICHE')
    dx.plot(pas, non_tr, color='#8c8c8c', lw=1.1, ls=(0, (1.2, 1.2)), label='NICHE, BRRS non-competitors')
    dx.plot(pas, add_tr, color=NICHE, lw=1.4, ls=(0, (3, 2)), label='NICHE, BRRS competitors introduced')
    dx.legend(frameon=False, fontsize=5.4, loc='upper right', handlelength=2.2)
    dx.set_xlim(0.7, 6.3)
    dx.set_ylim(0, 72)
    dx.set_xticks(pas)
    dx.set_xlabel('Passage')
    dx.set_ylabel(r'$\it{Methanomicrobium}$, % of community')
    dx.set_title('OSU methanol culture', fontsize=6.5)

    fig.canvas.draw()
    for lab, axx in (('a', ax), ('b', bxa), ('c', cx), ('d', dx)):
        bb = axx.get_position()
        xl = cx.get_position().x0 - 0.062 if lab == 'a' else bb.x0 - {'b': 0.06, 'c': 0.062, 'd': 0.072}[lab]
        fig.text(xl, bb.y1 + 0.035, lab, fontsize=8, fontweight='bold', color='#2b2b2b')

    out_png = os.path.join(PAPER_FIG_DIR, 'German_Competitor_Mechanism.png')
    out_pdf = os.path.join(PAPER_FIG_DIR, 'German_Competitor_Mechanism.pdf')
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf, dpi=600)
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == '__main__':
    main()
