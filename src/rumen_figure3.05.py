"""Combined Figure 3 (Rumen cross-host prediction & mechanism, 183 x 116 mm, 7 pt typography)
using the locked K=3 two-branch best validation-KL seed (Seed 108; German_11_26_gas2K_20Seeds.pt, dt=0.01:
1:11 propagation tube -> 1:26 harvest bottle with +2K headspace-gas shift).
 a  PCoA (Bray-Curtis, 74 organisms), one panel per medium: measured and NICHE trajectories (P1-P6).
 b  Methanomicrobium at passages 1 and 6 across the four 5-psi cultures: measured P1, measured P6, NICHE P6.
 c  Growth-rate gain from each supplement, Theta_i . (R0_s - R0_base): 4 methanol-preferring taxa
    below the dM = dT diagonal (dM > dT: Pyramidobacter sp. C12-8 + 3 methylotrophic/methanogenic archaea)
    vs Methanomicrobium (-1.02 MeOH, +1.87 TMA).
 d  Host-background counterfactual in OSU 5-psi cultures (Methanomicrobium held fixed at measured OSU P1):
    measured P6, NICHE P6 with OSU background, and NICHE P6 with non-Methanomicrobium BRRS background.
"""
import os
import numpy as np
import torch
from scipy.spatial.distance import pdist, squareform
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
PR = os.path.dirname(HERE)
PM03 = os.path.join(PR, 'Paper')
DATA_DIR = os.path.join(PR, 'Data')
FIG_DIR = os.path.join(PM03, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)


def _euler_step(N0, R0_in, Th, W, al, c, DT, NS):
    N, R = N0, R0_in
    for _ in range(NS):
        N = torch.clamp(N, min=0.0)
        R = torch.clamp(R, min=0.0)
        fl = c * R * (N @ Th)
        N = N + DT * (N * (R @ Th.T) - al * N * N)
        R = R + DT * (-fl + fl @ W)
    return torch.clamp(N, min=0.0), torch.clamp(R, min=0.0)


def roll_seed(ck, x0, cond_idx, seed):
    D_TUBE = float(ck['d_tube'])
    D_HARV = float(ck['d_harv'])
    inv_t, fresh_t = 1.0 / D_TUBE, (D_TUBE - 1.0) / D_TUBE
    inv_h, fresh_h = 1.0 / D_HARV, (D_HARV - 1.0) / D_HARV
    EPS = float(ck['eps_seed'])
    DT = float(ck['dt'])
    NS = int(round(1.0 / DT))
    sp = ck['seed_params'][seed]
    Th = sp['Theta'].double()
    W = sp['W'].double()
    al = sp['alpha'].double()
    R0t = sp['R0_table'].double()[cond_idx][None]
    R0h = sp['R0_harv_table'].double()[cond_idx][None]
    B0 = float(sp['B0'])
    c = float(sp['c'])
    N_tube = torch.as_tensor(x0, dtype=torch.float64)[None] * B0
    R_tube = R0t.clone()
    preds = []
    with torch.no_grad():
        for ps in range(1, 6):
            Ri_h = (R_tube * inv_h + fresh_h * R0h) if ps > 1 else R0h.clone()
            N0_h = torch.clamp(N_tube * inv_h, min=0.0) + EPS * (B0 * inv_h)
            Nf_h, _ = _euler_step(N0_h, Ri_h, Th, W, al, c, DT, NS)
            preds.append(float((Nf_h / (Nf_h.sum(-1, keepdim=True) + 1e-12))[0, 0]))
            if ps < 5:
                Ri_t = (R_tube * inv_t + fresh_t * R0t) if ps > 1 else R0t.clone()
                N0_t = torch.clamp(N_tube * inv_t, min=0.0) + EPS * (B0 * inv_t)
                N_tube, R_tube = _euler_step(N0_t, Ri_t, Th, W, al, c, DT, NS)
    return np.array(preds)


def main():
    raw = torch.load(os.path.join(DATA_DIR, 'German_processed_data.pt'), map_location='cpu', weights_only=False)
    ck = torch.load(os.path.join(DATA_DIR, 'German_11_26_gas2K_20Seeds.pt'), map_location='cpu', weights_only=False)
    bs = ck['best_seed']

    rt = torch.stack(list(raw['trajectories'].values()), 0)
    d91 = rt[:, :, rt.amax(dim=(0, 1)) >= 0.01]
    sh = (d91[:6].sum((0, 1)) > 0) & (d91[6:].sum((0, 1)) > 0)
    r81 = d91[:, :, sh]
    rel = r81 / r81.sum(-1, keepdim=True)
    r74 = r81[:, :, (rel[6:, 0, :] > 0).any(0)]
    U = (r74 / r74.sum(-1, keepdim=True)).double().numpy()
    E = ck['seed_preds'][bs].double().numpy()
    E = E / E.sum(-1, keepdims=True)

    # Best validation-KL seed growth-rate gains from adding MeOH and TMA vs H2:CO2
    sp = ck['seed_params'][bs]
    Th = sp['Theta'].double().numpy()
    R0 = sp['R0_table'].double().numpy()
    dM = Th @ (R0[2] - R0[0])
    dT = Th @ (R0[4] - R0[0])
    non0 = np.arange(74) != 0
    pref_m = (dM > dT) & non0
    other = (~pref_m) & non0
    print(f'Best seed {bs} | MeOH-preferring taxa (dM > dT): {int(pref_m.sum())}; M.sp dM={dM[0]:+.2f}, dT={dT[0]:+.2f}')

    # Counterfactual full non-Methanomicrobium BRRS background swap in OSU MeOH (cond 2) and OSU TMA (cond 4)
    def swap_bg(m0, bg):
        v = np.zeros(74, dtype=np.float64)
        v[0] = m0
        v[non0] = (1.0 - m0) * bg[non0] / bg[non0].sum()
        return v

    osu_m_base = roll_seed(ck, U[8, 0], 2, bs)[-1] * 100.0
    osu_m_brrs = roll_seed(ck, swap_bg(U[8, 0, 0], U[2, 0]), 2, bs)[-1] * 100.0
    osu_t_base = roll_seed(ck, U[10, 0], 4, bs)[-1] * 100.0
    osu_t_brrs = roll_seed(ck, swap_bg(U[10, 0, 0], U[4, 0]), 4, bs)[-1] * 100.0
    print(f'Counterfactual OSU MeOH M.sp P6: OSU bg={osu_m_base:.2f}%, +BRRS bg={osu_m_brrs:.2f}%')
    print(f'Counterfactual OSU TMA  M.sp P6: OSU bg={osu_t_base:.2f}%, +BRRS bg={osu_t_brrs:.2f}%')

    # ---- Styling: 183 x 134 mm, DejaVu Sans ~9 pt matching Fig. 1 & Fig. 2
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 9.0, 'axes.linewidth': 0.7,
        'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
        'xtick.major.size': 2.8, 'ytick.major.size': 2.8,
        'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
    })
    NICHE, HI, MEOH, TMA, BRRS, OSU, GREY = '#2f7fb8', '#e67e22', '#7b5ea7', '#2a9d8f', '#c44e52', '#4d4d4d', '#bdbdbd'
    media = [('H$_2$:CO$_2$', 0), ('H$_2$:CO$_2$ + methanol', 2), ('H$_2$:CO$_2$ + TMA', 4)]

    fig = plt.figure(figsize=(183 / 25.4, 134 / 25.4))
    gs = fig.add_gridspec(
        2, 6, height_ratios=[0.95, 1.05],
        hspace=0.66, wspace=1.10, left=0.088, right=0.980, top=0.925, bottom=0.115
    )

    # ---- a: PCoA per medium (3 subplots across Row 1)
    axa = []
    for k, (ttl, ci) in enumerate(media):
        ax = fig.add_subplot(gs[0, 2 * k:2 * k + 2])
        axa.append(ax)
        tr = [
            ('OSU', 'data', U[ci + 6]),
            ('OSU', 'NICHE', np.r_[U[ci + 6, :1], E[ci + 6]]),
            ('BRRS', 'data', U[ci]),
            ('BRRS', 'NICHE', np.r_[U[ci, :1], E[ci]]),
        ]
        X = np.concatenate([t[2] for t in tr], 0)
        D = squareform(pdist(X, 'braycurtis'))
        n = len(D)
        J = np.eye(n) - 1.0 / n
        B = -0.5 * J @ (D ** 2) @ J
        w, V = np.linalg.eigh(B)
        o_idx = np.argsort(w)[::-1]
        w, V = w[o_idx], V[:, o_idx]
        pos = w[w > 0].sum()
        Y = V[:, :2] * np.sqrt(np.maximum(w[:2], 0.0))
        for j, (cow, kind, _) in enumerate(tr):
            P = Y[6 * j:6 * j + 6]
            col = BRRS if cow == 'BRRS' else OSU
            if kind == 'data':
                ax.plot(P[:, 0], P[:, 1], color=col, lw=1.0, zorder=2)
                ax.scatter(P[:, 0], P[:, 1], s=12, color=col, edgecolor='white', lw=0.3, zorder=4)
                for t_i, lab in ((0, 'P1'), (5, 'P6')):
                    ax.text(P[t_i, 0], P[t_i, 1], ' ' + lab, fontsize=6.8, color=col, va='center', ha='left')
            else:
                ax.plot(P[:, 0], P[:, 1], color=col, lw=1.0, ls=(0, (3, 2)), zorder=2)
                ax.scatter(P[1:, 0], P[1:, 1], s=10, facecolor='white', edgecolor=col, lw=0.75, zorder=3)
        ax.axhline(0, color='#ededed', lw=0.5, zorder=0)
        ax.axvline(0, color='#ededed', lw=0.5, zorder=0)
        ax.set_xlabel(f'PCo1 ({100 * w[0] / pos:.0f}%)', labelpad=1.5, fontsize=8.5)
        ax.set_ylabel(f'PCo2 ({100 * w[1] / pos:.0f}%)', labelpad=1.5, fontsize=8.5)
        ax.set_title(ttl, fontsize=8.8, pad=4)
        ax.tick_params(labelsize=7.8)

    h_a = [
        Line2D([], [], color=BRRS, marker='o', ms=3.5, lw=1.0, label='BRRS, measured'),
        Line2D([], [], color=BRRS, marker='o', mfc='white', ms=3.5, lw=1.0, ls=(0, (3, 2)), label='BRRS, NICHE prediction'),
        Line2D([], [], color=OSU, marker='o', ms=3.5, lw=1.0, label='OSU, measured'),
        Line2D([], [], color=OSU, marker='o', mfc='white', ms=3.5, lw=1.0, ls=(0, (3, 2)), label='OSU, NICHE fit'),
    ]
    axa[1].legend(
        handles=h_a, frameon=False, fontsize=7.4, ncol=4,
        loc='upper center', bbox_to_anchor=(0.5, -0.34), columnspacing=1.1, handlelength=1.8
    )

    # ---- b: Methanomicrobium P1 and P6 across 4 cultures (gs[1, 0:2])
    bx = fig.add_subplot(gs[1, 0:2])
    cults_b = [('BRRS\nMeOH', 2, MEOH), ('BRRS\nTMA', 4, TMA), ('OSU\nMeOH', 8, MEOH), ('OSU\nTMA', 10, TMA)]
    xs_b = np.arange(4)
    wb = 0.25
    for i, (_, ci, col) in enumerate(cults_b):
        p1, p6, pn = 100 * U[ci, 0, 0], 100 * U[ci, -1, 0], 100 * E[ci, -1, 0]
        bx.bar(xs_b[i] - wb, p1, wb, color='#c9c9c9')
        bx.bar(xs_b[i], p6, wb, color=col)
        bx.bar(xs_b[i] + wb, pn, wb, facecolor='white', edgecolor=col, lw=0.85, hatch='////')
        for xo, v in ((-wb, p1), (0, p6), (wb, pn)):
            c_ = '#4d4d4d' if xo < 0 else col
            if v < 0.01:
                bx.plot([xs_b[i] + xo - wb / 2, xs_b[i] + xo + wb / 2], [0.3, 0.3], color=c_, lw=1.1, solid_capstyle='butt')
                bx.text(xs_b[i] + xo, 1.6, 'n.d.', rotation=90, ha='center', va='bottom', fontsize=5.5, color=c_)
            else:
                bx.text(xs_b[i] + xo, v + 0.9, f'{v:.1f}' if v < 10 else f'{v:.0f}',
                        ha='center', va='bottom', fontsize=5.3, color=c_)
    bx.axvline(1.5, color='#d0d0d0', lw=0.6)
    bx.set_xticks(xs_b); bx.set_xticklabels([c[0] for c in cults_b], fontsize=7.6)
    bx.set_ylim(0, 64); bx.tick_params(axis='y', labelsize=7.8)
    bx.set_ylabel('$\\it{Methanomicrobium}$, %', fontsize=8.8)
    hd_b = [
        plt.Rectangle((0, 0), 1, 1, color='#c9c9c9'),
        plt.Rectangle((0, 0), 1, 1, color='#6f6f6f'),
        plt.Rectangle((0, 0), 1, 1, facecolor='white', edgecolor='#6f6f6f', lw=0.85, hatch='////'),
    ]
    bx.legend(hd_b, ['P1, meas.', 'P6, meas.', 'P6, NICHE'],
              frameon=False, fontsize=6.6, loc='upper left', handlelength=1.0, handleheight=0.9, borderaxespad=0.1)

    # ---- c: Best-seed growth-rate gains dT vs dM (gs[1, 2:4])
    cx = fig.add_subplot(gs[1, 2:4])
    cx.fill_between([-0.35, 1.35], -0.35, [-0.35, 1.35], color=MEOH, alpha=0.09, lw=0)
    cx.plot([-0.35, 1.35], [-0.35, 1.35], color=HI, ls=(0, (3, 2)), lw=0.8, zorder=1)
    cx.axhline(0, color='#ededed', lw=0.5, zorder=0); cx.axvline(0, color='#ededed', lw=0.5, zorder=0)
    cx.scatter(dM[other], dT[other], s=10, color=GREY, edgecolor='white', lw=0.25, zorder=2)
    cx.scatter(dM[pref_m], dT[pref_m], s=18, color=MEOH, alpha=0.92, edgecolor='white', lw=0.3, zorder=3)
    cx.scatter(dM[0], dT[0], s=28, color=HI, edgecolor='white', lw=0.4, zorder=4)
    # Highlight Pyramidobacter sp. C12-8 (idx 63)
    cx.scatter(dM[63], dT[63], s=22, color=MEOH, edgecolor='#2b2b2b', lw=0.5, zorder=4)
    cx.annotate('$\\it{Methanomicrobium}$', (dM[0], dT[0]), xytext=(-0.48, 2.13),
                ha='center', fontsize=6.8, color=HI,
                arrowprops=dict(arrowstyle='-', color=HI, lw=0.5, shrinkA=0, shrinkB=2.5))
    cx.annotate('$\\it{Pyramidobacter}$\n(33.5% BRRS P1)', (dM[63], dT[63]), xytext=(-0.65, 0.24),
                ha='center', fontsize=6.4, color=MEOH,
                arrowprops=dict(arrowstyle='-', color=MEOH, lw=0.5, shrinkA=0, shrinkB=2.5))
    cx.text(1.28, -0.28, f'$\\Delta g_{{\\mathrm{{MeOH}}}} > \\Delta g_{{\\mathrm{{TMA}}}}$\n({int(pref_m.sum())} taxa)',
            fontsize=6.4, color=MEOH, ha='right', va='bottom')
    cx.set_xlim(-1.55, 1.35); cx.set_ylim(-0.35, 2.40); cx.set_box_aspect(1)
    cx.set_xticks([-1, 0, 1]); cx.set_yticks([0, 1, 2])
    cx.tick_params(labelsize=7.8)
    cx.set_xlabel('Gain from MeOH ($\\Delta g_{\\mathrm{MeOH}}$)', labelpad=1.5, fontsize=8.5)
    cx.set_ylabel('Gain from TMA ($\\Delta g_{\\mathrm{TMA}}$)', labelpad=1.5, fontsize=8.5)
    cx.set_title('supplement growth gains', fontsize=8.5, pad=4)

    # ---- d: Host-background counterfactual swaps (gs[1, 4:6])
    dx = fig.add_subplot(gs[1, 4:6])
    groups = [
        ('OSU\n+MeOH', MEOH, 100 * U[8, 0, 0], 100 * U[8, -1, 0], osu_m_base, osu_m_brrs),
        ('OSU\n+TMA',  TMA,  100 * U[10, 0, 0], 100 * U[10, -1, 0], osu_t_base, osu_t_brrs),
    ]
    xs_d = np.arange(2); wd = 0.20
    for gi, (lbl, col, p1, pm, bo, bb) in enumerate(groups):
        vals = [p1, pm, bo, bb]
        offs = [-1.5 * wd, -0.5 * wd, 0.5 * wd, 1.5 * wd]
        cols = ['#c9c9c9', '#6f6f6f', col, BRRS]
        hats = [None, None, None, '////']
        for xo, v, c_, ha_ in zip(offs, vals, cols, hats):
            dx.bar(xs_d[gi] + xo, v, wd, facecolor='white' if ha_ else c_,
                   edgecolor=c_ if ha_ else 'none', lw=0.85, hatch=ha_)
            dx.text(xs_d[gi] + xo, v + 0.9, f'{v:.1f}' if v < 10 else f'{v:.0f}',
                    ha='center', va='bottom', fontsize=5.7, color='#4d4d4d' if ha_ is None and c_ == '#c9c9c9' else c_)
    dx.axvline(0.5, color='#d0d0d0', lw=0.6)
    dx.set_xticks(xs_d); dx.set_xticklabels([g_[0] for g_ in groups], fontsize=7.6)
    dx.set_xlim(-0.55, 1.55); dx.set_ylim(0, 64); dx.tick_params(axis='y', labelsize=7.8)
    dx.set_ylabel('$\\it{Methanomicrobium}$, %', fontsize=8.8)
    hd_d = [
        plt.Rectangle((0, 0), 1, 1, color='#c9c9c9'),
        plt.Rectangle((0, 0), 1, 1, color='#6f6f6f'),
        plt.Rectangle((0, 0), 1, 1, color=MEOH),
        plt.Rectangle((0, 0), 1, 1, facecolor='white', edgecolor=BRRS, lw=0.85, hatch='////'),
    ]
    dx.legend(hd_d, ['P1, meas.', 'P6, meas.', 'P6, OSU bg', 'P6, +BRRS bg'],
              frameon=False, fontsize=6.6, loc='upper right', handlelength=1.0, handleheight=0.85, borderaxespad=0.1)
    dx.set_title('host-background swap', fontsize=8.5, pad=4)

    fig.canvas.draw()
    labels_pos = (
        ('a', axa[0], 0.068, 0.015),
        ('b', bx, 0.068, 0.025),
        ('c', cx, 0.068, 0.025),
        ('d', dx, 0.068, 0.025),
    )
    for lab, ax_, dxl, dy in labels_pos:
        bb = ax_.get_position()
        fig.text(bb.x0 - dxl, bb.y1 + dy, lab, fontsize=10.5, fontweight='bold')

    for ext in ('png', 'pdf'):
        out_p = os.path.join(FIG_DIR, f'rumen_figure3.05.{ext}')
        fig.savefig(out_p, dpi=300 if ext == 'png' else 600)
        print('Saved', out_p)


if __name__ == '__main__':
    main()
