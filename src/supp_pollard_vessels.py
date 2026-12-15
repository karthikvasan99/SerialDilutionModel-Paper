"""Supplementary Figure 2: Pollard (Jin et al.) vessel & habitat breakdown and mucin-contrast scale
(183 x 60 mm, DejaVu Sans 7 pt typography, open spines).
 a  Bray-Curtis dissimilarity across passages 1-6 separately for free-living and carrier-attached habitats
    in each biological replicate vessel (R1, R2, R3).
 b  Vessel-to-vessel reproducibility of the measured mucin contrast (pairwise among R1, R2, R3), setting the experimental ceiling.
 c  Predicted vs measured mucin contrast showing the ~twofold amplitude underestimate (SD_pred / SD_meas = 0.48 free-living, 0.49 attached).
"""
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
PR = os.path.dirname(HERE)
PM03 = os.path.join(PR, 'Paper')
FIG_DIR = os.path.join(PM03, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)
sys.path.insert(0, os.path.join(PR, 'src'))
import thorough_loocv_fixed_b0 as M


def main():
    ck = torch.load(os.path.join(PR, 'Data', 'Pollard_LOOCV_20Seeds_K4.pt'), map_location='cpu', weights_only=False)
    d = M.data
    f = lambda t: t.detach().numpy().astype(float)
    mc = f(d['mucin_c_tensor']); ms = f(d['mucin_s_tensor'])
    pc_m = f(d['plain_c_tensor']); ps_m = f(d['plain_s_tensor'])

    bs = ck['best_seed']
    pc_p = ck['seed_plain_c'][bs].numpy().astype(float)
    ps_p = ck['seed_plain_s'][bs].numpy().astype(float)
    mc_p = ck['seed_mucin_c'][bs].numpy().astype(float)
    ms_p = ck['seed_mucin_s'][bs].numpy().astype(float)

    dis = lambda P, Q: 1.0 - np.minimum(P, Q).sum(-1)  # (3, 6)
    bc_f = dis(ps_p, ps_m)
    bc_a = dis(pc_p, pc_m)
    for v in range(3):
        print(f'R{v+1} mean BC: free={bc_f[v].mean():.3f}, att={bc_a[v].mean():.3f}')

    e = 1e-4
    L = lambda v: np.log10(v + e)
    # Pairwise vessel-to-vessel measured mucin contrast (3, 50)
    dc = L(mc.mean(1)) - L(pc_m.mean(1))
    ds = L(ms.mean(1)) - L(ps_m.mean(1))
    r_vf = [np.corrcoef(ds[i], ds[j])[0, 1] for i in range(3) for j in range(i + 1, 3)]
    r_va = [np.corrcoef(dc[i], dc[j])[0, 1] for i in range(3) for j in range(i + 1, 3)]
    print(f'Vessel-to-vessel mucin contrast r: free={np.round(r_vf, 3)}, att={np.round(r_va, 3)}')

    # Mean contrast across vessels & passages
    a = lambda Z: Z.mean((0, 1))
    cF = (L(a(ms_p)) - L(a(ps_p)), L(a(ms)) - L(a(ps_m)))
    cA = (L(a(mc_p)) - L(a(pc_p)), L(a(mc)) - L(a(pc_m)))
    sd_f = np.std(cF[0]) / np.std(cF[1])
    sd_a = np.std(cA[0]) / np.std(cA[1])
    print(f'Contrast SD ratio (pred/meas): free={sd_f:.3f}, att={sd_a:.3f}')

    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 9.0, 'axes.linewidth': 0.7,
        'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
        'xtick.major.size': 2.8, 'ytick.major.size': 2.8,
        'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
    })
    COLF, COLA = '#2980b9', '#e67e22'
    fig = plt.figure(figsize=(183 / 25.4, 70 / 25.4))
    gs = fig.add_gridspec(1, 3, wspace=0.48, left=0.092, right=0.980, top=0.87, bottom=0.21)
    ax, bx, cx = (fig.add_subplot(gs[0, i]) for i in range(3))

    # (a) BC by vessel & habitat
    px = np.arange(1, 7)
    lss = ['-', '--', ':']
    for v in range(3):
        ax.plot(px, bc_f[v], color=COLF, ls=lss[v], lw=1.1, marker='o', ms=2.6, alpha=0.9)
        ax.plot(px, bc_a[v], color=COLA, ls=lss[v], lw=1.1, marker='s', ms=2.4, alpha=0.9)
    ax.set_xlim(0.7, 6.3); ax.set_ylim(0, 0.50); ax.set_xticks(px); ax.tick_params(labelsize=8.0)
    ax.set_xlabel('Passage', fontsize=9.0); ax.set_ylabel('Bray–Curtis dissim.', fontsize=9.0)
    ha = [
        Line2D([], [], color=COLF, lw=1.2, label=f'free-living ({bc_f.mean():.2f})'),
        Line2D([], [], color=COLA, lw=1.2, label=f'attached ({bc_a.mean():.2f})'),
        Line2D([], [], color='#555', ls='-', lw=0.9, label='R1'),
        Line2D([], [], color='#555', ls='--', lw=0.9, label='R2'),
        Line2D([], [], color='#555', ls=':', lw=0.9, label='R3'),
    ]
    ax.legend(handles=ha[:2], frameon=False, fontsize=7.2, loc='upper right', handlelength=1.4)
    ax.text(0.04, 0.06, '— R1  -- R2  ··· R3', transform=ax.transAxes, fontsize=7.0, color='#555', va='bottom')

    # (b) Vessel-to-vessel noise ceiling
    lo_b, hi_b = -1.5, 2.1
    bx.plot([lo_b, hi_b], [lo_b, hi_b], ls=(0, (3, 2)), color='#9a9a9a', lw=0.8)
    bx.axhline(0, color='#ededed', lw=0.5, zorder=0); bx.axvline(0, color='#ededed', lw=0.5, zorder=0)
    for arr, col in ((ds, COLF), (dc, COLA)):
        xs_v = np.concatenate([arr[i] for i in range(3) for j in range(i + 1, 3)])
        ys_v = np.concatenate([arr[j] for i in range(3) for j in range(i + 1, 3)])
        bx.scatter(xs_v, ys_v, s=9, color=col, alpha=0.65, edgecolor='white', lw=0.25)
    bx.set_xlim(lo_b, hi_b); bx.set_ylim(lo_b, hi_b); bx.set_aspect('equal')
    bx.set_xticks([-1, 0, 1, 2]); bx.set_yticks([-1, 0, 1, 2]); bx.tick_params(labelsize=8.0)
    bx.set_xlabel('Meas. contrast, vessel i', fontsize=8.8); bx.set_ylabel('Meas. contrast, vessel j', fontsize=8.8)
    bx.text(0.04, 0.97, f'r = {min(r_vf):.2f}–{max(r_vf):.2f} (free)', transform=bx.transAxes, fontsize=7.2, color=COLF, va='top')
    bx.text(0.04, 0.85, f'r = {min(r_va):.2f}–{max(r_va):.2f} (att.)', transform=bx.transAxes, fontsize=7.2, color='#b35f12', va='top')

    # (c) Amplitude scaling: x = measured contrast, y = predicted contrast (slope & SD ratio visible)
    lo_c, hi_c = -1.5, 2.1
    cx.plot([lo_c, hi_c], [lo_c, hi_c], ls=(0, (3, 2)), color='#9a9a9a', lw=0.8, label='1:1')
    cx.axhline(0, color='#ededed', lw=0.5, zorder=0); cx.axvline(0, color='#ededed', lw=0.5, zorder=0)
    for (xp, ym), col, sd_r, tc in ((cF, COLF, sd_f, COLF), (cA, COLA, sd_a, '#b35f12')):
        cx.scatter(ym, xp, s=10, color=col, alpha=0.8, edgecolor='white', lw=0.3)
        m_fit, b_fit = np.polyfit(ym, xp, 1)
        xs_l = np.array([ym.min() - 0.1, ym.max() + 0.1])
        cx.plot(xs_l, m_fit * xs_l + b_fit, color=col, lw=1.1, ls='-')
    cx.set_xlim(lo_c, hi_c); cx.set_ylim(lo_c, hi_c); cx.set_aspect('equal')
    cx.set_xticks([-1, 0, 1, 2]); cx.set_yticks([-1, 0, 1, 2]); cx.tick_params(labelsize=8.0)
    cx.set_xlabel('Meas. log$_{10}$(mucin / plain)', fontsize=8.8); cx.set_ylabel('Pred. log$_{10}$(mucin / plain)', fontsize=8.8)
    cx.text(0.04, 0.97, f'SD ratio = {sd_f:.2f} (free)', transform=cx.transAxes, fontsize=7.2, color=COLF, va='top')
    cx.text(0.04, 0.85, f'SD ratio = {sd_a:.2f} (att.)', transform=cx.transAxes, fontsize=7.2, color='#b35f12', va='top')

    fig.canvas.draw()
    for lab, ax_ in (('a', ax), ('b', bx), ('c', cx)):
        bb = ax_.get_position()
        fig.text(bb.x0 - 0.068, bb.y1 + 0.025, lab, fontsize=10.5, fontweight='bold')

    for ext in ('png', 'pdf'):
        out = os.path.join(FIG_DIR, f'supp_pollard_vessels.{ext}')
        fig.savefig(out, dpi=300 if ext == 'png' else 600)
        print('Saved', out)


if __name__ == '__main__':
    main()
