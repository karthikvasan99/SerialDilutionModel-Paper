"""
Generate Publication Figure 3 (top strip schematic + 3 quantitative panels) for Jin et al. (Pollard) Dataset
Uses strictly zero-shot LOOCV Winner (Winning_LOOCV_ModularCRM_K4.pt; K=4, c_w=0.85, b0_init=2.0, reg_alpha=2e-5, additive mucin)
(a) Experimental carrier metacommunity protocol schematic (Paper/figures/pollard_schematic_strip.png)
(b) Plain-carrier zero-shot parity on log10 coordinates (supernatant free-living & carrier-attached)
(c) Bray-Curtis dissimilarity by passage (P1-P6): NICHE, liquid culture, inoculum, and 300 parameter shuffles
(d) Mucin contrast: predicted vs measured log10(mucin / plain) across 50 strains
Saves to Paper/figures/Figure2_PlainAgar_ZeroShot_Transfer.{png,pdf}
"""

import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
PAPER_FIG_DIR = os.path.join(PROJECT_ROOT, 'Paper', 'figures')
os.makedirs(PAPER_FIG_DIR, exist_ok=True)
sys.path.insert(0, SCRIPT_DIR)

import thorough_loocv_fixed_b0 as M


def main():
    ckpt_path = os.path.join(PROJECT_ROOT, 'Data', 'Winning_LOOCV_ModularCRM_K4.pt')
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    m = M.ModularCRM(N=50, K=ck['K'], c_w=ck['c_w'], b0_val=ck.get('b0_val', 2.0))
    m.load_state_dict(ck['state_dict'])
    m.eval()

    f = lambda t: t.detach().numpy().astype(float)
    d = M.data
    e = 1e-4
    L = lambda v: np.log10(v + e)
    X = {k: f(d[k]) for k in ('no_c_tensor', 'mucin_c_tensor', 'mucin_s_tensor', 'plain_c_tensor', 'plain_s_tensor')}

    def run(mm):
        with torch.no_grad():
            pc, ps = map(f, mm.forward_carrier(M.p0, is_mucin=False))
            mc, ms = map(f, mm.forward_carrier(M.p0, is_mucin=True))
        return pc, ps, mc, ms

    pc, ps, mc, ms = run(m)
    dis = lambda P, Q: 1 - np.minimum(P, Q).sum(-1)
    both_dis = lambda Pc, Ps: 0.5 * (dis(Pc, X['plain_c_tensor']) + dis(Ps, X['plain_s_tensor'])).mean(0)

    p0 = np.repeat(f(M.p0)[:, None], 6, 1)
    lines = {
        'NICHE': both_dis(pc, ps),
        'mucin-carrier culture': both_dis(X['mucin_c_tensor'], X['mucin_s_tensor']),
        'liquid culture': both_dis(X['no_c_tensor'], X['no_c_tensor']),
        'inoculum': both_dis(p0, p0),
    }

    sd0 = {k: v.clone() for k, v in m.state_dict().items()}
    rng = np.random.default_rng(0)
    null = []
    for _ in range(300):
        perm = torch.as_tensor(rng.permutation(50))
        sd = {k: v.clone() for k, v in sd0.items()}
        for key in ('theta_raw', 'alpha_raw', 'k_attach_raw', 'k_detach_raw'):
            sd[key] = sd0[key][perm]
        m.load_state_dict(sd)
        qc, qs, _, _ = run(m)
        null.append(both_dis(qc, qs))
    m.load_state_dict(sd0)
    null = np.array(null)

    for k, v in lines.items():
        print(f"{k:22s} dissimilarity by passage {np.round(v, 3)} mean {v.mean():.3f}")
    print("shuffled 2.5-97.5%:", np.round(np.percentile(null, 2.5, 0), 3), np.round(np.percentile(null, 97.5, 0), 3))

    a = lambda Z: Z.mean((0, 1))
    cA = (L(a(mc)) - L(a(pc)), L(a(X['mucin_c_tensor'])) - L(a(X['plain_c_tensor'])))
    cF = (L(a(ms)) - L(a(ps)), L(a(X['mucin_s_tensor'])) - L(a(X['plain_s_tensor'])))

    # ---- Figure styling (170 mm x 98 mm)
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

    COLF, COLA = '#2980b9', '#e67e22'
    fig = plt.figure(figsize=(170 / 25.4, 98 / 25.4))
    gs = fig.add_gridspec(1, 3, wspace=0.75, left=0.08, right=0.97, top=0.545, bottom=0.11)

    sch_path = os.path.join(PAPER_FIG_DIR, 'pollard_schematic_strip.png')
    img = plt.imread(sch_path)
    hS = 0.97 * 170 * img.shape[0] / img.shape[1] / 98
    axS = fig.add_axes([0.015, 0.985 - hS, 0.97, hS])
    axS.imshow(img)
    axS.axis('off')

    bx, cx, dx = (fig.add_subplot(gs[0, i]) for i in range(3))

    def stats_in(axx, rf, ra):
        axx.text(0.04, 0.97, f'r = {rf[0]:.2f}, ρ = {rf[1]:.2f}', transform=axx.transAxes, fontsize=6, color=COLF, va='top', ha='left')
        axx.text(0.04, 0.89, f'r = {ra[0]:.2f}, ρ = {ra[1]:.2f}', transform=axx.transAxes, fontsize=6, color='#b35f12', va='top', ha='left')

    # (b) parity
    for P, Mv, col in ((ps, X['plain_s_tensor'], COLF), (pc, X['plain_c_tensor'], COLA)):
        bx.scatter(Mv.ravel(), P.ravel(), s=3, color=col, alpha=0.55, edgecolor='none', rasterized=True)
    lo, hi = 1e-6, 1.0
    bx.plot([lo, hi], [lo, hi], ls=(0, (3, 2)), color='#9a9a9a', lw=0.7)
    bx.set_xscale('log')
    bx.set_yscale('log')
    bx.set_xlim(lo, hi)
    bx.set_ylim(lo, hi)
    bx.set_aspect('equal')
    bx.set_xticks([1e-6, 1e-4, 1e-2, 1])
    bx.set_yticks([1e-6, 1e-4, 1e-2, 1])
    bx.set_xlabel('Measured relative abundance')
    bx.set_ylabel('Predicted relative abundance')
    rs = [(np.corrcoef(P.ravel(), Mv.ravel())[0, 1], spearmanr(P.ravel(), Mv.ravel())[0]) for P, Mv in ((ps, X['plain_s_tensor']), (pc, X['plain_c_tensor']))]
    stats_in(bx, rs[0], rs[1])

    # (c) Bray-Curtis dissimilarity by passage
    x = np.arange(1, 7)
    cx.fill_between(x, np.percentile(null, 2.5, 0), np.percentile(null, 97.5, 0), color='#e3e3e3', lw=0)
    sty = {
        'inoculum': dict(color='#9a9a9a', ls=(0, (3, 2)), marker='o'),
        'liquid culture': dict(color='#7a7a7a', ls=(0, (1, 1.2)), marker='s'),
        'mucin-carrier culture': dict(color='#4d4d4d', ls='-', marker='D'),
        'NICHE': dict(color='#2f7fb8', ls='-', marker='o'),
    }
    for k in ('inoculum', 'liquid culture', 'NICHE'):
        st = sty[k]
        cx.plot(x, lines[k], color=st['color'], ls=st['ls'], marker=st['marker'], ms=3 if k == 'NICHE' else 2.3, lw=1.5 if k == 'NICHE' else 0.9)
    labs = [
        ('shuffled', 0.75, '#9a9a9a'),
        ('inoculum', 0.645, sty['inoculum']['color']),
        ('liquid', 0.555, sty['liquid culture']['color']),
        ('NICHE', lines['NICHE'][-1], '#2f7fb8'),
    ]
    for t, yy, c in labs:
        cx.text(6.25, yy, t, color=c, fontsize=6, va='center')
    cx.set_xlim(0.7, 6.2)
    cx.set_xticks(x)
    cx.set_ylim(0.1, 0.85)
    cx.set_xlabel('Passage')
    cx.set_ylabel('Bray–Curtis dissimilarity')

    # (d) mucin contrast
    for (pr, me), col in ((cF, COLF), (cA, COLA)):
        dx.scatter(pr, me, s=8, color=col, alpha=0.85, edgecolor='white', linewidth=0.3, zorder=3)
    dx.plot([-0.7, 0.7], [-0.7, 0.7], ls=(0, (3, 2)), color='#9a9a9a', lw=0.7)
    dx.axhline(0, color='#d0d0d0', lw=0.5, zorder=0)
    dx.axvline(0, color='#d0d0d0', lw=0.5, zorder=0)
    rA = (np.corrcoef(*cA)[0, 1], spearmanr(*cA)[0])
    rF = (np.corrcoef(*cF)[0, 1], spearmanr(*cF)[0])
    stats_in(dx, rF, rA)
    dx.set_xlim(-0.3, 0.7)
    dx.set_ylim(-0.7, 1.95)
    dx.set_xlabel('Predicted log$_{10}$(mucin / plain)')
    dx.set_ylabel('Measured log$_{10}$(mucin / plain)')

    fig.canvas.draw()
    ytop = max(a_.get_position().y1 for a_ in (bx, cx, dx)) + 0.015
    fig.text(0.01, 0.975, 'a', fontsize=8, fontweight='bold', color='#2b2b2b', va='bottom')
    for lab, axx in (('b', bx), ('c', cx), ('d', dx)):
        fig.text(0.01 if lab == 'b' else axx.get_position().x0 - 0.075, ytop, lab, fontsize=8, fontweight='bold', color='#2b2b2b', va='bottom')

    out_png = os.path.join(PAPER_FIG_DIR, 'Figure2_PlainAgar_ZeroShot_Transfer.png')
    out_pdf = os.path.join(PAPER_FIG_DIR, 'Figure2_PlainAgar_ZeroShot_Transfer.pdf')
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_png}; r/rho plain {np.round(rs, 3)} contrast att {np.round(rA, 3)} free {np.round(rF, 3)}")


if __name__ == '__main__':
    main()
