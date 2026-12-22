"""Pollard (Jin et al.) main figure (183 x 104 mm, standardized width & 7 pt typography)
using the locked K=4 best seed selected by min open-loop training KL (Seed 105;
Pollard_LOOCV_20Seeds_K4.pt, dt=0.01) and 300 batched shuffled models. Plain-carrier cultures are zero-shot.
(a) Carrier metacommunity schematic strip (pollard_schematic_strip.03.png).
(b) Plain carriers: predicted vs measured relative abundance, log axes, free-living & carrier-attached.
(c) Bray-Curtis dissimilarity to measured plain-carrier communities by passage (mean of 2 habitats x 3 vessels):
    NICHE best seed (Seed 105), liquid culture, inoculum, and 2.5-97.5% band of 300 shuffled models.
(d) Mucin contrast: predicted vs measured log10(mucin / plain) per strain (eps=1e-4), both communities.
"""
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
PR = os.path.dirname(HERE)
PM03 = os.path.join(PR, 'Paper')
sys.path.insert(0, os.path.join(PR, 'src'))
import thorough_loocv_fixed_b0 as M


def rollout_carrier_shuffles_batched(p0_vec, Theta_b, W, alpha_b, mort_b, ka_b, kd_b, R0_base, B0, c, dt=0.01):
    """Batched 6-passage carrier rollout for M shuffles simultaneously.
    p0_vec: (3, 50), Theta_b: (M, 50, K), alpha_b/mort_b/ka_b/kd_b: (M, 50), W: (K, K), R0_base: (K,)
    Returns (M, 3, 6, 50) for (pc, ps).
    """
    M_s, _, _ = Theta_b.shape
    V, N = p0_vec.shape
    n_steps = int(round(1.0 / dt))
    R0_b = R0_base.reshape(1, 1, -1).expand(M_s, V, -1)

    Nc_curr = torch.zeros((M_s, V, N), dtype=p0_vec.dtype, device=p0_vec.device)
    Ns_curr = p0_vec.unsqueeze(0).expand(M_s, -1, -1) * B0
    preds_c, preds_s = [], []

    for p in range(6):
        if p == 0:
            Nc, Ns, Rt = Nc_curr, Ns_curr, R0_b
        else:
            Nc = torch.clamp(0.20 * Nc_curr, min=0.0)
            Ns = torch.zeros_like(Ns_curr)
            Rt = R0_b
        for _ in range(n_steps):
            Ncc = torch.clamp(Nc, min=0.0)
            Nsc = torch.clamp(Ns, min=0.0)
            Rtc = torch.clamp(Rt, min=0.0)
            gr = torch.einsum('mvk,mnk->mvn', Rtc, Theta_b) - mort_b[:, None, :]
            dNc = Ncc * gr - alpha_b[:, None, :] * (Ncc * Ncc) - kd_b[:, None, :] * Ncc + ka_b[:, None, :] * Nsc
            dNs = Nsc * gr - alpha_b[:, None, :] * (Nsc * Nsc) + kd_b[:, None, :] * Ncc - ka_b[:, None, :] * Nsc
            fl = c * Rtc * torch.einsum('mvn,mnk->mvk', Ncc + Nsc, Theta_b)
            dRt = -fl + torch.matmul(fl, W)
            Nc = Nc + dt * dNc
            Ns = Ns + dt * dNs
            Rt = Rt + dt * dRt
        Nc_curr = torch.clamp(Nc, min=0.0)
        Ns_curr = torch.clamp(Ns, min=0.0)
        preds_c.append(Nc_curr / (Nc_curr.sum(dim=-1, keepdim=True) + 1e-8))
        preds_s.append(Ns_curr / (Ns_curr.sum(dim=-1, keepdim=True) + 1e-8))
    return torch.stack(preds_c, dim=2), torch.stack(preds_s, dim=2)


def main():
    ck = torch.load(os.path.join(PR, 'Data', 'Pollard_LOOCV_20Seeds_K4.pt'),
                    map_location='cpu', weights_only=False)
    f = lambda t: t.detach().numpy().astype(float)
    d = M.data
    e = 1e-4
    L = lambda v: np.log10(v + e)
    X = {k: f(d[k]) for k in ('no_c_tensor', 'mucin_c_tensor', 'mucin_s_tensor', 'plain_c_tensor', 'plain_s_tensor')}

    seeds = ck['seeds']
    pc = ck['ensemble_plain_c'].numpy().astype(float)
    ps = ck['ensemble_plain_s'].numpy().astype(float)
    mc = ck['ensemble_mucin_c'].numpy().astype(float)
    ms = ck['ensemble_mucin_s'].numpy().astype(float)

    dis = lambda P, Q: 1.0 - np.minimum(P, Q).sum(-1)
    both_dis = lambda Pc, Ps: 0.5 * (dis(Pc, X['plain_c_tensor']) + dis(Ps, X['plain_s_tensor'])).mean(0)
    p0 = np.repeat(f(M.p0)[:, None], 6, 1)
    lines = {
        'NICHE': both_dis(pc, ps),
        'mucin-carrier culture': both_dis(X['mucin_c_tensor'], X['mucin_s_tensor']),
        'liquid culture': both_dis(X['no_c_tensor'], X['no_c_tensor']),
        'inoculum': both_dis(p0, p0),
    }

    # 300 batched shuffles of the 20-seed ensemble (same permutation pi applied to all 20 seeds)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    M_SHUF = 300
    rng = np.random.default_rng(0)
    perms = torch.as_tensor(np.array([rng.permutation(50) for _ in range(M_SHUF)]), device=dev)
    p0_dev = M.p0.to(dev)
    eyeK = torch.eye(ck['K'], device=dev)

    shuf_pc_acc = None
    shuf_ps_acc = None
    shuf_mc_acc = None
    shuf_ms_acc = None
    with torch.no_grad():
        for s in seeds:
            sd = ck['seed_states'][s]
            Theta = F.softplus(sd['theta_raw'].to(dev))
            alpha = F.softplus(sd['alpha_raw'].to(dev))
            mort = F.softplus(sd['m_raw'].to(dev))
            ka = F.softplus(sd['k_attach_raw'].to(dev))
            kd = F.softplus(sd['k_detach_raw'].to(dev))
            R0_base = F.softplus(sd['a_base'].to(dev))
            R0_muc = R0_base + F.softplus(sd['a_delta'].to(dev))
            W_sp = F.softplus(sd['w_raw'].to(dev)) * (1.0 - eyeK)
            W = W_sp * torch.clamp(ck['c_w'] / torch.clamp(W_sp.sum(dim=-1, keepdim=True), min=1e-6), max=1.0)
            B0 = F.softplus(sd['b0_raw'].to(dev)) + 0.1
            c = torch.exp(sd['log_c'].to(dev))

            qpc, qps = rollout_carrier_shuffles_batched(
                p0_dev, Theta[perms], W, alpha[perms], mort[perms], ka[perms], kd[perms], R0_base, B0, c, dt=ck['dt']
            )
            qmc, qms = rollout_carrier_shuffles_batched(
                p0_dev, Theta[perms], W, alpha[perms], mort[perms], ka[perms], kd[perms], R0_muc, B0, c, dt=ck['dt']
            )
            z = [t.cpu().numpy().astype(np.float64) for t in (qpc, qps, qmc, qms)]
            shuf_pc_acc = z[0] if shuf_pc_acc is None else shuf_pc_acc + z[0]
            shuf_ps_acc = z[1] if shuf_ps_acc is None else shuf_ps_acc + z[1]
            shuf_mc_acc = z[2] if shuf_mc_acc is None else shuf_mc_acc + z[2]
            shuf_ms_acc = z[3] if shuf_ms_acc is None else shuf_ms_acc + z[3]
    shuf_pc = shuf_pc_acc / len(seeds)
    shuf_ps = shuf_ps_acc / len(seeds)
    shuf_mc = shuf_mc_acc / len(seeds)
    shuf_ms = shuf_ms_acc / len(seeds)

    null = np.array([both_dis(shuf_pc[i], shuf_ps[i]) for i in range(M_SHUF)])
    for k, v in lines.items():
        print(f'{k:22s} dissimilarity by passage {np.round(v, 3)} mean {v.mean():.3f}')
    print('shuffled med:', np.round(np.median(null, 0), 3),
          '2.5-97.5%:', np.round(np.percentile(null, 2.5, 0), 3), np.round(np.percentile(null, 97.5, 0), 3))

    a = lambda Z: Z.mean((0, 1))
    cA = (L(a(mc)) - L(a(pc)), L(a(X['mucin_c_tensor'])) - L(a(X['plain_c_tensor'])))
    cF = (L(a(ms)) - L(a(ps)), L(a(X['mucin_s_tensor'])) - L(a(X['plain_s_tensor'])))
    srF = np.array([np.corrcoef(L(a(shuf_ms[i])) - L(a(shuf_ps[i])), cF[1])[0, 1] for i in range(M_SHUF)])
    srA = np.array([np.corrcoef(L(a(shuf_mc[i])) - L(a(shuf_pc[i])), cA[1])[0, 1] for i in range(M_SHUF)])
    print(f'Mucin contrast SD ratio: free={np.std(cF[0])/np.std(cF[1]):.3f}, att={np.std(cA[0])/np.std(cA[1]):.3f}')
    print(f'Shuffled contrast free: med={np.median(srF):.3f}, max={srF.max():.3f}, exceed={(srF>=np.corrcoef(*cF)[0,1]).sum()}/{M_SHUF}')
    print(f'Shuffled contrast att : med={np.median(srA):.3f}, max={srA.max():.3f}, exceed={(srA>=np.corrcoef(*cA)[0,1]).sum()}/{M_SHUF}')

    # ---- Figure styling: 183 x 112 mm (standardized width & ~9 pt visual typography matching Venturelli/schematic)
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 9.0, 'axes.linewidth': 0.7,
        'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
        'xtick.major.size': 2.8, 'ytick.major.size': 2.8,
        'xtick.minor.size': 1.6, 'ytick.minor.size': 1.6,
        'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
    })

    COLF, COLA = '#2980b9', '#e67e22'
    fig = plt.figure(figsize=(183 / 25.4, 112 / 25.4))
    gs = fig.add_gridspec(1, 3, wspace=0.58, left=0.092, right=0.975, top=0.520, bottom=0.125)

    sch_path = os.path.join(PM03, 'figures', 'pollard_schematic_strip.03.png')
    img = plt.imread(sch_path)
    hS = 0.97 * 183 * img.shape[0] / img.shape[1] / 112
    axS = fig.add_axes([0.015, 0.985 - hS, 0.97, hS])
    axS.imshow(img)
    axS.axis('off')

    bx, cx, dx = (fig.add_subplot(gs[0, i]) for i in range(3))

    def stats_in(axx, rf, ra):
        axx.text(0.04, 0.97, f'r = {rf[0]:.2f}, ρ = {rf[1]:.2f}', transform=axx.transAxes, fontsize=7.6, color=COLF, va='top', ha='left')
        axx.text(0.04, 0.87, f'r = {ra[0]:.2f}, ρ = {ra[1]:.2f}', transform=axx.transAxes, fontsize=7.6, color='#b35f12', va='top', ha='left')

    # (b) parity
    for P, Mv, col in ((ps, X['plain_s_tensor'], COLF), (pc, X['plain_c_tensor'], COLA)):
        bx.scatter(Mv.ravel(), P.ravel(), s=4, color=col, alpha=0.55, edgecolor='none', rasterized=True)
    lo, hi = 1e-6, 1.0
    bx.plot([lo, hi], [lo, hi], ls=(0, (3, 2)), color='#9a9a9a', lw=0.8)
    bx.set_xscale('log'); bx.set_yscale('log'); bx.set_xlim(lo, hi); bx.set_ylim(lo, hi); bx.set_aspect('equal')
    bx.set_xticks([1e-6, 1e-4, 1e-2, 1]); bx.set_yticks([1e-6, 1e-4, 1e-2, 1]); bx.tick_params(labelsize=8.0)
    bx.set_xlabel('Measured rel. abundance', fontsize=9.0); bx.set_ylabel('Predicted rel. abundance', fontsize=9.0)
    rs = [(np.corrcoef(P.ravel(), Mv.ravel())[0, 1], spearmanr(P.ravel(), Mv.ravel())[0])
          for P, Mv in ((ps, X['plain_s_tensor']), (pc, X['plain_c_tensor']))]
    stats_in(bx, rs[0], rs[1])

    # (c) Bray-Curtis dissimilarity by passage
    x = np.arange(1, 7)
    cx.fill_between(x, np.percentile(null, 2.5, 0), np.percentile(null, 97.5, 0), color='#e3e3e3', lw=0)
    sty = {
        'inoculum': dict(color='#9a9a9a', ls=(0, (3, 2)), marker='o'),
        'NICHE': dict(color='#2f7fb8', ls='-', marker='o'),
    }
    for k in ('inoculum', 'NICHE'):
        st = sty[k]
        cx.plot(x, lines[k], color=st['color'], ls=st['ls'], marker=st['marker'],
                ms=3.3 if k == 'NICHE' else 2.5, lw=1.6 if k == 'NICHE' else 1.0)
    labs = [
        ('shuffled', 0.70, '#9a9a9a'),
        ('inoculum', lines['inoculum'][-1], sty['inoculum']['color']),
        ('NICHE', lines['NICHE'][-1], '#2f7fb8'),
    ]
    for t, yy, c in labs:
        cx.text(6.18, yy, t, color=c, fontsize=7.5, va='center')
    cx.set_xlim(0.7, 8.1); cx.set_xticks(x); cx.set_ylim(0.1, 0.85); cx.tick_params(labelsize=8.0)
    cx.set_xlabel('Passage', fontsize=9.0); cx.set_ylabel('Bray–Curtis dissim.', fontsize=9.0)

    # (d) mucin contrast
    for (pr, me), col in ((cF, COLF), (cA, COLA)):
        dx.scatter(pr, me, s=10, color=col, alpha=0.85, edgecolor='white', linewidth=0.3, zorder=3)
    dx.plot([-0.7, 0.7], [-0.7, 0.7], ls=(0, (3, 2)), color='#9a9a9a', lw=0.8)
    dx.axhline(0, color='#d0d0d0', lw=0.5, zorder=0); dx.axvline(0, color='#d0d0d0', lw=0.5, zorder=0)
    rA = (np.corrcoef(*cA)[0, 1], spearmanr(*cA)[0])
    rF = (np.corrcoef(*cF)[0, 1], spearmanr(*cF)[0])
    stats_in(dx, rF, rA)
    dx.set_xlim(-0.35, 0.75); dx.set_ylim(-0.7, 1.95); dx.tick_params(labelsize=8.0)
    dx.set_xlabel('Predicted log$_{10}$(mucin / plain)', fontsize=9.0); dx.set_ylabel('Measured log$_{10}$(mucin / plain)', fontsize=9.0)

    fig.canvas.draw()
    ytop = max(a_.get_position().y1 for a_ in (bx, cx, dx)) + 0.015
    fig.text(0.01, 0.975, 'a', fontsize=10.5, fontweight='bold', color='#2b2b2b', va='bottom')
    for lab, axx in (('b', bx), ('c', cx), ('d', dx)):
        fig.text(0.01 if lab == 'b' else axx.get_position().x0 - 0.075, ytop, lab,
                 fontsize=10.5, fontweight='bold', color='#2b2b2b', va='bottom')

    for ext in ('png', 'pdf'):
        out = os.path.join(PM03, 'figures', f'pollard_figure.10.{ext}')
        fig.savefig(out, dpi=300)
        print('Saved', out)
    plt.close(fig)
    print(f'20-seed ensemble mean plain r/rho:', np.round(rs, 3), '| contrast att:', np.round(rA, 3), '| free:', np.round(rF, 3))


if __name__ == '__main__':
    main()
