"""Supplementary Figure 3: Rumen cross-host validation, relative abundance parity, and enrichment contrast
(183 x 114 mm, DejaVu Sans 7 pt typography, open spines; K=3 two-branch 1:11/1:26+2K best validation-KL seed
[Seed 108] + 1,000 shuffled Seed-108 models).
 a-c  Bray-Curtis dissimilarity by passage (2-6) for BRRS 5-psi cultures under H2:CO2, +methanol, and +TMA,
      against first-passage, OSU culture, and 2.5-97.5% band of 1,000 shuffled Seed-108 models.
 d    Overall relative abundance parity across all 3 media & passages 2-6 (log-log axes), with 1,000-shuffle null inset.
 e    TMA vs methanol enrichment ratio (P6/P1 contrast with 1% soft threshold eps=0.01, 58 organisms).
 f    1,000-shuffle null distribution for the enrichment contrast (with and without the shared P1 denominator).
"""
import os
import numpy as np
import torch
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PR = os.path.dirname(HERE)
PM03 = os.path.join(PR, 'Paper')
DATA_DIR = os.path.join(PR, 'Data')
FIG_DIR = os.path.join(PM03, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)


def _euler_batch(N_start, R_start, Thb, alb, W, c, DT):
    NS = int(round(1.0 / DT))
    N, R = N_start.clone(), R_start.clone()
    for _ in range(NS):
        N = torch.clamp(N, min=0.0)
        R = torch.clamp(R, min=0.0)
        fl = c * R * torch.einsum('sn,snk->sk', N, Thb)
        N = N + DT * (N * torch.einsum('sk,snk->sn', R, Thb) - alb * N * N)
        R = R + DT * (-fl + fl @ W)
    N, R = torch.clamp(N, min=0.0), torch.clamp(R, min=0.0)
    bad = (~torch.isfinite(N).all(1)) | (~torch.isfinite(R).all(1))
    if bad.any() and DT > 1e-4:
        N_sub, R_sub = _euler_batch(N_start[bad], R_start[bad], Thb[bad], alb[bad], W, c, DT / 10.0)
        N[bad], R[bad] = N_sub, R_sub
    return N, R


def roll_batch(x0, R0t, R0h, Thb, alb, W, B0, c, D_TUBE, D_HARV, EPS, DT):
    inv_t, fresh_t = 1.0 / D_TUBE, (D_TUBE - 1.0) / D_TUBE
    inv_h, fresh_h = 1.0 / D_HARV, (D_HARV - 1.0) / D_HARV
    S = x0.shape[0]
    N_tube = x0 * B0
    R_tube = R0t[None].repeat(S, 1)
    out = []
    with torch.no_grad():
        for ps in range(1, 6):
            Ri_h = (R_tube * inv_h + fresh_h * R0h[None]) if ps > 1 else R0h[None].repeat(S, 1)
            N0_h = torch.clamp(N_tube * inv_h, min=0.0) + EPS * (B0 * inv_h)
            Nf_h, _ = _euler_batch(N0_h, Ri_h, Thb, alb, W, c, DT)
            out.append(Nf_h / (Nf_h.sum(1, keepdim=True) + 1e-12))
            if ps < 5:
                Ri_t = (R_tube * inv_t + fresh_t * R0t[None]) if ps > 1 else R0t[None].repeat(S, 1)
                N0_t = torch.clamp(N_tube * inv_t, min=0.0) + EPS * (B0 * inv_t)
                N_tube, R_tube = _euler_batch(N0_t, Ri_t, Thb, alb, W, c, DT)
    return torch.stack(out).cpu().numpy()


def main():
    raw = torch.load(os.path.join(DATA_DIR, 'German_processed_data.pt'), map_location='cpu', weights_only=False)
    ck = torch.load(os.path.join(DATA_DIR, 'German_11_26_gas2K_20Seeds.pt'), map_location='cpu', weights_only=False)

    rt = torch.stack(list(raw['trajectories'].values()), 0)
    d91 = rt[:, :, rt.amax(dim=(0, 1)) >= 0.01]
    sh = (d91[:6].sum((0, 1)) > 0) & (d91[6:].sum((0, 1)) > 0)
    r81 = d91[:, :, sh]
    rel = r81 / r81.sum(-1, keepdim=True)
    r74 = r81[:, :, (rel[6:, 0, :] > 0).any(0)]
    U = (r74 / r74.sum(-1, keepdim=True)).double().numpy()
    bs = ck['best_seed']
    E = ck['seed_preds'][bs].double().numpy()
    E = E / E.sum(-1, keepdims=True)

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    M_SHUF = 1000
    rng = np.random.default_rng(0)
    perms = torch.as_tensor(np.array([rng.permutation(74) for _ in range(M_SHUF)]), device=dev)
    D_TUBE, D_HARV = float(ck['d_tube']), float(ck['d_harv'])
    EPS, DT = float(ck['eps_seed']), float(ck['dt'])

    media = [('H$_2$:CO$_2$', 0), ('H$_2$:CO$_2$ + methanol', 2), ('H$_2$:CO$_2$ + TMA', 4)]
    shuf_pr = {ci: np.zeros((5, M_SHUF, 74), dtype=np.float64) for _, ci in media}
    sp = ck['seed_params'][bs]
    Th = sp['Theta'].double().to(dev)
    al = sp['alpha'].double().to(dev)
    W = sp['W'].double().to(dev)
    R0t = sp['R0_table'].double().to(dev)
    R0h = sp['R0_harv_table'].double().to(dev)
    B0, c = float(sp['B0']), float(sp['c'])
    Thb, alb = Th[perms], al[perms]
    for _, ci in media:
        x0 = torch.as_tensor(U[ci, 0], device=dev, dtype=torch.float64)[None].repeat(M_SHUF, 1)
        shuf_pr[ci] = roll_batch(x0, R0t[ci], R0h[ci], Thb, alb, W, B0, c, D_TUBE, D_HARV, EPS, DT)

    bc = lambda a, b: 1.0 - np.minimum(a, b).sum(-1)

    # Overall relative abundance parity
    X_t = U[[0, 2, 4], 1:].reshape(-1)
    X_n = E[[0, 2, 4]].reshape(-1)
    shuf_mat = np.stack([shuf_pr[ci] for _, ci in media], 0).transpose(2, 0, 1, 3).reshape(M_SHUF, -1)
    L1 = lambda v: np.log10(v + 0.01)
    r_lin = np.corrcoef(X_n, X_t)[0, 1]
    r_log = np.corrcoef(L1(X_n), L1(X_t))[0, 1]
    r_shuf_lin = np.array([np.corrcoef(shuf_mat[i], X_t)[0, 1] for i in range(M_SHUF)])
    r_shuf_log = np.array([np.corrcoef(L1(shuf_mat[i]), L1(X_t))[0, 1] for i in range(M_SHUF)])
    p_rlin = ((r_shuf_lin >= r_lin).sum() + 1) / (M_SHUF + 1)
    p_rlog = ((r_shuf_log >= r_log).sum() + 1) / (M_SHUF + 1)

    # Enrichment contrast at eps = 1% (58 detected species)
    iM, iT = 2, 4
    det = (U[iM, 0] > 0) | (U[iM, -1] > 0) | (U[iT, 0] > 0) | (U[iT, -1] > 0)
    cB = lambda pT, pM: ((L1(pT) - L1(U[iT, 0])) - (L1(pM) - L1(U[iM, 0])))[..., det]
    measB = ((L1(U[iT, -1]) - L1(U[iT, 0])) - (L1(U[iM, -1]) - L1(U[iM, 0])))[det]
    nB = cB(E[iT, -1], E[iM, -1])
    oB = ((L1(U[iT + 6, -1]) - L1(U[iT + 6, 0])) - (L1(U[iM + 6, -1]) - L1(U[iM + 6, 0])))[det]
    sB = cB(shuf_pr[4][-1], shuf_pr[2][-1])
    r_e = np.corrcoef(nB, measB)[0, 1]
    rho_e = spearmanr(nB, measB).statistic
    r_o = np.corrcoef(oB, measB)[0, 1]
    null_r_p1 = np.array([np.corrcoef(sB[i], measB)[0, 1] for i in range(M_SHUF)])
    # P6-only contrast without shared P1 denominator
    meas6 = (L1(U[iT, -1]) - L1(U[iM, -1]))[det]
    n6 = (L1(E[iT, -1]) - L1(E[iM, -1]))[det]
    s6 = (L1(shuf_pr[4][-1]) - L1(shuf_pr[2][-1]))[:, det]
    r_p6 = np.corrcoef(n6, meas6)[0, 1]
    null_r_p6 = np.array([np.corrcoef(s6[i], meas6)[0, 1] for i in range(M_SHUF)])
    print(f'BC means: H2={bc(E[0], U[0,1:]).mean():.4f} (shuf_med={np.median(bc(shuf_pr[0], U[0,1:][:,None,:]).mean(0)):.4f}), '
          f'MeOH={bc(E[2], U[2,1:]).mean():.4f} (shuf_med={np.median(bc(shuf_pr[2], U[2,1:][:,None,:]).mean(0)):.4f}), '
          f'TMA={bc(E[4], U[4,1:]).mean():.4f} (shuf_med={np.median(bc(shuf_pr[4], U[4,1:][:,None,:]).mean(0)):.4f})')
    print(f'Rel abund log10(+1%): r={r_log:.3f} (p={p_rlog:.4f}, shuf_med={np.median(r_shuf_log):.3f}, shuf_max={r_shuf_log.max():.3f}), '
          f'linear: r={r_lin:.3f} (p={p_rlin:.4f})')
    print(f'Enrichment eps=1%: P6/P1 r={r_e:.3f} (rho={rho_e:.3f}, OSU={r_o:.3f}, p={(null_r_p1>=r_e).sum()+1}/1001) | P6only r={r_p6:.3f} (p={(null_r_p6>=r_p6).sum()+1}/1001)')

    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 9.0, 'axes.linewidth': 0.7,
        'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
        'xtick.major.size': 2.8, 'ytick.major.size': 2.8,
        'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
    })
    NICHE, HI, MEOH, TMA, BASEC = '#2f7fb8', '#e67e22', '#7b5ea7', '#2a9d8f', '#5c5c5c'

    fig = plt.figure(figsize=(183 / 25.4, 130 / 25.4))
    gs = fig.add_gridspec(
        2, 3, height_ratios=[0.95, 1.05],
        hspace=0.52, wspace=0.45, left=0.088, right=0.985, top=0.925, bottom=0.105
    )

    # ---- Row 1: a-c Bray-Curtis by passage
    x = np.arange(2, 7)
    ax_bc = []
    for k, (ttl, ci) in enumerate(media):
        ax = fig.add_subplot(gs[0, k])
        ax_bc.append(ax)
        meas = U[ci, 1:]
        nb = bc(E[ci], meas)
        t1b = bc(np.repeat(U[ci, :1], 5, 0), meas)
        osub = bc(U[ci + 6, 1:], meas)
        sb = bc(shuf_pr[ci], meas[:, None, :])  # (5, 1000)
        pval = ((sb.mean(0) <= nb.mean()).sum() + 1) / (M_SHUF + 1)

        ax.fill_between(x, np.percentile(sb, 2.5, 1), np.percentile(sb, 97.5, 1), color='#e5e5e5', lw=0, label='shuffled (95%)')
        ax.plot(x, t1b, color='#9a9a9a', ls=(0, (3, 2)), marker='o', ms=2.5, lw=1.0, label='first passage')
        ax.plot(x, osub, color='#4d4d4d', ls=(0, (1, 1.2)), marker='s', ms=2.4, lw=1.0, label='OSU culture')
        ax.plot(x, nb, color=NICHE, marker='o', ms=3.0, lw=1.5, label='NICHE')
        ax.set_ylim(0, 0.94); ax.set_xlim(1.7, 6.3); ax.set_xticks(x)
        ax.set_xlabel('Passage', labelpad=1.5, fontsize=9.0); ax.set_title(ttl, fontsize=8.8, pad=4)
        ax.tick_params(labelsize=8.0)
        p_txt = f'P = {pval:.3f}'
        ax.text(0.04, 0.05, f'NICHE {nb.mean():.2f} ({p_txt})', transform=ax.transAxes, color=NICHE, fontsize=7.0)
        if k == 0:
            ax.set_ylabel('Bray–Curtis dissim.', labelpad=2, fontsize=9.0)
            ax.legend(frameon=False, fontsize=6.4, loc='upper left', ncol=2, handlelength=1.2, columnspacing=0.6)
        else:
            ax.set_yticklabels([])

    # ---- Row 2 d: Overall relative abundance parity
    dx = fig.add_subplot(gs[1, 0])
    for (_, ci), col, lbl in zip(media, (BASEC, MEOH, TMA), ('H$_2$:CO$_2$', '+MeOH', '+TMA')):
        xt = U[ci, 1:].ravel()
        xn = E[ci].ravel()
        ok = (xt > 1e-3) & (xn > 1e-3)
        dx.scatter(xt[ok], xn[ok], s=6, color=col, alpha=0.45, edgecolor='none', rasterized=True, label=lbl)
    lo, hi = 1e-3, 1.0
    dx.plot([lo, hi], [lo, hi], ls=(0, (3, 2)), color='#9a9a9a', lw=0.8)
    dx.set_xscale('log'); dx.set_yscale('log'); dx.set_xlim(lo, hi); dx.set_ylim(lo, hi); dx.set_aspect('equal')
    dx.set_xticks([1e-3, 1e-2, 1e-1, 1]); dx.set_yticks([1e-3, 1e-2, 1e-1, 1]); dx.tick_params(labelsize=8.0)
    dx.set_xlabel('Measured rel. abund.', labelpad=1.5, fontsize=9.0); dx.set_ylabel('Predicted rel. abund.', labelpad=1.5, fontsize=9.0)
    plog_s = 'P < 0.001' if p_rlog < 0.001 else f'P = {p_rlog:.3f}'
    plin_s = 'P < 0.001' if p_rlin < 0.001 else f'P = {p_rlin:.3f}'
    dx.text(0.04, 0.97, f'r$_{{\\log}}$ = {r_log:.2f} ({plog_s})\nr$_{{\\mathrm{{lin}}}}$ = {r_lin:.2f} ({plin_s})',
            transform=dx.transAxes, va='top', fontsize=7.0, color='#2b2b2b')
    ins_d = dx.inset_axes([0.56, 0.09, 0.40, 0.25])
    ins_d.hist(r_shuf_log, bins=np.linspace(0.35, 0.80, 22), color='#cfcfcf', edgecolor='white', lw=0.3)
    ins_d.axvline(r_log, color=NICHE, lw=1.3)
    ins_d.set_yticks([]); ins_d.spines['left'].set_visible(False)
    ins_d.set_xticks([0.4, 0.6, 0.8]); ins_d.tick_params(labelsize=6.2, length=1.5)
    ins_d.set_title('shuf r$_{log}$', fontsize=6.4, pad=1, color='#666'); ins_d.patch.set_alpha(0)

    # ---- Row 2 e: Enrichment ratio at eps = 1%
    ex = fig.add_subplot(gs[1, 1])
    lim_e = (-1.9, 2.55)
    ex.plot(lim_e, lim_e, ls=(0, (3, 2)), color='#9a9a9a', lw=0.8)
    ex.axhline(0, color='#ededed', lw=0.5, zorder=0); ex.axvline(0, color='#ededed', lw=0.5, zorder=0)
    m0 = np.arange(len(nB)) != 0
    ex.scatter(nB[m0], measB[m0], s=12, color=NICHE, alpha=0.82, edgecolor='white', lw=0.3, zorder=3)
    ex.scatter(nB[0], measB[0], s=26, color=HI, edgecolor='white', lw=0.4, zorder=4)
    ex.annotate('$\\it{Methanomicrobium}$', (nB[0], measB[0]), xytext=(nB[0] - 0.15, measB[0] - 0.72),
                ha='center', fontsize=6.8, color=HI,
                arrowprops=dict(arrowstyle='-', color=HI, lw=0.5, shrinkA=0, shrinkB=2.5))
    ex.set_xlim(lim_e); ex.set_ylim(lim_e); ex.set_aspect('equal'); ex.tick_params(labelsize=8.0)
    ex.set_xticks([-1, 0, 1, 2]); ex.set_yticks([-1, 0, 1, 2])
    ex.set_xlabel('Predicted enrich. ($\\epsilon = 1\\%$)', labelpad=1.5, fontsize=9.0)
    ex.set_ylabel('Measured enrich. ($\\epsilon = 1\\%$)', labelpad=1.5, fontsize=9.0)
    ex.text(0.04, 0.97, f'NICHE r = {r_e:.2f}, ρ = {rho_e:.2f}\nOSU r = {r_o:.2f}',
            transform=ex.transAxes, va='top', fontsize=7.0, color='#2b2b2b')

    # ---- Row 2 f: 1,000-shuffle null distributions for enrichment contrast
    fx = fig.add_subplot(gs[1, 2])
    bins_f = np.linspace(-0.45, 0.80, 28)
    med_p1 = float(np.median(null_r_p1))
    med_p6 = float(np.median(null_r_p6))
    fx.hist(null_r_p1, bins=bins_f, color='#b8cde0', edgecolor='white', lw=0.3, alpha=0.85, label=f'P6/P1 shuf. (med. {med_p1:.2f})')
    fx.hist(null_r_p6, bins=bins_f, color='#d4d4d4', edgecolor='white', lw=0.3, alpha=0.85, label=f'P6-only shuf. (med. {med_p6:.2f})')
    ymax_l = 138
    fx.vlines(r_e, 0, ymax_l, color=NICHE, lw=1.6, label=f'NICHE P6/P1 ({r_e:.2f}, P={((null_r_p1>=r_e).sum()+1)/1001:.2f})')
    fx.vlines(r_o, 0, ymax_l, color='#4d4d4d', lw=1.2, ls=(0, (1.5, 1.2)), label=f'OSU P6/P1 ({r_o:.2f})')
    fx.vlines(r_p6, 0, ymax_l, color=TMA, lw=1.5, ls='--', label=f'NICHE P6-only ({r_p6:.2f}, P={((null_r_p6>=r_p6).sum()+1)/1001:.2f})')
    fx.set_xlim(-0.45, 0.80); fx.set_ylim(0, 252); fx.tick_params(labelsize=8.0)
    fx.set_xlabel('Enrich. contrast r', labelpad=1.5, fontsize=9.0); fx.set_ylabel('Shuffled models (of 1,000)', labelpad=1.5, fontsize=9.0)
    fx.legend(frameon=False, fontsize=6.2, loc='upper left', handlelength=1.2)

    fig.canvas.draw()
    for lab, ax_ in (('a', ax_bc[0]), ('b', ax_bc[1]), ('c', ax_bc[2]), ('d', dx), ('e', ex), ('f', fx)):
        bb = ax_.get_position()
        fig.text(bb.x0 - 0.062, bb.y1 + 0.018, lab, fontsize=10.5, fontweight='bold')

    for ext in ('png', 'pdf'):
        out = os.path.join(FIG_DIR, f'supp_rumen_validation.{ext}')
        fig.savefig(out, dpi=300 if ext == 'png' else 600)
        print('Saved', out)


if __name__ == '__main__':
    main()
