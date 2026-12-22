"""Combined Figure 3 (Rumen cross-host prediction & mechanism, 183 x 134 mm, 9 pt typography)
using the locked K=3 two-branch 20-seed ensemble mean (German_11_26_gas2K_20Seeds.pt, dt=0.01:
1:11 propagation tube -> 1:26 harvest bottle with +2K headspace-gas shift) + 300 shuffled 20-seed ensembles.
 a  Predicted vs measured BRRS 5-psi relative abundances across all 3 media and passages 2-6 (log-log scatter).
 b  Mean Bray-Curtis dissimilarity by passage (P2-P6) across the three 5-psi media vs first passage
    and 2.5-97.5% band of 300 shuffled 20-seed ensembles.
 c  Linear change (P6 - P1) in BRRS 5-psi Methanomicrobium relative abundance: measured vs NICHE.
 d  Basis-invariant 20-seed ensemble growth-rate gains <dg_MeOH> vs <dg_TMA>.
 e  Host-background counterfactual in OSU 5-psi cultures (Methanomicrobium held fixed at measured OSU P1).
"""
import os
import numpy as np
import torch
from scipy.stats import spearmanr, pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PR = os.path.dirname(HERE)
PM03 = os.path.join(PR, 'Paper')
DATA_DIR = os.path.join(PR, 'Data')
FIG_DIR = os.path.join(PM03, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)


def _euler_step(N0, R0_in, Th, W, al, mt, c, DT, NS):
    N, R = N0, R0_in
    for _ in range(NS):
        N = torch.clamp(N, min=0.0)
        R = torch.clamp(R, min=0.0)
        fl = c * R * (N @ Th)
        N = N + DT * (N * (R @ Th.T - mt) - al * N * N)
        R = R + DT * (-fl + fl @ W)
    return torch.clamp(N, min=0.0), torch.clamp(R, min=0.0)


def _euler_batch(N_start, R_start, Thb, alb, mtb, W, c, DT, NS):
    N, R = N_start.clone(), R_start.clone()
    for _ in range(NS):
        N = torch.clamp(N, min=0.0)
        R = torch.clamp(R, min=0.0)
        fl = c * R * torch.einsum('sn,snk->sk', N, Thb)
        N = N + DT * (N * (torch.einsum('sk,snk->sn', R, Thb) - mtb) - alb * N * N)
        R = R + DT * (-fl + fl @ W)
    N, R = torch.clamp(N, min=0.0), torch.clamp(R, min=0.0)
    bad = (~torch.isfinite(N).all(1)) | (~torch.isfinite(R).all(1))
    if bad.any() and DT > 1e-4:
        N_sub, R_sub = _euler_batch(N_start[bad], R_start[bad], Thb[bad], alb[bad], mtb[bad], W, c, DT / 10.0, int(round(1.0 / (DT / 10.0))))
        N[bad], R[bad] = N_sub, R_sub
    return N, R


def _roll_batch(x0, R0t, R0h, Thb, alb, mtb, W, B0, c, D_TUBE, D_HARV, EPS, DT):
    inv_t, fresh_t = 1.0 / D_TUBE, (D_TUBE - 1.0) / D_TUBE
    inv_h, fresh_h = 1.0 / D_HARV, (D_HARV - 1.0) / D_HARV
    S = x0.shape[0]
    NS = int(round(1.0 / DT))
    N_tube = x0 * B0
    R_tube = R0t[None].repeat(S, 1)
    out = []
    with torch.no_grad():
        for ps in range(1, 6):
            Ri_h = (R_tube * inv_h + fresh_h * R0h[None]) if ps > 1 else R0h[None].repeat(S, 1)
            N0_h = torch.clamp(N_tube * inv_h, min=0.0) + EPS * (B0 * inv_h)
            Nf_h, _ = _euler_batch(N0_h, Ri_h, Thb, alb, mtb, W, c, DT, NS)
            out.append(Nf_h / (Nf_h.sum(1, keepdim=True) + 1e-12))
            if ps < 5:
                Ri_t = (R_tube * inv_t + fresh_t * R0t[None]) if ps > 1 else R0t[None].repeat(S, 1)
                N0_t = torch.clamp(N_tube * inv_t, min=0.0) + EPS * (B0 * inv_t)
                N_tube, R_tube = _euler_batch(N0_t, Ri_t, Thb, alb, mtb, W, c, DT, NS)
    return torch.stack(out).cpu().numpy()


def roll_ens(ck, x0, cond_idx, dev=torch.device('cpu')):
    D_TUBE = float(ck['d_tube'])
    D_HARV = float(ck['d_harv'])
    inv_t, fresh_t = 1.0 / D_TUBE, (D_TUBE - 1.0) / D_TUBE
    inv_h, fresh_h = 1.0 / D_HARV, (D_HARV - 1.0) / D_HARV
    EPS = float(ck['eps_seed'])
    DT = float(ck['dt'])
    NS = int(round(1.0 / DT))
    x0_t = torch.as_tensor(x0, dtype=torch.float64, device=dev)[None]
    acc = np.zeros(5, dtype=np.float64)
    with torch.no_grad():
        for s in ck['seeds']:
            sp = ck['seed_params'][s]
            Th = sp['Theta'].double().to(dev)
            W = sp['W'].double().to(dev)
            al = sp['alpha'].double().to(dev)
            mt = sp['mort'].double().to(dev)
            R0t = sp['R0_table'].double().to(dev)[cond_idx][None]
            R0h = sp['R0_harv_table'].double().to(dev)[cond_idx][None]
            B0 = float(sp['B0'])
            c = float(sp['c'])
            N_tube = x0_t * B0
            R_tube = R0t.clone()
            preds = []
            for ps in range(1, 6):
                Ri_h = (R_tube * inv_h + fresh_h * R0h) if ps > 1 else R0h.clone()
                N0_h = torch.clamp(N_tube * inv_h, min=0.0) + EPS * (B0 * inv_h)
                Nf_h, _ = _euler_step(N0_h, Ri_h, Th, W, al, mt, c, DT, NS)
                preds.append(float((Nf_h / (Nf_h.sum(-1, keepdim=True) + 1e-12))[0, 0]))
                if ps < 5:
                    Ri_t = (R_tube * inv_t + fresh_t * R0t) if ps > 1 else R0t.clone()
                    N0_t = torch.clamp(N_tube * inv_t, min=0.0) + EPS * (B0 * inv_t)
                    N_tube, R_tube = _euler_step(N0_t, Ri_t, Th, W, al, mt, c, DT, NS)
            acc += np.array(preds)
    return acc / len(ck['seeds'])


def main():
    raw = torch.load(os.path.join(DATA_DIR, 'German_processed_data.pt'), map_location='cpu', weights_only=False)
    ck = torch.load(os.path.join(DATA_DIR, 'German_11_26_gas2K_20Seeds.pt'), map_location='cpu', weights_only=False)
    seeds = ck['seeds']

    rt = torch.stack(list(raw['trajectories'].values()), 0)
    d91 = rt[:, :, rt.amax(dim=(0, 1)) >= 0.01]
    sh = (d91[:6].sum((0, 1)) > 0) & (d91[6:].sum((0, 1)) > 0)
    r81 = d91[:, :, sh]
    rel = r81 / r81.sum(-1, keepdim=True)
    r74 = r81[:, :, (rel[6:, 0, :] > 0).any(0)]
    U = (r74 / r74.sum(-1, keepdim=True)).double().numpy()
    E = ck['ensemble_preds'].double().numpy()
    E = E / E.sum(-1, keepdims=True)

    # Basis-invariant 20-seed ensemble mean growth-rate gains from adding MeOH and TMA vs H2:CO2
    dM = np.mean([ck['seed_params'][s]['Theta'].double().numpy() @ (ck['seed_params'][s]['R0_table'].double().numpy()[2] - ck['seed_params'][s]['R0_table'].double().numpy()[0]) for s in seeds], axis=0)
    dT = np.mean([ck['seed_params'][s]['Theta'].double().numpy() @ (ck['seed_params'][s]['R0_table'].double().numpy()[4] - ck['seed_params'][s]['R0_table'].double().numpy()[0]) for s in seeds], axis=0)
    non0 = np.arange(74) != 0
    pref_m = (dM > dT) & non0
    other = (~pref_m) & non0
    og_p1_brrs = 100.0 * U[2, 0, pref_m].sum()
    og_p1_osu = 100.0 * U[8, 0, pref_m].sum()
    print(f'20-seed ensemble | MeOH-preferring taxa (dM > dT): {int(pref_m.sum())}; '
          f'BRRS P1={og_p1_brrs:.2f}%, OSU P1={og_p1_osu:.2f}% | M.sp dM={dM[0]:+.2f}, dT={dT[0]:+.2f}')

    # Counterfactual full non-Methanomicrobium BRRS background swap in OSU MeOH (cond 2) and OSU TMA (cond 4)
    def swap_bg(m0, bg):
        v = np.zeros(74, dtype=np.float64)
        v[0] = m0
        v[non0] = (1.0 - m0) * bg[non0] / bg[non0].sum()
        return v

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    osu_m_base = roll_ens(ck, U[8, 0], 2, dev)[-1] * 100.0
    osu_m_brrs = roll_ens(ck, swap_bg(U[8, 0, 0], U[2, 0]), 2, dev)[-1] * 100.0
    osu_t_base = roll_ens(ck, U[10, 0], 4, dev)[-1] * 100.0
    osu_t_brrs = roll_ens(ck, swap_bg(U[10, 0, 0], U[4, 0]), 4, dev)[-1] * 100.0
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
    BASEC = '#5c5c5c'
    media = [('H$_2$:CO$_2$', 0, BASEC), ('+MeOH', 2, MEOH), ('+TMA', 4, TMA)]

    # 300-realization 20-seed ensemble shuffle null across the three 5-psi BRRS media
    M_SHUF = 300
    rng = np.random.default_rng(0)
    perms = torch.as_tensor(np.array([rng.permutation(74) for _ in range(M_SHUF)]), device=dev)
    shuf_pr = {ci: np.zeros((5, M_SHUF, 74), dtype=np.float64) for _, ci, _ in media}
    for s in seeds:
        sp = ck['seed_params'][s]
        Th_d = sp['Theta'].double().to(dev)
        al_d = sp['alpha'].double().to(dev)
        mt_d = sp['mort'].double().to(dev)
        W_d = sp['W'].double().to(dev)
        R0t_d = sp['R0_table'].double().to(dev)
        R0h_d = sp['R0_harv_table'].double().to(dev)
        B0_val, c_val = float(sp['B0']), float(sp['c'])
        Thb, alb, mtb = Th_d[perms], al_d[perms], mt_d[perms]
        for _, ci, _ in media:
            x0 = torch.as_tensor(U[ci, 0], device=dev, dtype=torch.float64)[None].repeat(M_SHUF, 1)
            shuf_pr[ci] += _roll_batch(x0, R0t_d[ci], R0h_d[ci], Thb, alb, mtb, W_d, B0_val, c_val,
                                       float(ck['d_tube']), float(ck['d_harv']), float(ck['eps_seed']), float(ck['dt']))
    for _, ci, _ in media:
        shuf_pr[ci] /= len(seeds)
    d_obs = 100.0 * ((E[4, -1, 0] - U[4, 0, 0]) - (E[2, -1, 0] - U[2, 0, 0]))
    d_sh = 100.0 * ((shuf_pr[4][-1, :, 0] - U[4, 0, 0]) - (shuf_pr[2][-1, :, 0] - U[2, 0, 0]))
    p_rev = ((d_sh >= d_obs).sum() + 1) / (M_SHUF + 1)
    r_obs = 100.0 * (E[4, -1, 0] - E[2, -1, 0])
    r_sh = 100.0 * (shuf_pr[4][-1, :, 0] - shuf_pr[2][-1, :, 0])
    p_raw = ((r_sh >= r_obs).sum() + 1) / (M_SHUF + 1)
    print(f'300x20-seed shuffle reversal: d(T)-d(M)={d_obs:+.2f} vs med={np.median(d_sh):+.2f} (P={p_rev:.4f}) | P6(T-M)={r_obs:+.2f} vs med={np.median(r_sh):+.2f} (P={p_raw:.4f})')

    fig = plt.figure(figsize=(183 / 25.4, 134 / 25.4))
    gs_top = fig.add_gridspec(1, 2, top=0.955, bottom=0.560, left=0.115, right=0.955, wspace=0.38)
    gs = fig.add_gridspec(1, 6, top=0.425, bottom=0.110, left=0.088, right=0.980, wspace=1.10)

    # ---- a: Overall BRRS 5-psi relative abundance parity (all 3 media, P2-P6; mirrors Fig. 2b)
    ax_p = fig.add_subplot(gs_top[0, 0])
    for lbl, ci, col in media:
        xt = U[ci, 1:].ravel()
        xn = E[ci].ravel()
        ok = (xt > 1e-3) & (xn > 1e-3)
        ax_p.scatter(xt[ok], xn[ok], s=6, color=col, alpha=0.45, edgecolor='none', rasterized=True, label=lbl)
    lo, hi = 1e-3, 1.0
    ax_p.plot([lo, hi], [lo, hi], ls=(0, (3, 2)), color='#9a9a9a', lw=0.8)
    ax_p.set_xscale('log'); ax_p.set_yscale('log'); ax_p.set_xlim(lo, hi); ax_p.set_ylim(lo, hi); ax_p.set_box_aspect(1)
    ax_p.set_xticks([1e-3, 1e-2, 1e-1, 1]); ax_p.set_yticks([1e-3, 1e-2, 1e-1, 1]); ax_p.tick_params(labelsize=8.0)
    ax_p.set_xlabel('Measured rel. abundance', labelpad=1.5, fontsize=9.0)
    ax_p.set_ylabel('Predicted rel. abundance', labelpad=1.5, fontsize=9.0)
    X_t = U[[0, 2, 4], 1:].reshape(-1)
    X_n = E[[0, 2, 4]].reshape(-1)
    r_log = pearsonr(np.log10(X_t + 0.01), np.log10(X_n + 0.01))[0]
    r_lin = pearsonr(X_t, X_n)[0]
    rho_all = spearmanr(X_t, X_n).statistic
    shuf_mat = np.stack([shuf_pr[ci] for _, ci, _ in media], 0).transpose(2, 0, 1, 3).reshape(M_SHUF, -1)
    p_rlin = ((np.array([np.corrcoef(shuf_mat[i], X_t)[0, 1] for i in range(M_SHUF)]) >= r_lin).sum() + 1) / (M_SHUF + 1)
    p_rlog = ((np.array([np.corrcoef(np.log10(shuf_mat[i] + 0.01), np.log10(X_t + 0.01))[0, 1] for i in range(M_SHUF)]) >= r_log).sum() + 1) / (M_SHUF + 1)
    print(f'Aggregated 5-psi parity: r_log={r_log:.4f} (P={p_rlog:.4f}), r_lin={r_lin:.4f} (P={p_rlin:.4f}), rho={rho_all:.4f}')
    ax_p.text(0.04, 0.96, f'r$_{{\\log}}$ = {r_log:.2f}, ρ = {rho_all:.2f}\nr$_{{\\mathrm{{lin}}}}$ = {r_lin:.2f} (P = {p_rlin:.3f})',
              transform=ax_p.transAxes, va='top', ha='left', fontsize=7.6, color='#2b2b2b')
    ax_p.legend(frameon=False, fontsize=7.0, loc='lower right', handletextpad=0.2, markerscale=1.4, borderpad=0.2)

    # ---- b: Mean Bray-Curtis dissimilarity by passage across the 3 5-psi media (mirrors Fig. 2c)
    ax_bc = fig.add_subplot(gs_top[0, 1])
    bc_fn = lambda a, b: 1.0 - np.minimum(a, b).sum(-1)
    px = np.arange(2, 7)
    n_by_p = np.mean([bc_fn(E[ci], U[ci, 1:]) for _, ci, _ in media], axis=0)
    fp_by_p = np.mean([bc_fn(np.repeat(U[ci, :1], 5, 0), U[ci, 1:]) for _, ci, _ in media], axis=0)
    osu_by_p = np.mean([bc_fn(U[ci + 6, 1:], U[ci, 1:]) for _, ci, _ in media], axis=0)
    sh_by_p = np.mean([bc_fn(shuf_pr[ci], U[ci, 1:][:, None, :]) for _, ci, _ in media], axis=0)  # (5, M_SHUF)
    pval_bc = ((sh_by_p.mean(0) <= n_by_p.mean()).sum() + 1) / (M_SHUF + 1)
    print(f'Mean 5-psi BC by passage: NICHE={n_by_p.mean():.3f} (P={pval_bc:.3f}) vs FP={fp_by_p.mean():.3f}, OSU={osu_by_p.mean():.3f}')

    ax_bc.fill_between(px, np.percentile(sh_by_p, 2.5, 1), np.percentile(sh_by_p, 97.5, 1), color='#e3e3e3', lw=0)
    ax_bc.plot(px, fp_by_p, color='#9a9a9a', ls=(0, (3, 2)), marker='o', ms=2.6, lw=1.0)
    ax_bc.plot(px, n_by_p, color=NICHE, ls='-', marker='o', ms=3.4, lw=1.6)
    ax_bc.text(6.16, float(np.percentile(sh_by_p, 55, 1)[-1]), 'shuffled', color='#8a8a8a', fontsize=7.6, va='center')
    ax_bc.text(6.16, float(fp_by_p[-1]), 'first passage', color='#8a8a8a', fontsize=7.6, va='center')
    ax_bc.text(6.16, float(n_by_p[-1]), f'NICHE\n(P = {pval_bc:.3f})', color=NICHE, fontsize=7.6, va='center')
    ax_bc.set_xlim(1.75, 7.65); ax_bc.set_xticks(px); ax_bc.set_ylim(0.25, 0.92)
    ax_bc.tick_params(labelsize=8.0)
    ax_bc.set_xlabel('Passage', labelpad=1.5, fontsize=9.0)
    ax_bc.set_ylabel('Bray–Curtis dissim.', labelpad=1.5, fontsize=9.0)

    # ---- c: Linear change (P6 - P1) in BRRS Methanomicrobium (gs[0, 0:2])
    bx = fig.add_subplot(gs[0, 0:2])
    cults_b = [('BRRS\n+MeOH', 2, MEOH), ('BRRS\n+TMA', 4, TMA)]
    xs_b = np.arange(2)
    wb = 0.28
    bx.axhline(0, color='#888888', lw=0.7, zorder=1)
    for i, (_, ci, col) in enumerate(cults_b):
        p1, p6, pn = 100 * U[ci, 0, 0], 100 * U[ci, -1, 0], 100 * E[ci, -1, 0]
        dm, dp = p6 - p1, pn - p1
        bx.bar(xs_b[i] - wb * 0.56, dm, wb, color=col, zorder=3)
        bx.bar(xs_b[i] + wb * 0.56, dp, wb, facecolor='white', edgecolor=col, lw=0.9, hatch='////', zorder=3)
        for xo, v in ((-wb * 0.56, dm), (wb * 0.56, dp)):
            va_ = 'bottom' if v >= 0 else 'top'
            dy_ = 0.8 if v >= 0 else -0.9
            bx.text(xs_b[i] + xo, v + dy_, f'{v:+.1f}', ha='center', va=va_, fontsize=6.6, color=col)
    bx.axvline(0.5, color='#d0d0d0', lw=0.6)
    bx.set_xticks(xs_b); bx.set_xticklabels([c[0] for c in cults_b], fontsize=8.0)
    bx.set_xlim(-0.55, 1.55); bx.set_ylim(-18.5, 31.0); bx.tick_params(axis='y', labelsize=7.8)
    bx.set_ylabel('$\\Delta\\,\\it{Methanomicrobium}$ (% pts)', fontsize=8.8)
    bx.set_title('BRRS prediction ($P_6 - P_1$)', fontsize=8.5, pad=4)
    hd_b = [
        plt.Rectangle((0, 0), 1, 1, color='#6f6f6f'),
        plt.Rectangle((0, 0), 1, 1, facecolor='white', edgecolor='#6f6f6f', lw=0.85, hatch='////'),
    ]
    bx.legend(hd_b, ['meas.', 'NICHE'],
              frameon=False, fontsize=7.0, loc='upper left', handlelength=1.0, handleheight=0.85, borderaxespad=0.2)

    # ---- d: Basis-invariant 20-seed ensemble growth-rate gains dT vs dM (gs[0, 2:4])
    cx = fig.add_subplot(gs[0, 2:4])
    xl_min = float(min(dM.min(), -0.55)) - 0.15
    xl_max = float(max(dM.max(), 1.25)) + 0.15
    yl_min = float(min(dT.min(), -0.60)) - 0.15
    yl_max = float(max(dT.max(), 1.85)) + 0.15
    lo_d, hi_d = max(xl_min, yl_min), min(xl_max, yl_max)
    cx.fill_between([xl_min, xl_max], yl_min, np.clip([xl_min, xl_max], yl_min, yl_max), color=MEOH, alpha=0.09, lw=0)
    cx.plot([lo_d, hi_d], [lo_d, hi_d], color=HI, ls=(0, (3, 2)), lw=0.85, zorder=1)
    cx.axhline(0, color='#ededed', lw=0.5, zorder=0); cx.axvline(0, color='#ededed', lw=0.5, zorder=0)
    cx.scatter(dM[other], dT[other], s=10, color=GREY, edgecolor='white', lw=0.25, zorder=2)
    cx.scatter(dM[pref_m], dT[pref_m], s=18, color=MEOH, alpha=0.92, edgecolor='white', lw=0.25, zorder=3)
    cx.scatter(dM[0], dT[0], s=30, color=HI, edgecolor='white', lw=0.45, zorder=4)
    cx.annotate('$\\it{Methanomicrobium}$', (dM[0], dT[0]), xytext=(dM[0] + 0.62, dT[0] + 0.18),
                ha='center', fontsize=6.4, color=HI,
                arrowprops=dict(arrowstyle='-', color=HI, lw=0.5, shrinkA=0, shrinkB=2.5))
    cx.text(xl_max - 0.05, yl_min + 0.06,
            f'$\\langle\\Delta g_{{\\mathrm{{MeOH}}}}\\rangle > \\langle\\Delta g_{{\\mathrm{{TMA}}}}\\rangle$\n({int(pref_m.sum())} taxa; {og_p1_brrs:.1f}% BRRS P1)',
            fontsize=5.6, color=MEOH, ha='right', va='bottom')
    cx.set_xlim(xl_min, xl_max); cx.set_ylim(yl_min, yl_max); cx.set_box_aspect(1)
    cx.set_xticks([0, 0.5, 1.0]); cx.set_yticks([-0.5, 0, 0.5, 1.0, 1.5])
    cx.tick_params(labelsize=7.5)
    cx.set_xlabel('Gain from MeOH ($\\langle\\Delta g_{\\mathrm{MeOH}}\\rangle$)', labelpad=1.5, fontsize=8.1)
    cx.set_ylabel('Gain from TMA ($\\langle\\Delta g_{\\mathrm{TMA}}\\rangle$)', labelpad=1.5, fontsize=8.1)
    cx.set_title('supplement growth gains', fontsize=8.5, pad=4)

    # ---- e: Host-background counterfactual swaps (gs[0, 4:6])
    dx = fig.add_subplot(gs[0, 4:6])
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
    dx.set_xlim(-0.55, 1.55); dx.set_ylim(0, 66); dx.tick_params(axis='y', labelsize=7.8)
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
        ('a', ax_p, 0.068, 0.015),
        ('b', ax_bc, 0.068, 0.015),
        ('c', bx, 0.068, 0.025),
        ('d', cx, 0.068, 0.025),
        ('e', dx, 0.068, 0.025),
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
