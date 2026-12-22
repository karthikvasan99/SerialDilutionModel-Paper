"""Supplementary Figure 4: Rumen host-background titration and methanol-preferring group robustness
(K=3 two-branch 1:11/1:26+2K best validation-KL seed [Seed 108], 183 x 62 mm, DejaVu Sans 7 pt typography, open spines).
 a  Continuous titration of the non-Methanomicrobium host background in OSU +MeOH and OSU +TMA from 0% OSU
    to 100% BRRS background (holding Methanomicrobium fixed at its measured OSU P1 share).
 b  Predicted and measured trajectories (P1 -> P6) of the 4 non-Methanomicrobium taxa satisfying
    dM > dT in Seed 108 (Pyramidobacter sp. C12-8 + 3 methylotrophic/methanogenic archaea) across BRRS MeOH, BRRS TMA, and OSU MeOH.
 c  300 random 4-species draws from BRRS MeOH P1 introduced at the same 34.0% share into OSU +MeOH,
    compared with NICHE OSU baseline, +4 MeOH-preferring taxa, +remaining 69 BRRS taxa, and full BRRS swap.
"""
import os
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PR = os.path.dirname(HERE)
PM03 = os.path.join(PR, 'Paper')
DATA_DIR = os.path.join(PR, 'Data')
FIG_DIR = os.path.join(PM03, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)


def _euler_batch(N_start, R_start, Th, W, al, mt, c, DT, NS):
    N, R = N_start, R_start
    for _ in range(NS):
        N = torch.clamp(N, min=0.0)
        R = torch.clamp(R, min=0.0)
        fl = c * R * torch.einsum('bn,nk->bk', N, Th)
        N = N + DT * (N * (torch.einsum('bk,nk->bn', R, Th) - mt) - al * N * N)
        R = R + DT * (-fl + fl @ W)
    return torch.clamp(N, min=0.0), torch.clamp(R, min=0.0)


def roll_batch_x0(x0_batch, ck, cond_idx=2, dev=torch.device('cpu')):
    """Roll out a batch (B, 74) of starting P1 compositions averaged over all 20 seeds -> (B,) P6 Methanomicrobium %."""
    D_TUBE = float(ck['d_tube'])
    D_HARV = float(ck['d_harv'])
    inv_t, fresh_t = 1.0 / D_TUBE, (D_TUBE - 1.0) / D_TUBE
    inv_h, fresh_h = 1.0 / D_HARV, (D_HARV - 1.0) / D_HARV
    EPS = float(ck['eps_seed'])
    DT = float(ck['dt'])
    NS = int(round(1.0 / DT))
    x0_t = torch.as_tensor(x0_batch, device=dev, dtype=torch.float64)
    B = x0_t.shape[0]
    acc = np.zeros(B, dtype=np.float64)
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
            R_tube = R0t.repeat(B, 1)
            for ps in range(1, 6):
                Ri_h = (R_tube * inv_h + fresh_h * R0h) if ps > 1 else R0h.repeat(B, 1)
                N0_h = torch.clamp(N_tube * inv_h, min=0.0) + EPS * (B0 * inv_h)
                Nf_h, _ = _euler_batch(N0_h, Ri_h, Th, W, al, mt, c, DT, NS)
                if ps == 5:
                    p6 = Nf_h / (Nf_h.sum(dim=1, keepdim=True) + 1e-12)
                    acc += 100.0 * p6[:, 0].cpu().numpy()
                else:
                    Ri_t = (R_tube * inv_t + fresh_t * R0t) if ps > 1 else R0t.repeat(B, 1)
                    N0_t = torch.clamp(N_tube * inv_t, min=0.0) + EPS * (B0 * inv_t)
                    N_tube, R_tube = _euler_batch(N0_t, Ri_t, Th, W, al, mt, c, DT, NS)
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

    dM = np.mean([ck['seed_params'][s]['Theta'].double().numpy() @ (ck['seed_params'][s]['R0_table'].double().numpy()[2] - ck['seed_params'][s]['R0_table'].double().numpy()[0]) for s in seeds], axis=0)
    dT = np.mean([ck['seed_params'][s]['Theta'].double().numpy() @ (ck['seed_params'][s]['R0_table'].double().numpy()[4] - ck['seed_params'][s]['R0_table'].double().numpy()[0]) for s in seeds], axis=0)
    non0_idx = np.arange(74) != 0
    g_pref = (dM > dT) & non0_idx
    ng_pref = (~g_pref) & non0_idx

    o_m, b_m = U[8, 0], U[2, 0]
    o_t, b_t = U[10, 0], U[4, 0]
    ob_m, bb_m = o_m[non0_idx] / o_m[non0_idx].sum(), b_m[non0_idx] / b_m[non0_idx].sum()
    ob_t, bb_t = o_t[non0_idx] / o_t[non0_idx].sum(), b_t[non0_idx] / b_t[non0_idx].sum()
    m0 = o_m[0]
    tot0 = b_m[g_pref].sum()

    def build_clean(S, tot_mass):
        v = np.zeros(74, dtype=np.float64)
        v[0] = m0
        v[non0_idx] = (1.0 - m0 - tot_mass) * ob_m
        if b_m[S].sum() > 0:
            v[S] += tot_mass * b_m[S] / b_m[S].sum()
        else:
            v[non0_idx] += tot_mass * ob_m
        return v

    def build_full_swap(m_fix, ob, bb, frac):
        v = np.zeros(74, dtype=np.float64)
        v[0] = m_fix
        v[non0_idx] = (1.0 - m_fix) * ((1.0 - frac) * ob + frac * bb)
        return v

    fracs = np.linspace(0.0, 1.0, 11)
    x0_tit_m = np.array([build_full_swap(o_m[0], ob_m, bb_m, f) for f in fracs])
    x0_tit_t = np.array([build_full_swap(o_t[0], ob_t, bb_t, f) for f in fracs])

    rng = np.random.default_rng(0)
    pool = np.where(non0_idx & (b_m > 0))[0]
    k_comp = int(g_pref.sum())
    n_other = 73 - k_comp
    x0_rand = []
    for _ in range(300):
        pick = rng.choice(pool, size=k_comp, replace=False)
        Sm = np.zeros(74, dtype=bool)
        Sm[pick] = True
        x0_rand.append(build_clean(Sm, tot0))

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    all_m = np.vstack([o_m[None], build_clean(g_pref, tot0)[None], build_clean(ng_pref, tot0)[None], x0_tit_m, np.array(x0_rand)])
    res_m = roll_batch_x0(all_m, ck, cond_idx=2, dev=dev)
    v_base, v_gp, v_ngp = res_m[0], res_m[1], res_m[2]
    tit_m = res_m[3:14]
    v_rand = res_m[14:]
    tit_t = roll_batch_x0(x0_tit_t, ck, cond_idx=4, dev=dev)
    v_full = tit_m[-1]
    print(f'20-seed ensemble Titration MeOH: {tit_m[0]:.1f}% -> {tit_m[-1]:.1f}% | TMA: {tit_t[0]:.1f}% -> {tit_t[-1]:.1f}%')
    print(f'300 random {k_comp}-spp sets @ {100*tot0:.2f}%: med={np.median(v_rand):.1f}%, IQR=[{np.percentile(v_rand,25):.1f}, {np.percentile(v_rand,75):.1f}], exceed={(v_rand<=v_gp).sum()}/300 | +{k_comp}pref={v_gp:.1f}%, +other={v_ngp:.1f}%, +full={v_full:.1f}%')

    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 9.0, 'axes.linewidth': 0.7,
        'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
        'xtick.major.size': 2.8, 'ytick.major.size': 2.8,
        'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
    })
    NICHE, MEOH, TMA, BRRS, GREY = '#2f7fb8', '#7b5ea7', '#2a9d8f', '#c44e52', '#8c8c8c'
    fig = plt.figure(figsize=(183 / 25.4, 72 / 25.4))
    gs = fig.add_gridspec(1, 3, wspace=0.48, left=0.085, right=0.985, top=0.86, bottom=0.21)
    ax, bx, cx = (fig.add_subplot(gs[0, i]) for i in range(3))

    # (a) Host-background titration curve
    ax.plot(100 * fracs, tit_m, color=MEOH, marker='o', ms=2.6, lw=1.4, label='OSU +MeOH ($P_1$ $M.$ sp. 44.7%)')
    ax.plot(100 * fracs, tit_t, color=TMA, marker='s', ms=2.4, lw=1.4, label='OSU +TMA ($P_1$ $M.$ sp. 0.8%)')
    ax.set_xlim(-3, 103); ax.set_ylim(0, 63); ax.set_xticks([0, 25, 50, 75, 100]); ax.tick_params(labelsize=8.0)
    ax.set_xlabel('BRRS background (%)', fontsize=9.0); ax.set_ylabel('$\\it{Methanomicrobium}$ P6 (%)', fontsize=9.0)
    ax.legend(frameon=False, fontsize=6.4, loc='upper right', handlelength=1.4, borderaxespad=0.2)

    # (b) MeOH-preferring group shares across BRRS & OSU
    cults = [('BRRS\nMeOH', 2, MEOH), ('BRRS\nTMA', 4, TMA), ('OSU\nMeOH', 8, MEOH)]
    xs = np.arange(3); w = 0.24
    for i, (_, ci, col) in enumerate(cults):
        p1, p6m, p6p = 100 * U[ci, 0, g_pref].sum(), 100 * U[ci, -1, g_pref].sum(), 100 * E[ci, -1, g_pref].sum()
        bx.bar(xs[i] - w, p1, w, color='#c9c9c9')
        bx.bar(xs[i], p6m, w, color=col)
        bx.bar(xs[i] + w, p6p, w, facecolor='white', edgecolor=col, lw=0.85, hatch='////')
        for xo, v, c_ in ((-w, p1, '#4d4d4d'), (0, p6m, col), (w, p6p, col)):
            bx.text(xs[i] + xo, v + 1.0, f'{v:.1f}' if 0 < v < 1 else f'{v:.0f}', ha='center', va='bottom', fontsize=6.8, color=c_)
    bx.set_xticks(xs); bx.set_xticklabels([c[0] for c in cults], fontsize=7.6)
    bx.set_ylim(0, 74); bx.tick_params(axis='y', labelsize=8.0)
    bx.set_ylabel('MeOH-preferring group (%)', fontsize=8.8)
    hd = [
        plt.Rectangle((0, 0), 1, 1, color='#c9c9c9'),
        plt.Rectangle((0, 0), 1, 1, color='#6f6f6f'),
        plt.Rectangle((0, 0), 1, 1, facecolor='white', edgecolor='#6f6f6f', lw=0.85, hatch='////'),
    ]
    bx.legend(hd, ['P1, meas.', 'P6, meas.', 'P6, NICHE'], frameon=False, fontsize=6.4, loc='upper right', handlelength=1.0)

    # (c) 300 random k_comp-spp draws vs +g_pref, +other, baseline, and full BRRS swap
    cx.hist(v_rand, bins=np.linspace(12, 54, 28), color='#d9d9d9', edgecolor='white', lw=0.4)
    ymax_c = 78
    cx.vlines(v_full, 0, ymax_c, color=BRRS, lw=1.6, ls='-', label=f'+ full BRRS bg ({v_full:.1f}%)')
    cx.vlines(v_gp, 0, ymax_c, color=MEOH, lw=1.5, ls='--', label=f'+ {k_comp} MeOH-pref. ({v_gp:.1f}%)')
    cx.vlines(v_ngp, 0, ymax_c, color=GREY, lw=1.4, ls=':', label=f'+ remaining {n_other} ({v_ngp:.1f}%)')
    cx.vlines(v_base, 0, ymax_c, color=NICHE, lw=1.4, label=f'OSU baseline ({v_base:.1f}%)')
    cx.set_xlim(12, 54); cx.set_ylim(0, 128); cx.tick_params(labelsize=8.0)
    cx.set_xlabel('$\\it{Methanomicrobium}$ P6 (%)', fontsize=9.0); cx.set_ylabel(f'Random {k_comp}-spp. sets', fontsize=9.0)
    cx.text(0.68, 0.44, f'median\n{np.median(v_rand):.1f}%', transform=cx.transAxes, ha='center', fontsize=6.2, color='#444')
    cx.legend(frameon=False, fontsize=5.8, loc='upper left', handlelength=1.2, borderaxespad=0.2)

    fig.canvas.draw()
    for lab, ax_ in (('a', ax), ('b', bx), ('c', cx)):
        bb = ax_.get_position()
        fig.text(bb.x0 - 0.065, bb.y1 + 0.025, lab, fontsize=10.5, fontweight='bold')

    for ext in ('png', 'pdf'):
        out = os.path.join(FIG_DIR, f'supp_rumen_competitors.{ext}')
        fig.savefig(out, dpi=300 if ext == 'png' else 600)
        print('Saved', out)


if __name__ == '__main__':
    main()
