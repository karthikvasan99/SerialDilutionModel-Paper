"""
Generate Publication Figure 4 (Cross-host prediction and Methanomicrobium reversal, Plata et al.)
Self-contained implementation matching advisor figure style (183 mm x 114 mm, DejaVu Sans 7 pt, open spines):
(a) Bray-Curtis dissimilarity by passage (T2 -> T6) for 5-bar Cow BRRS supplements
    (H2:CO2, +methanol, +TMA): NICHE ensemble, first passage (no change), OSU culture,
    and 2.5-97.5% band across 300 per-species parameter shuffles (winning seed 42).
(b) Cross-host reversal of Methanomicrobium sp. (T1 vs T6 across OSU +MeOH, OSU +TMA,
    BRRS +MeOH, BRRS +TMA): Measured T1, Measured T6, NICHE fit (OSU), NICHE zero-shot (BRRS).
(c) Longitudinal Methanomicrobium sp. (% of community) over passages 1-6 in BRRS methanol vs TMA:
    measured (points) vs NICHE ensemble (lines).
(d) Predicted vs measured enrichment ratio log10(TMA / methanol) from T1 to T6 across
    58 active organisms (pseudocount 1e-4), highlighting Methanomicrobium, with inset
    histogram of Pearson r across the 300 per-species parameter shuffles.
Saves to Paper/figures/German_CrossHost_Prediction.{png,pdf}.
"""

import os
import sys
import numpy as np
import torch
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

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


def simulate_with_params(x0_t, r0_t, Th_t, W_t, al_t, B0_t, c_t, D, eps_seed, dt):
    """Roll out 5 serial passages (T2..T6) from T1 composition x0_t."""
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
    N = Th_t.shape[0]

    # Active taxa in 5-bar BRRS methanol/TMA at T1 or T6 (n = 58)
    mk_58 = (U[2, 0] > 0) | (U[4, 0] > 0) | (U[2, -1] > 0) | (U[4, -1] > 0)
    pc = 1e-4
    enrich = lambda tma6, tma1, me6, me1: np.log10(((tma6 + pc) / (tma1 + pc)) / ((me6 + pc) / (me1 + pc)))
    measB = enrich(U[4, -1, mk_58], U[4, 0, mk_58], U[2, -1, mk_58], U[2, 0, mk_58])
    nicheB = enrich(E[4, -1, mk_58], U[4, 0, mk_58], E[2, -1, mk_58], U[2, 0, mk_58])

    # 300 per-species shuffles (seed 0) for Panel a null bands and Panel d histogram
    dis = lambda a, b: 0.5 * np.abs(a - b).sum(-1)
    rng = np.random.default_rng(0)
    shuf_bc = {0: [], 2: [], 4: []}
    shuf_r = []
    for _ in range(300):
        perm = torch.as_tensor(rng.permutation(N))
        Th_s, al_s = Th_t[perm], al_t[perm]
        preds_s = {}
        for ci in (0, 2, 4):
            pr = simulate_with_params(U_t[ci, 0], R0_t[ci % 6 : ci % 6 + 1], Th_s, W_t, al_s, B0_t, c_t, D, eps_seed, dt)
            preds_s[ci] = pr
            shuf_bc[ci].append(dis(pr, U[ci, 1:]))
        sb = enrich(preds_s[4][-1, mk_58], U[4, 0, mk_58], preds_s[2][-1, mk_58], U[2, 0, mk_58])
        shuf_r.append(float(np.corrcoef(sb, measB)[0, 1]))
    shuf_r = np.array(shuf_r)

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

    NICHE, HI, MEOH, TMA = '#2f7fb8', '#e67e22', '#7b5ea7', '#2a9d8f'
    fig = plt.figure(figsize=(183 / 25.4, 114 / 25.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15], hspace=0.52, wspace=0.43,
                          left=0.072, right=0.905, top=0.925, bottom=0.12)

    # ---- Panel a: Bray-Curtis dissimilarity by passage (5-bar BRRS)
    axa = []
    pas_2_6 = np.arange(2, 7)
    for k, (ci, ttl) in enumerate(((0, r'H$_2$:CO$_2$'), (2, r'H$_2$:CO$_2$ + methanol'), (4, r'H$_2$:CO$_2$ + TMA'))):
        a_ = fig.add_subplot(gs[0, k])
        axa.append(a_)
        bc_niche = dis(E[ci], U[ci, 1:])
        bc_no = dis(np.repeat(U[ci, 0:1], 5, axis=0), U[ci, 1:])
        bc_osu = dis(U[ci + 6, 1:], U[ci, 1:])
        sh_arr = np.array(shuf_bc[ci])
        a_.fill_between(pas_2_6, np.percentile(sh_arr, 2.5, 0), np.percentile(sh_arr, 97.5, 0), color='#e3e3e3', lw=0, zorder=0)
        a_.plot(pas_2_6, bc_no, color='#9a9a9a', ls=(0, (3, 2)), marker='o', ms=2.3, lw=0.9, zorder=2)
        a_.plot(pas_2_6, bc_osu, color='#4d4d4d', ls=(0, (1, 1.2)), marker='s', ms=2.3, lw=0.9, zorder=2)
        a_.plot(pas_2_6, bc_niche, color=NICHE, marker='o', ms=3, lw=1.5, zorder=3)
        a_.set_ylim(0, 1)
        a_.set_xlim(1.7, 6.3)
        a_.set_xticks(pas_2_6)
        a_.set_xlabel('Passage')
        a_.set_title(ttl, fontsize=6.5)
        a_.text(0.04, 0.05, f'NICHE {bc_niche.mean():.2f}', transform=a_.transAxes, color=NICHE, fontsize=6)
        if k == 0:
            a_.set_ylabel('Bray–Curtis dissimilarity')
        else:
            a_.set_yticklabels([])
        print(f"Panel a [{ttl}]: NICHE={bc_niche.mean():.3f}, T1={bc_no.mean():.3f}, OSU={bc_osu.mean():.3f}, Shuf_med={np.median(sh_arr):.3f}")

    a_last = axa[-1]
    for txt, yy, col in (('shuffled', 0.85, '#9a9a9a'), ('OSU culture', 0.69, '#4d4d4d'), ('first passage', 0.53, '#9a9a9a'), ('NICHE', 0.41, NICHE)):
        a_last.text(6.45, yy, txt, color=col, fontsize=6, va='center', clip_on=False)

    # ---- Panel b: Cross-host Methanomicrobium reversal bar chart (OSU fit vs BRRS zero-shot)
    bx = fig.add_subplot(gs[1, 0])
    cases_b = ["OSU\n+MeOH", "OSU\n+TMA", "BRRS\n+MeOH", "BRRS\n+TMA"]
    eval_idx = [8, 10, 2, 4]
    obs_t1 = U[eval_idx, 0, 0] * 100.0
    obs_t6 = U[eval_idx, -1, 0] * 100.0
    pred_t6 = E[eval_idx, -1, 0] * 100.0
    print("Panel b Methanomicrobium (%): T1=", np.round(obs_t1, 2), "ObsT6=", np.round(obs_t6, 2), "PredT6=", np.round(pred_t6, 2))

    x_b = np.arange(len(cases_b)) * 1.15
    bar_w = 0.27
    y_floor = 0.1
    h_t1 = np.maximum(obs_t1 - y_floor, 0.0)
    h_obs = np.array([max(obs_t6[0] - y_floor, 0.0), max(obs_t6[1] - y_floor, 0.0), 0.0, max(obs_t6[3] - y_floor, 0.0)])
    h_prd = np.maximum(pred_t6 - y_floor, 0.0)

    bx.bar(x_b - bar_w, h_t1, width=bar_w, bottom=y_floor, color='#bdbdbd', edgecolor='white', lw=0.4, label='Measured $T_1$', zorder=3)
    bx.bar(x_b, h_obs, width=bar_w, bottom=y_floor, color='#4d4d4d', edgecolor='white', lw=0.4, label='Measured $T_6$', zorder=3)
    bx.bar(x_b[:2] + bar_w, h_prd[:2], width=bar_w, bottom=y_floor, color=NICHE, edgecolor='white', lw=0.4, label='NICHE fit ($T_6$)', zorder=3)
    bx.bar(x_b[2:] + bar_w, h_prd[2:], width=bar_w, bottom=y_floor, color=HI, edgecolor='white', lw=0.4, label='NICHE zero-shot ($T_6$)', zorder=3)

    for i in range(len(cases_b)):
        vt1 = obs_t1[i]
        bx.text(x_b[i] - bar_w, max(vt1, y_floor) * (1.42 if i == 0 else 1.18), f"{vt1:.0f}",
                ha='center', va='bottom', fontsize=4.6, color='#6f6f6f')
        if i == 2:
            bx.text(x_b[i], 0.125, "0", ha='center', va='bottom', fontsize=4.6, color='#4d4d4d')
        else:
            vobs = obs_t6[i]
            bx.text(x_b[i], max(vobs, y_floor) * (1.10 if i == 0 else 1.18), f"{vobs:.0f}",
                    ha='center', va='bottom', fontsize=4.6, color='#4d4d4d')
        vprd = pred_t6[i]
        col = NICHE if i < 2 else '#b35f12'
        bx.text(x_b[i] + bar_w, max(vprd, y_floor) * 1.18, f"{vprd:.0f}",
                ha='center', va='bottom', fontsize=4.6, color=col)

    bx.set_yscale('log')
    bx.set_xlim(-0.55, x_b[-1] + 0.55)
    bx.set_ylim(0.1, 650)
    bx.set_yticks([0.1, 1, 10, 100])
    bx.set_yticklabels(['0.1%', '1%', '10%', '100%'])
    bx.set_xticks(x_b)
    bx.set_xticklabels(cases_b, fontsize=6.2)
    bx.set_ylabel(r'$\it{Methanomicrobium\ sp.}$ (%)')
    bx.set_title('cross-host reversal', fontsize=6.5)
    bx.legend(loc='upper center', bbox_to_anchor=(0.52, 1.02), ncol=2, fontsize=4.8, frameon=False,
              handlelength=0.9, handletextpad=0.3, columnspacing=0.6, labelspacing=0.2)

    # ---- Panel c: Methanomicrobium over passages in BRRS methanol vs TMA
    cx = fig.add_subplot(gs[1, 1])
    pas = np.arange(1, 7)
    for ci, col, lab in ((2, MEOH, 'methanol'), (4, TMA, 'TMA')):
        meas = 100.0 * U[ci, :, 0]
        pred = np.r_[meas[0], 100.0 * E[ci, :, 0]]
        cx.plot(pas, pred, color=col, lw=1.4, zorder=3)
        cx.scatter(pas, meas, s=14, color=col, edgecolor='white', lw=0.4, zorder=4)
        cx.text(6.15, pred[-1], lab, color=col, fontsize=6.0, va='center')
        print(f"Panel c [{lab}]: M.sp T1={meas[0]:.1f}%, obsT6={meas[-1]:.1f}%, predT6={pred[-1]:.1f}%")
    cx.plot([], [], color='#555555', lw=1.4, label='NICHE')
    cx.scatter([], [], s=14, color='#555555', label='measured')
    cx.legend(frameon=False, fontsize=5.8, loc='upper left', handlelength=1.4)
    cx.set_xlim(0.7, 7.1)
    cx.set_ylim(0, 30)
    cx.set_xticks(pas)
    cx.set_xlabel('Passage')
    cx.set_ylabel(r'$\it{Methanomicrobium}$, % of community')
    cx.set_title('BRRS cultures', fontsize=6.5)

    # ---- Panel d: Predicted vs measured enrichment ratio (log10 TMA / methanol)
    dx = fig.add_subplot(gs[1, 2])
    lim = (min(float(nicheB.min()), float(measB.min())) - 0.4, max(float(nicheB.max()), float(measB.max())) + 0.4)
    dx.plot(lim, lim, ls=(0, (3, 2)), color='#9a9a9a', lw=0.7, zorder=1)
    dx.axhline(0, color='#d0d0d0', lw=0.5, zorder=0)
    dx.axvline(0, color='#d0d0d0', lw=0.5, zorder=0)
    non_m = np.arange(len(nicheB)) != 0
    dx.scatter(nicheB[non_m], measB[non_m], s=9, color=NICHE, alpha=0.85, edgecolor='white', linewidth=0.3, zorder=3)
    dx.scatter(nicheB[0], measB[0], s=20, color=HI, edgecolor='white', linewidth=0.4, zorder=4)
    dx.annotate(r'$\it{Methanomicrobium}$', (nicheB[0], measB[0]), xytext=(nicheB[0] - 0.3, measB[0] - 1.35),
                ha='center', fontsize=5.5, color=HI,
                arrowprops=dict(arrowstyle='-', color=HI, lw=0.5, shrinkA=0, shrinkB=2.5))
    dx.set_xlim(lim)
    dx.set_ylim(lim)
    dx.set_aspect('equal')
    rN = float(np.corrcoef(nicheB, measB)[0, 1])
    rhoN = float(spearmanr(nicheB, measB)[0])
    dx.text(0.04, 0.97, f'r = {rN:.2f}, ρ = {rhoN:.2f}', transform=dx.transAxes, va='top', fontsize=5.8, color=NICHE)
    dx.set_xlabel('Predicted log$_{10}$(TMA / methanol)')
    dx.set_ylabel('Measured log$_{10}$(TMA / methanol)')
    print(f"Panel d (n={int(mk_58.sum())}): r={rN:.3f}, rho={rhoN:.3f}, M.sp=({nicheB[0]:.2f}, {measB[0]:.2f}), Shuf_r med={np.median(shuf_r):.3f}, p_emp={np.mean(shuf_r >= rN):.3f}")

    # Inset histogram via explicit figure coordinates (PNG == PDF)
    fig.canvas.draw()
    dpos = dx.get_position()
    ins = fig.add_axes([dpos.x0 + 0.56 * dpos.width, dpos.y0 + 0.11 * dpos.height, 0.38 * dpos.width, 0.25 * dpos.height])
    ins.hist(shuf_r, bins=np.linspace(0.1, 0.7, 25), color='#cfcfcf', edgecolor='white', linewidth=0.3)
    ins.axvline(rN, color=NICHE, lw=1.2)
    ins.set_yticks([])
    ins.spines['left'].set_visible(False)
    ins.set_xticks([0.2, 0.4, 0.6])
    ins.tick_params(labelsize=5.0, length=1.5)
    ins.set_title('shuffled r', fontsize=5.2, pad=1, color='#7a7a7a')
    ins.patch.set_alpha(0)

    fig.canvas.draw()
    for lab, axx, dxl in (('a', axa[0], 0.055), ('b', bx, 0.055), ('c', cx, 0.055), ('d', dx, 0.062)):
        bb = axx.get_position()
        xl = axa[0].get_position().x0 - 0.055 if lab == 'b' else bb.x0 - dxl
        fig.text(xl, bb.y1 + 0.03, lab, fontsize=8, fontweight='bold', color='#2b2b2b')

    out_png = os.path.join(PAPER_FIG_DIR, 'German_CrossHost_Prediction.png')
    out_pdf = os.path.join(PAPER_FIG_DIR, 'German_CrossHost_Prediction.pdf')
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf, dpi=600)
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == '__main__':
    main()
