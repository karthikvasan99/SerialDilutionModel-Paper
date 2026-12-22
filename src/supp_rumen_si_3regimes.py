"""Supplementary Figure: Leave-one-(host, pressure)-out cross-regime validation across the 3 SI regimes
(BRRS 30 psi, OSU 5 psi, OSU 30 psi; 3 media each = 9 panels, 183 x 156 mm, DejaVu Sans ~8-9 pt typography).
Each panel plots Bray-Curtis dissimilarity by passage (P2-P6) for NICHE (min open-loop training-KL seed
from the 9-trajectory leave-one-block-out model with intrinsic mortality), first-passage persistence baseline,
the opposite-host culture at the same medium & pressure, and the 2.5-97.5% band of 300 shuffled 20-seed ensembles.
Prints exact paired one-sided Wilcoxon signed-rank and exact binomial sign test P-values vs persistence for:
  - BRRS 5 psi (n = 15) [main text]
  - SI 3 regimes (n = 45)
  - OSU 30 pooled (n = 30: OSU 5 psi + OSU 30 psi)
  - All 4 regimes pooled (n = 60)
Note: Individual passage comparisons (P2-P6) within a trajectory are serially correlated; paired P-values
are therefore reported alongside mean BC improvements and 300-shuffle permutation P-values.
"""
import os
import numpy as np
import torch
from scipy.stats import wilcoxon, binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PR = os.path.dirname(HERE)
PM03 = os.path.join(PR, 'Paper')
DATA_DIR = os.path.join(PR, 'Data')
FIG_DIR = os.path.join(PM03, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

OSU_IDX = [6, 7, 8, 9, 10, 11]
BRRS_IDX = [0, 1, 2, 3, 4, 5]


def build_host_dataset(raw, host_t1_idx):
    rt = torch.stack(list(raw['trajectories'].values()), dim=0)
    d91 = rt[:, :, rt.amax(dim=(0, 1)) >= 0.01]
    sh = (d91[:6].sum(dim=(0, 1)) > 0) & (d91[6:].sum(dim=(0, 1)) > 0)
    r81 = d91[:, :, sh]
    rel = r81 / r81.sum(dim=-1, keepdim=True)
    rs = r81[:, :, (rel[host_t1_idx, 0, :] > 0).any(dim=0)]
    return (rs / rs.sum(dim=-1, keepdim=True)).double().numpy()


def _euler_batch(N_start, R_start, Thb, alb, mtb, W, c, DT):
    NS = int(round(1.0 / DT))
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
        N_sub, R_sub = _euler_batch(N_start[bad], R_start[bad], Thb[bad], alb[bad], mtb[bad], W, c, DT / 10.0)
        N[bad], R[bad] = N_sub, R_sub
    return N, R


def roll_batch(x0, R0t, R0h, Thb, alb, mtb, W, B0, c, D_TUBE, D_HARV, EPS, DT):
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
            Nf_h, _ = _euler_batch(N0_h, Ri_h, Thb, alb, mtb, W, c, DT)
            out.append(Nf_h / (Nf_h.sum(1, keepdim=True) + 1e-12))
            if ps < 5:
                Ri_t = (R_tube * inv_t + fresh_t * R0t[None]) if ps > 1 else R0t[None].repeat(S, 1)
                N0_t = torch.clamp(N_tube * inv_t, min=0.0) + EPS * (B0 * inv_t)
                N_tube, R_tube = _euler_batch(N0_t, Ri_t, Thb, alb, mtb, W, c, DT)
    return torch.stack(out).cpu().numpy()


def paired_summary(label, n_bc, fp_bc):
    diff = fp_bc - n_bc  # positive = NICHE lower BC than persistence
    wins = int((n_bc < fp_bc).sum())
    n = len(diff)
    w_res = wilcoxon(diff, alternative='greater')
    s_res = binomtest(wins, n, 0.5, alternative='greater')
    print(f'{label:16s} | wins={wins:2d}/{n:2d} | mean NICHE={n_bc.mean():.4f} vs FP={fp_bc.mean():.4f} '
          f'| Wilcoxon P={w_res.pvalue:.4g} | Exact Sign P={s_res.pvalue:.4g}')
    return wins, n, w_res.pvalue, s_res.pvalue


def main():
    raw = torch.load(os.path.join(DATA_DIR, 'German_processed_data.pt'), map_location='cpu', weights_only=False)
    ck_main = torch.load(os.path.join(DATA_DIR, 'German_11_26_gas2K_20Seeds.pt'), map_location='cpu', weights_only=False)
    si_bundle = torch.load(os.path.join(DATA_DIR, 'German_SI_3Regimes_9traj_mort_20Seeds.pt'), map_location='cpu', weights_only=False)

    U74 = build_host_dataset(raw, OSU_IDX)
    U76 = build_host_dataset(raw, BRRS_IDX)
    bc_fn = lambda a, b: 1.0 - np.minimum(a, b).sum(-1)

    # Collect paired BC arrays across all 4 regimes (20-seed ensemble mean)
    def regime_bcs(ck, U):
        te = ck['test_idx']
        E = ck['ensemble_preds'].double().numpy()
        E = E / E.sum(-1, keepdims=True)
        n_bc = bc_fn(E[te], U[te, 1:])
        fp_bc = bc_fn(np.repeat(U[te, :1], 5, axis=1), U[te, 1:])
        return n_bc.ravel(), fp_bc.ravel(), E

    n_b5, f_b5, _ = regime_bcs(ck_main, U74)
    n_b30, f_b30, E_b30 = regime_bcs(si_bundle['BRRS_30psi'], U74)
    n_o5, f_o5, E_o5 = regime_bcs(si_bundle['OSU_5psi'], U76)
    n_o30, f_o30, E_o30 = regime_bcs(si_bundle['OSU_30psi'], U76)

    print('=== PAIRED TESTS VS FIRST-PASSAGE PERSISTENCE (20-seed ensemble mean) ===')
    paired_summary('BRRS 5 psi', n_b5, f_b5)
    paired_summary('BRRS 30 psi', n_b30, f_b30)
    paired_summary('OSU 5 psi', n_o5, f_o5)
    paired_summary('OSU 30 psi', n_o30, f_o30)
    paired_summary('SI 45 pooled', np.concatenate([n_b30, n_o5, n_o30]), np.concatenate([f_b30, f_o5, f_o30]))
    paired_summary('OSU 30 pooled', np.concatenate([n_o5, n_o30]), np.concatenate([f_o5, f_o30]))
    paired_summary('ALL 60 pooled', np.concatenate([n_b5, n_b30, n_o5, n_o30]), np.concatenate([f_b5, f_b30, f_o5, f_o30]))

    # 300-realization 20-seed ensemble shuffle bands for the 3 SI regimes
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    M_SHUF = 300
    rng = np.random.default_rng(0)
    rows = [
        ('BRRS 30 psi', si_bundle['BRRS_30psi'], U74, E_b30, [1, 3, 5], +6, 'OSU culture'),
        ('OSU 5 psi',   si_bundle['OSU_5psi'],   U76, E_o5,  [6, 8, 10], -6, 'BRRS culture'),
        ('OSU 30 psi',  si_bundle['OSU_30psi'],  U76, E_o30, [7, 9, 11], -6, 'BRRS culture'),
    ]
    media_labels = ['H$_2$:CO$_2$', 'H$_2$:CO$_2$ + methanol', 'H$_2$:CO$_2$ + TMA']

    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.linewidth': 0.7,
        'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
        'xtick.major.size': 2.6, 'ytick.major.size': 2.6,
        'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
    })
    NICHE = '#2f7fb8'
    fig = plt.figure(figsize=(183 / 25.4, 152 / 25.4))
    gs = fig.add_gridspec(3, 3, hspace=0.46, wspace=0.22, left=0.105, right=0.985, top=0.935, bottom=0.075)
    x = np.arange(2, 7)

    for r_idx, (reg_lbl, ck, U, E, c_idxs, other_off, other_lbl) in enumerate(rows):
        S = U.shape[-1]
        perms = torch.as_tensor(np.array([rng.permutation(S) for _ in range(M_SHUF)]), device=dev)
        D_TUBE, D_HARV = float(ck['d_tube']), float(ck['d_harv'])
        EPS, DT = float(ck['eps_seed']), float(ck['dt'])
        shuf_row = {ci: np.zeros((5, M_SHUF, S), dtype=np.float64) for ci in c_idxs}
        for s in ck['seeds']:
            sp = ck['seed_params'][s]
            Th = sp['Theta'].double().to(dev)
            al = sp['alpha'].double().to(dev)
            mt = sp['mort'].double().to(dev)
            W = sp['W'].double().to(dev)
            R0t = sp['R0_table'].double().to(dev)
            R0h = sp['R0_harv_table'].double().to(dev)
            B0, c = float(sp['B0']), float(sp['c'])
            Thb, alb, mtb = Th[perms], al[perms], mt[perms]
            for ci in c_idxs:
                x0 = torch.as_tensor(U[ci, 0], device=dev, dtype=torch.float64)[None].repeat(M_SHUF, 1)
                shuf_row[ci] += roll_batch(x0, R0t[ci], R0h[ci], Thb, alb, mtb, W, B0, c, D_TUBE, D_HARV, EPS, DT)
        for ci in c_idxs:
            shuf_row[ci] /= len(ck['seeds'])

        # Regime-level shuffle P-value (3 media pooled)
        n_reg = np.mean([bc_fn(E[ci], U[ci, 1:]) for ci in c_idxs], axis=0)
        sh_reg = np.mean([bc_fn(shuf_row[ci], U[ci, 1:][:, None, :]) for ci in c_idxs], axis=0)
        p_reg = ((sh_reg.mean(0) <= n_reg.mean()).sum() + 1) / (M_SHUF + 1)
        fp_reg = np.mean([bc_fn(np.repeat(U[ci, :1], 5, 0), U[ci, 1:]) for ci in c_idxs], axis=0)
        print(f'  [{reg_lbl}] 20-seed ens (S={S}) mean BC={n_reg.mean():.3f} vs FP={fp_reg.mean():.3f} vs shuf_med={np.median(sh_reg.mean(0)):.3f} (P={p_reg:.4f})')

        for k_idx, ci in enumerate(c_idxs):
            ax = fig.add_subplot(gs[r_idx, k_idx])
            meas = U[ci, 1:]
            nb = bc_fn(E[ci], meas)
            t1b = bc_fn(np.repeat(U[ci, :1], 5, 0), meas)
            othb = bc_fn(U[ci + other_off, 1:], meas)
            sb = bc_fn(shuf_row[ci], meas[:, None, :])  # (5, M_SHUF)
            pval = ((sb.mean(0) <= nb.mean()).sum() + 1) / (M_SHUF + 1)

            ax.fill_between(x, np.percentile(sb, 2.5, 1), np.percentile(sb, 97.5, 1), color='#e5e5e5', lw=0, label='shuffled (95%)')
            ax.plot(x, t1b, color='#9a9a9a', ls=(0, (3, 2)), marker='o', ms=2.4, lw=1.0, label='first passage')
            ax.plot(x, othb, color='#4d4d4d', ls=(0, (1, 1.2)), marker='s', ms=2.3, lw=1.0, label='other host')
            ax.plot(x, nb, color=NICHE, marker='o', ms=2.9, lw=1.5, label='NICHE')
            ax.set_ylim(0.0, 0.94)
            ax.set_xlim(1.7, 6.3)
            ax.set_xticks(x)
            ax.tick_params(labelsize=7.6)
            ax.text(0.04, 0.06, f'NICHE {nb.mean():.2f} vs FP {t1b.mean():.2f} (P = {pval:.3f})',
                    transform=ax.transAxes, color=NICHE, fontsize=6.2)
            if r_idx == 0:
                ax.set_title(media_labels[k_idx], fontsize=8.8, pad=5)
            if r_idx == 2:
                ax.set_xlabel('Passage', labelpad=2, fontsize=8.6)
            if k_idx == 0:
                ax.set_ylabel(f'{reg_lbl}\nBray–Curtis dissim.', labelpad=3, fontsize=8.3)
                if r_idx == 0:
                    ax.legend(frameon=False, fontsize=5.9, loc='upper left', ncol=2, handlelength=1.2, columnspacing=0.6)
            else:
                ax.set_yticklabels([])

            if k_idx == 0:
                bb = ax.get_position()
                fig.text(0.012, bb.y1 + 0.008, chr(ord('a') + r_idx), fontsize=10.5, fontweight='bold')

    for ext in ('png', 'pdf'):
        out = os.path.join(FIG_DIR, f'supp_rumen_si_3regimes.{ext}')
        fig.savefig(out, dpi=300 if ext == 'png' else 600)
        print('Saved', out)


if __name__ == '__main__':
    main()
