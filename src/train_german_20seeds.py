"""Train the locked 20-seed K=3 two-branch Rumen ensembles with intrinsic mortality
(dN_i/dt = N_i * (R . Theta_i - m_i) - alpha_i * N_i^2; 1:11 tube -> 1:26 harvest bottle + 2K gas shift;
pure KL divergence; leave-one-(host, pressure)-out 9-trajectory protocol across ALL 4 regimes;
b0_init=1.5, c_init=10.0, c_w=0.80, lr=0.020, l2_alpha=0.05, l2_theta=0.002, l2_mort=0.010, dt=0.01)
and export:
  - Data/German_11_26_gas2K_20Seeds.pt (BRRS 5 psi primary evaluation)
  - Data/German_champion_model_params.pt
  - Data/German_Contrast_Vector_Strain_Affinities.csv
  - Data/German_SI_3Regimes_9traj_mort_20Seeds.pt (BRRS 30 psi, OSU 5 psi, OSU 30 psi)
"""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(REPO_ROOT, 'Data')
DATA_PATH = os.path.join(DATA_DIR, 'German_processed_data.pt')

SEEDS = [42] + list(range(101, 120))
D_TUBE = 11.0
D_HARV = 26.0
K, C_W, LR = 3, 0.80, 0.020
L2_ALPHA, L2_THETA, L2_MORT = 0.05, 0.002, 0.010
C_INIT, B0_INIT, EPOCHS, DT = 10.0, 1.5, 350, 0.01
EPS_SEED = 1e-6

OSU_IDX = [6, 7, 8, 9, 10, 11]
BRRS_IDX = [0, 1, 2, 3, 4, 5]
BRRS_30B_IDX = [1, 3, 5]
BRRS_5B_IDX = [0, 2, 4]
OSU_30B_IDX = [7, 9, 11]
OSU_5B_IDX = [6, 8, 10]
COND_ENV_IDS = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5], dtype=torch.long)
COND_P_IDS = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)

_raw_meta = torch.load(DATA_PATH, map_location='cpu', weights_only=False)
_raw_traj = torch.stack(list(_raw_meta['trajectories'].values()), dim=0)
_mask91 = _raw_traj.amax(dim=(0, 1)) >= 0.01
_data91 = _raw_traj[:, :, _mask91]
_shared = (_data91[:6].sum(dim=(0, 1)) > 0) & (_data91[6:].sum(dim=(0, 1)) > 0)
_rel81 = _data91[:, :, _shared]
_rel81 = _rel81 / _rel81.sum(dim=-1, keepdim=True)
_raw_strains = np.array(_raw_meta['strains'])[_mask91.numpy()][_shared.numpy()]


def build_host_dataset(host_t1_idx):
    mask = (_rel81[host_t1_idx, 0, :] > 0).any(dim=0)
    raw_s = _rel81[:, :, mask]
    data_s = (raw_s / raw_s.sum(dim=-1, keepdim=True)).contiguous()
    return data_s, _raw_strains[mask.numpy()].tolist()


FLOORED_DATA, STRAINS_74 = build_host_dataset(OSU_IDX)
NUM_SPECIES = len(STRAINS_74)


@torch.jit.script
def _euler_batch_jit(N0, R0, Th, W, al, mt, c, dt: float, n_steps: int):
    N_t = N0
    R_t = R0
    Th_t = Th.transpose(1, 2)
    al_b = al.unsqueeze(1)
    mt_b = mt.unsqueeze(1)
    for _ in range(n_steps):
        N_t = torch.clamp(N_t, min=0.0)
        R_t = torch.clamp(R_t, min=0.0)
        dN = N_t * (torch.bmm(R_t, Th_t) - mt_b) - al_b * (N_t * N_t)
        fl = c * R_t * torch.bmm(N_t, Th)
        dR = -fl + torch.bmm(fl, W)
        N_t = N_t + dt * dN
        R_t = R_t + dt * dR
    return torch.clamp(N_t, min=0.0), torch.clamp(R_t, min=0.0)


def euler_passage(N_start, R_start, Theta, W, alpha, mort, c, dt=DT):
    N_t, R_t = N_start, R_start
    Th_t = Theta.t()
    n_steps = int(round(1.0 / dt))
    for _ in range(n_steps):
        N_t = torch.clamp(N_t, min=0.0)
        R_t = torch.clamp(R_t, min=0.0)
        dN = N_t * (torch.matmul(R_t, Th_t) - mort) - alpha * (N_t * N_t)
        flux = c * R_t * torch.matmul(N_t, Theta)
        dR = -flux + torch.matmul(flux, W)
        N_t = N_t + dt * dN
        R_t = R_t + dt * dR
    return torch.clamp(N_t, min=0.0), torch.clamp(R_t, min=0.0)


def train_regime_20seeds(name, data_s, strains_s, tr_idx, te_idx, dev):
    S = data_s.shape[-1]
    B = len(SEEDS)
    inv_t, fresh_t = 1.0 / D_TUBE, (D_TUBE - 1.0) / D_TUBE
    inv_h, fresh_h = 1.0 / D_HARV, (D_HARV - 1.0) / D_HARV
    n_steps = int(round(1.0 / DT))
    eyeK = torch.eye(K, device=dev).unsqueeze(0)

    tr_d = data_s[tr_idx].to(dev)
    all_d = data_s.to(dev)
    tr_e = COND_ENV_IDS[tr_idx].to(dev)
    all_e = COND_ENV_IDS.to(dev)
    tr_p = COND_P_IDS[tr_idx].to(dev)
    all_p = COND_P_IDS.to(dev)

    a_l, th_l, w_l, al_l, mt_l = [], [], [], [], []
    for s in SEEDS:
        torch.manual_seed(s)
        np.random.seed(s)
        a_l.append(torch.randn(6, K) * 0.5 + 2.0)
        th_l.append(torch.randn(S, K) * 0.1)
        w_l.append(torch.randn(K, K) * 0.1 - 2.0)
        al_l.append(torch.randn(S) * 0.05 - 1.0)
        mt_l.append(torch.randn(S) * 0.05 - 2.0)

    a_r = torch.stack(a_l).to(dev).requires_grad_(True)
    th_r = torch.stack(th_l).to(dev).requires_grad_(True)
    w_r = torch.stack(w_l).to(dev).requires_grad_(True)
    al_r = torch.stack(al_l).to(dev).requires_grad_(True)
    mt_r = torch.stack(mt_l).to(dev).requires_grad_(True)
    b0_r = torch.full((B, 1, 1), float(np.log(np.expm1(B0_INIT - 0.1))), device=dev, requires_grad=True)
    lc = torch.full((B, 1, 1), float(np.log(C_INIT)), device=dev, requires_grad=True)
    dg_r = torch.full((B, 2, K), -2.5, device=dev, requires_grad=True)

    names = ['a', 'theta_raw', 'w_raw', 'alpha_raw', 'b0_raw', 'log_c', 'dgas_raw', 'm_raw']
    params = [a_r, th_r, w_r, al_r, b0_r, lc, dg_r, mt_r]
    m_s = [torch.zeros_like(p) for p in params]
    v_s = [torch.zeros_like(p) for p in params]
    best_loss = torch.full((B,), float('inf'), device=dev)
    best_sd = [p.detach().clone() for p in params]
    tr_d0 = tr_d[:, 0].unsqueeze(0)

    for ep in range(1, EPOCHS + 1):
        Theta = F.softplus(th_r)
        W_sp = F.softplus(w_r) * (1.0 - eyeK)
        W = W_sp * torch.clamp(C_W / torch.clamp(W_sp.sum(-1, keepdim=True), min=1e-6), max=1.0)
        alpha = F.softplus(al_r)
        mort = F.softplus(mt_r)
        R0_t = F.softplus(a_r)[:, tr_e]
        R0_h = R0_t + F.softplus(dg_r)[:, tr_p]
        B0 = F.softplus(b0_r) + 0.1
        c = torch.exp(lc)

        N_t, R_t = tr_d0 * B0, R0_t
        losses = torch.zeros((B,), device=dev)
        tf = max(0.0, 1.0 - ep / (EPOCHS * 0.75))

        for p in range(1, 6):
            Ri_h = (R_t * inv_h + fresh_h * R0_h) if p > 1 else R0_h
            N0_h = N_t.clamp_min(0.0) * inv_h + EPS_SEED * (B0 * inv_h)
            Nf_h, _ = _euler_batch_jit(N0_h, Ri_h, Theta, W, alpha, mort, c, DT, n_steps)
            xp_h = Nf_h / (Nf_h.sum(-1, keepdim=True) + 1e-12)
            tgt = tr_d[:, p].unsqueeze(0)
            losses = losses + (tgt * torch.log((tgt + 1e-6) / (xp_h + 1e-6))).sum(-1).mean(-1)
            if p < 5:
                Ri_t = (R_t * inv_t + fresh_t * R0_t) if p > 1 else R0_t
                N0_t = N_t.clamp_min(0.0) * inv_t + EPS_SEED * (B0 * inv_t)
                Nf_t, R_t = _euler_batch_jit(N0_t, Ri_t, Theta, W, alpha, mort, c, DT, n_steps)
                if tf > 0.0:
                    tb_t = Nf_t.sum(-1, keepdim=True) + 1e-12
                    N_t = (tf * tgt + (1.0 - tf) * (Nf_t / tb_t)) * tb_t
                else:
                    N_t = Nf_t

        losses = losses + L2_ALPHA * (alpha ** 2).sum(-1) + L2_THETA * (Theta ** 2).sum((-1, -2)) + L2_MORT * (mort ** 2).sum(-1)
        if tf == 0.0:
            imp = torch.isfinite(losses) & (losses.detach() < best_loss)
            best_loss = torch.where(imp, losses.detach(), best_loss)
            for kp, prm in enumerate(params):
                best_sd[kp] = torch.where(imp.view(B, *([1] * (prm.ndim - 1))), prm.detach(), best_sd[kp])

        grads = torch.autograd.grad(losses.sum(), params)
        sc = torch.clamp(5.0 / (sum((g.reshape(B, -1) ** 2).sum(-1) for g in grads).sqrt() + 1e-6), max=1.0)
        b1, b2 = 1.0 - 0.9 ** ep, 1.0 - 0.999 ** ep
        with torch.no_grad():
            for kp, (prm, g) in enumerate(zip(params, grads)):
                gc = g * sc.view(B, *([1] * (g.ndim - 1)))
                m_s[kp].mul_(0.9).add_(gc, alpha=0.1)
                v_s[kp].mul_(0.999).addcmul_(gc, gc, value=0.001)
                prm.add_((m_s[kp] / b1) / ((v_s[kp] / b2).sqrt() + 1e-8), alpha=-LR)

    with torch.no_grad():
        a_b, th_b, w_b, al_b, b0_b, lc_b, dg_b, mt_b = best_sd
        Theta = F.softplus(th_b)
        W_sp = F.softplus(w_b) * (1.0 - eyeK)
        W = W_sp * torch.clamp(C_W / torch.clamp(W_sp.sum(-1, keepdim=True), min=1e-6), max=1.0)
        alpha = F.softplus(al_b)
        mort = F.softplus(mt_b)
        R0_env = F.softplus(a_b)
        dgas = F.softplus(dg_b)
        R0_table = R0_env[:, all_e]
        R0_harv_table = R0_table + dgas[:, all_p]
        B0 = F.softplus(b0_b) + 0.1
        c = torch.exp(lc_b)

        N_t, R_t = all_d[:, 0].unsqueeze(0) * B0, R0_table
        preds = []
        for p in range(1, 6):
            Ri_h = (R_t * inv_h + fresh_h * R0_harv_table) if p > 1 else R0_harv_table
            N0_h = N_t.clamp_min(0.0) * inv_h + EPS_SEED * (B0 * inv_h)
            Nf_h, _ = _euler_batch_jit(N0_h, Ri_h, Theta, W, alpha, mort, c, DT, n_steps)
            preds.append(Nf_h / (Nf_h.sum(-1, keepdim=True) + 1e-12))
            if p < 5:
                Ri_t = (R_t * inv_t + fresh_t * R0_table) if p > 1 else R0_table
                N0_t = N_t.clamp_min(0.0) * inv_t + EPS_SEED * (B0 * inv_t)
                N_t, R_t = _euler_batch_jit(N0_t, Ri_t, Theta, W, alpha, mort, c, DT, n_steps)
        pr_all = torch.stack(preds, dim=2).cpu()

    tgt_tr = data_s[tr_idx, 1:]
    train_kls, seed_losses, seed_weights, seed_params, seed_preds = {}, {}, {}, {}, {}
    for j, s in enumerate(SEEDS):
        kl = float((tgt_tr * torch.log((tgt_tr + 1e-6) / (pr_all[j, tr_idx] + 1e-6))).sum(-1).mean().item())
        train_kls[s] = kl
        seed_losses[s] = float(best_loss[j].item())
        seed_weights[s] = {nm: best_sd[kp][j].detach().cpu().clone() for kp, nm in enumerate(names)}
        seed_params[s] = {
            'Theta': Theta[j].cpu(), 'W': W[j].cpu(), 'alpha': alpha[j].cpu(), 'mort': mort[j].cpu(),
            'R0_table': R0_table[j].cpu(), 'R0_harv_table': R0_harv_table[j].cpu(), 'dgas': dgas[j].cpu(),
            'B0': B0[j].squeeze().cpu(), 'c': c[j].squeeze().cpu(),
        }
        seed_preds[s] = pr_all[j]

    best_seed = min(SEEDS, key=lambda s: train_kls[s])
    ens_preds = torch.stack(list(seed_preds.values())).mean(dim=0)
    U = data_s.numpy()
    bc = lambda P, Q: 1.0 - np.minimum(P, Q).sum(-1)
    n_bc = bc(seed_preds[best_seed][te_idx].numpy(), U[te_idx, 1:])
    fp_bc = bc(np.repeat(U[te_idx, 0:1], 5, axis=1), U[te_idx, 1:])
    print(f'[{name:10s}] S={S} best_seed={best_seed} (trKL={train_kls[best_seed]:.4f}) | test BC={n_bc.mean():.4f} vs FP={fp_bc.mean():.4f} | wins={(n_bc < fp_bc).sum()}/15')
    return {
        'name': name,
        'seeds': SEEDS,
        'best_seed': best_seed,
        'train_idx': tr_idx,
        'test_idx': te_idx,
        'train_kls': train_kls,
        'seed_losses': seed_losses,
        'seed_weights': seed_weights,
        'seed_params': seed_params,
        'seed_preds': seed_preds,
        'ensemble_preds': ens_preds,
        'strains': strains_s,
        'strains_74': strains_s,
        'd_tube': D_TUBE,
        'd_harv': D_HARV,
        'dilution_factor': D_HARV,
        'eps_seed': EPS_SEED,
        'c_w': C_W,
        'l2_alpha': L2_ALPHA,
        'l2_theta': L2_THETA,
        'l2_mort': L2_MORT,
        'c_init': C_INIT,
        'b0_init': B0_INIT,
        'lr': LR,
        'dt': DT,
    }


def main():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d74, s74 = build_host_dataset(OSU_IDX)
    d76, s76 = build_host_dataset(BRRS_IDX)

    ck_main = train_regime_20seeds('BRRS_5psi', d74, s74, OSU_IDX + BRRS_30B_IDX, BRRS_5B_IDX, dev)
    out_20 = os.path.join(DATA_DIR, 'German_11_26_gas2K_20Seeds.pt')
    torch.save(ck_main, out_20)

    bs = ck_main['best_seed']
    bp = ck_main['seed_params'][bs]
    torch.save({
        **bp,
        'd_tube': D_TUBE, 'd_harv': D_HARV, 'dilution_factor': D_HARV,
        'eps_seed': EPS_SEED, 'c_w': C_W, 'l2_alpha': L2_ALPHA,
        'l2_theta': L2_THETA, 'l2_mort': L2_MORT,
        'c_init': C_INIT, 'b0_init': B0_INIT, 'lr': LR, 'dt': DT,
        'best_seed': bs, 'ensemble_preds': ck_main['ensemble_preds'], 'strains_81': s74,
    }, os.path.join(DATA_DIR, 'German_champion_model_params.pt'))

    dM_ens = np.mean([ck_main['seed_params'][s]['Theta'].numpy() @ (ck_main['seed_params'][s]['R0_table'].numpy()[2] - ck_main['seed_params'][s]['R0_table'].numpy()[0]) for s in SEEDS], 0)
    dT_ens = np.mean([ck_main['seed_params'][s]['Theta'].numpy() @ (ck_main['seed_params'][s]['R0_table'].numpy()[4] - ck_main['seed_params'][s]['R0_table'].numpy()[0]) for s in SEEDS], 0)
    Th_b = bp['Theta'].numpy()
    P_b = Th_b / Th_b.sum(axis=1, keepdims=True)
    R_b = bp['R0_table'].numpy()
    pm_b, pt_b = P_b @ (R_b[2] - R_b[0]), P_b @ (R_b[4] - R_b[0])
    df = pd.DataFrame({
        'Strain_Index': np.arange(len(s74)),
        'Strain_Name': s74,
        'Raw_Theta_R0': Th_b[:, 0],
        'Raw_Theta_R1': Th_b[:, 1],
        'Raw_Theta_R2': Th_b[:, 2],
        'Projected_Affinity_MeOH_5psi': pm_b,
        'Projected_Affinity_TMA_5psi': pt_b,
        'Chemical_Preference_MeOH_minus_TMA_5psi': pm_b - pt_b,
        'Ens20_GrowthGain_MeOH_5psi': dM_ens,
        'Ens20_GrowthGain_TMA_5psi': dT_ens,
        'Ens20_GrowthGain_Diff_MeOH_minus_TMA': dM_ens - dT_ens,
        'Self_Limitation_Alpha': bp['alpha'].numpy(),
        'Intrinsic_Mortality_m': bp['mort'].numpy(),
    })
    df.to_csv(os.path.join(DATA_DIR, 'German_Contrast_Vector_Strain_Affinities.csv'), index=False)

    si_bundle = {
        'BRRS_30psi': train_regime_20seeds('BRRS_30psi', d74, s74, OSU_IDX + BRRS_5B_IDX, BRRS_30B_IDX, dev),
        'OSU_5psi':   train_regime_20seeds('OSU_5psi',   d76, s76, BRRS_IDX + OSU_30B_IDX, OSU_5B_IDX, dev),
        'OSU_30psi':  train_regime_20seeds('OSU_30psi',  d76, s76, BRRS_IDX + OSU_5B_IDX, OSU_30B_IDX, dev),
    }
    out_si = os.path.join(DATA_DIR, 'German_SI_3Regimes_9traj_mort_20Seeds.pt')
    torch.save(si_bundle, out_si)
    print(f'Saved {out_20}, German_champion_model_params.pt, German_Contrast_Vector_Strain_Affinities.csv, and {out_si}')


if __name__ == '__main__':
    main()
