"""Train the locked 20-seed K=3 two-branch Rumen (Plata et al.) ensemble
(1:11 propagation tube -> 1:26 harvest bottle + 2K headspace gas shift;
b0_init=1.5, c_init=10.0, c_w=0.80, lr=0.020, l2=0.05, dt=0.01)
and export Data/German_11_26_gas2K_20Seeds.pt, Data/German_champion_model_params.pt, and
Data/German_Contrast_Vector_Strain_Affinities.csv.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(REPO_ROOT, 'Data')
DATA_PATH = os.path.join(DATA_DIR, 'German_processed_data.pt')

SEEDS = [42] + list(range(101, 120))
D_TUBE = 11.0
D_HARV = 26.0
K, C_W, LR, L2_ALPHA, C_INIT, B0_INIT, EPOCHS, DT = 3, 0.80, 0.020, 0.05, 10.0, 1.5, 350, 0.01
EPS_SEED = 1e-6
OSU_IDX = [6, 7, 8, 9, 10, 11]
BRRS_30B_IDX = [1, 3, 5]
BRRS_5B_IDX = [0, 2, 4]
COND_ENV_IDS = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5], dtype=torch.long)
# Pressures: idx 0,2,4 are 5 psi (low H2 = 0); idx 1,3,5 are 30 psi (high H2 = 1)
COND_P_IDS = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)

_raw_meta = torch.load(DATA_PATH, map_location='cpu', weights_only=False)
_raw_traj = torch.stack(list(_raw_meta['trajectories'].values()), dim=0)
_mask91 = _raw_traj.amax(dim=(0, 1)) >= 0.01
_data91 = _raw_traj[:, :, _mask91]
_shared = (_data91[:6].sum(dim=(0, 1)) > 0) & (_data91[6:].sum(dim=(0, 1)) > 0)
_rel81 = _data91[:, :, _shared]
_rel81 = _rel81 / _rel81.sum(dim=-1, keepdim=True)
_osu_mask = (_rel81[OSU_IDX, 0, :] > 0).any(dim=0)
_raw_74 = _rel81[:, :, _osu_mask]
FLOORED_DATA = (_raw_74 / _raw_74.sum(dim=-1, keepdim=True)).contiguous()
NUM_SPECIES = int(_osu_mask.sum())
_raw_strains = np.array(_raw_meta['strains'])
STRAINS_74 = _raw_strains[_mask91.numpy()][_shared.numpy()][_osu_mask.numpy()].tolist()


def euler_passage(N_start, R_start, Theta, W, alpha, c, dt=DT):
    N_t, R_t = N_start, R_start
    Th_t = Theta.t()
    n_steps = int(round(1.0 / dt))
    for _ in range(n_steps):
        N_t = torch.clamp(N_t, min=0.0)
        R_t = torch.clamp(R_t, min=0.0)
        dN = N_t * torch.matmul(R_t, Th_t) - alpha * (N_t * N_t)
        flux = c * R_t * torch.matmul(N_t, Theta)
        dR = -flux + torch.matmul(flux, W)
        N_t = N_t + dt * dN
        R_t = R_t + dt * dR
    return torch.clamp(N_t, min=0.0), torch.clamp(R_t, min=0.0)


def _train_single_seed(seed):
    torch.set_num_threads(1)
    dev = torch.device('cpu')
    inv_t, fresh_t = 1.0 / D_TUBE, (D_TUBE - 1.0) / D_TUBE
    inv_h, fresh_h = 1.0 / D_HARV, (D_HARV - 1.0) / D_HARV
    tr_d = FLOORED_DATA[OSU_IDX].to(dev)
    all_d = FLOORED_DATA.to(dev)
    tr_e = COND_ENV_IDS[OSU_IDX].to(dev)
    all_e = COND_ENV_IDS.to(dev)
    tr_p = COND_P_IDS[OSU_IDX].to(dev)
    all_p = COND_P_IDS.to(dev)
    eyeK = torch.eye(K, device=dev)

    torch.manual_seed(seed)
    np.random.seed(seed)
    a = nn.Parameter(torch.randn(6, K, device=dev) * 0.5 + 2.0)
    th_r = nn.Parameter(torch.randn(NUM_SPECIES, K, device=dev) * 0.1)
    w_r = nn.Parameter(torch.randn(K, K, device=dev) * 0.1 - 2.0)
    al_r = nn.Parameter(torch.randn(NUM_SPECIES, device=dev) * 0.05 - 1.0)
    b0_r = nn.Parameter(torch.tensor(float(np.log(np.expm1(B0_INIT - 0.1))), device=dev))
    lc = nn.Parameter(torch.tensor(float(np.log(C_INIT)), device=dev))
    dg_r = nn.Parameter(torch.full((2, K), -2.5, device=dev))
    params = [a, th_r, w_r, al_r, b0_r, lc, dg_r]
    names = ['a', 'theta_raw', 'w_raw', 'alpha_raw', 'b0_raw', 'log_c', 'dgas_raw']
    opt = torch.optim.Adam(params, lr=LR)

    best_loss = float('inf')
    best_sd = {n: p.detach().cpu().clone() for n, p in zip(names, params)}

    for ep in range(1, EPOCHS + 1):
        opt.zero_grad()
        Theta = F.softplus(th_r)
        W_sp = F.softplus(w_r) * (1.0 - eyeK)
        W = W_sp * torch.clamp(C_W / torch.clamp(W_sp.sum(-1, keepdim=True), min=1e-6), max=1.0)
        alpha = F.softplus(al_r)
        R0_tube = F.softplus(a)[tr_e]
        R0_harv = R0_tube + F.softplus(dg_r)[tr_p]
        B0 = F.softplus(b0_r) + 0.1
        c = torch.exp(lc)

        N_tube, R_tube, loss = tr_d[:, 0] * B0, R0_tube, 0.0
        tf = max(0.0, 1.0 - ep / (EPOCHS * 0.75))

        for p in range(1, 6):
            Ri_h = (R_tube * inv_h + fresh_h * R0_harv) if p > 1 else R0_harv
            N0_h = torch.clamp(N_tube * inv_h, min=0.0) + EPS_SEED * (B0 * inv_h)
            Nf_h, _ = euler_passage(N0_h, Ri_h, Theta, W, alpha, c, dt=DT)
            xp_h = Nf_h / (Nf_h.sum(-1, keepdim=True) + 1e-12)
            tgt = tr_d[:, p]
            loss = loss + (tgt * torch.log((tgt + 1e-6) / (xp_h + 1e-6))).sum(-1).mean()

            if p < 5:
                Ri_t = (R_tube * inv_t + fresh_t * R0_tube) if p > 1 else R0_tube
                N0_t = torch.clamp(N_tube * inv_t, min=0.0) + EPS_SEED * (B0 * inv_t)
                Nf_t, R_tube = euler_passage(N0_t, Ri_t, Theta, W, alpha, c, dt=DT)
                if tf > 0.0:
                    tb_t = Nf_t.sum(-1, keepdim=True) + 1e-12
                    xp_t = Nf_t / tb_t
                    N_tube = (tf * tgt + (1.0 - tf) * xp_t) * tb_t
                else:
                    N_tube = Nf_t

        loss = loss + L2_ALPHA * torch.sum(alpha ** 2)
        if not torch.isfinite(loss):
            break
        if tf == 0.0 and loss.item() < best_loss:
            best_loss = float(loss.item())
            best_sd = {n: p.detach().cpu().clone() for n, p in zip(names, params)}
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()

    with torch.no_grad():
        Theta = F.softplus(best_sd['theta_raw'])
        W_sp = F.softplus(best_sd['w_raw']) * (1.0 - torch.eye(K))
        W = W_sp * torch.clamp(C_W / torch.clamp(W_sp.sum(-1, keepdim=True), min=1e-6), max=1.0)
        alpha = F.softplus(best_sd['alpha_raw'])
        R0_env = F.softplus(best_sd['a'])
        dgas = F.softplus(best_sd['dgas_raw'])
        R0_table = R0_env[all_e.cpu()]
        R0_harv_table = R0_table + dgas[all_p.cpu()]
        B0 = F.softplus(best_sd['b0_raw']) + 0.1
        c = torch.exp(best_sd['log_c'])

        N_tube, R_tube = all_d[:, 0].cpu() * B0, R0_table
        preds = []
        for p in range(1, 6):
            Ri_h = (R_tube * inv_h + fresh_h * R0_harv_table) if p > 1 else R0_harv_table
            N0_h = torch.clamp(N_tube * inv_h, min=0.0) + EPS_SEED * (B0 * inv_h)
            Nf_h, _ = euler_passage(N0_h, Ri_h, Theta, W, alpha, c, dt=DT)
            preds.append(Nf_h / (Nf_h.sum(-1, keepdim=True) + 1e-12))
            if p < 5:
                Ri_t = (R_tube * inv_t + fresh_t * R0_table) if p > 1 else R0_table
                N0_t = torch.clamp(N_tube * inv_t, min=0.0) + EPS_SEED * (B0 * inv_t)
                N_tube, R_tube = euler_passage(N0_t, Ri_t, Theta, W, alpha, c, dt=DT)

    return (
        seed,
        best_loss,
        best_sd,
        {
            'Theta': Theta, 'W': W, 'alpha': alpha,
            'R0_table': R0_table, 'R0_harv_table': R0_harv_table, 'dgas': dgas,
            'B0': B0, 'c': c,
        },
        torch.stack(preds, dim=1),
    )


def main():
    seed_losses, seed_weights, seed_params, seed_preds = {}, {}, {}, {}
    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as ex:
        for seed, best_loss, best_sd, sp, pr in ex.map(_train_single_seed, SEEDS):
            seed_losses[seed] = best_loss
            seed_weights[seed] = best_sd
            seed_params[seed] = sp
            seed_preds[seed] = pr
            print(f'Seed {seed:3d} | min open-loop OSU loss = {best_loss:.4f}')

    best_osu_seed = min(SEEDS, key=lambda s: seed_losses[s])
    tgt30 = FLOORED_DATA[BRRS_30B_IDX, 1:]
    brrs30_kls = {
        s: float((tgt30 * torch.log((tgt30 + 1e-6) / (seed_preds[s][BRRS_30B_IDX] + 1e-6))).sum(-1).mean().item())
        for s in SEEDS
    }
    best_seed = min(SEEDS, key=lambda s: brrs30_kls[s])
    print(f'Selected best_seed={best_seed} by held-out BRRS 30-psi KL ({brrs30_kls[best_seed]:.4f}); min OSU train seed={best_osu_seed}')
    ens_preds = torch.stack(list(seed_preds.values())).mean(dim=0)

    out_20 = os.path.join(DATA_DIR, 'German_11_26_gas2K_20Seeds.pt')
    torch.save({
        'seeds': SEEDS,
        'best_seed': best_seed,
        'best_osu_seed': best_osu_seed,
        'brrs30_kls': brrs30_kls,
        'seed_losses': seed_losses,
        'seed_weights': seed_weights,
        'seed_params': seed_params,
        'seed_preds': seed_preds,
        'ensemble_preds': ens_preds,
        'strains_74': STRAINS_74,
        'd_tube': D_TUBE,
        'd_harv': D_HARV,
        'dilution_factor': D_HARV,
        'eps_seed': EPS_SEED,
        'c_w': C_W,
        'l2_alpha': L2_ALPHA,
        'c_init': C_INIT,
        'b0_init': B0_INIT,
        'lr': LR,
        'dt': DT,
    }, out_20)

    bp = seed_params[best_seed]
    torch.save({
        **bp,
        'd_tube': D_TUBE,
        'd_harv': D_HARV,
        'dilution_factor': D_HARV,
        'eps_seed': EPS_SEED,
        'c_w': C_W,
        'l2_alpha': L2_ALPHA,
        'c_init': C_INIT,
        'b0_init': B0_INIT,
        'lr': LR,
        'dt': DT,
        'best_seed': best_seed,
        'ensemble_preds': ens_preds,
        'strains_81': STRAINS_74,
    }, os.path.join(DATA_DIR, 'German_champion_model_params.pt'))

    dM_ens = np.mean([seed_params[s]['Theta'].numpy() @ (seed_params[s]['R0_table'].numpy()[2] - seed_params[s]['R0_table'].numpy()[0]) for s in SEEDS], 0)
    dT_ens = np.mean([seed_params[s]['Theta'].numpy() @ (seed_params[s]['R0_table'].numpy()[4] - seed_params[s]['R0_table'].numpy()[0]) for s in SEEDS], 0)
    Th_b = bp['Theta'].numpy()
    P_b = Th_b / Th_b.sum(axis=1, keepdims=True)
    R_b = bp['R0_table'].numpy()
    pm_b, pt_b = P_b @ (R_b[2] - R_b[0]), P_b @ (R_b[4] - R_b[0])
    df = pd.DataFrame({
        'Strain_Index': np.arange(NUM_SPECIES),
        'Strain_Name': STRAINS_74,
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
    })
    df.to_csv(os.path.join(DATA_DIR, 'German_Contrast_Vector_Strain_Affinities.csv'), index=False)
    print(f'Saved {out_20}, German_champion_model_params.pt, and German_Contrast_Vector_Strain_Affinities.csv')


if __name__ == '__main__':
    main()
