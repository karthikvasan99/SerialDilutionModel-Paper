"""
Hyperparameter Selection for the Livestock Rumen Benchmark (Plata et al.)
Using the Unified Byproduct Cross-Feeding Consumer-Resource Neural ODE (diag(W) = 0) at D = 500, eps_seed = 1e-6, dt = 0.01.

Validation Protocol (Zero Cow BRRS 5-bar Test Leakage):
  - Train strictly on all 6 Cow OSU conditions (Basal H2:CO2, +MeOH, +TMA at 5 bar and 30 bar).
  - Use scheduled teacher forcing (beta_tf: 1.0 -> 0.0 over first 75% of 350 epochs), tracking
    best checkpoint weights strictly during open-loop training (beta_tf == 0.0).
  - Validate hyperparameters across K in [2, 3, 4], c_w in [0.20, 0.40, 0.60, 0.80],
    lr in [0.01, 0.015, 0.02], l2_alpha in [0.0, 0.01, 0.05] (108 configs x 5 seeds)
    strictly by 5-seed mean held-out Cow BRRS 30 bar Simplex KL divergence.
  - Cow BRRS 5 bar conditions remain strictly untouched until final single-pass evaluation.
"""

import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_PATH = os.path.join(PROJECT_ROOT, 'Data', 'German_processed_data.pt')
OUT_CSV = os.path.join(PROJECT_ROOT, 'Data', 'German_BRRS30bar_CV_Unified_D500.csv')

DILUTION_FACTOR = 500.0
EPS_SEED = 1e-6
DT_FIXED = 0.01
OSU_IDX = [6, 7, 8, 9, 10, 11]
BRRS_30B_IDX = [1, 3, 5]
BRRS_5B_IDX = [0, 2, 4]
BRRS_ALL_IDX = [0, 1, 2, 3, 4, 5]

_raw_data = torch.load(DATA_PATH, map_location='cpu', weights_only=False)
_raw_traj = torch.stack(list(_raw_data['trajectories'].values()), dim=0)
_peaks = _raw_traj.amax(dim=(0, 1))
_data_91 = _raw_traj[:, :, _peaks >= 0.01]
_shared_mask = (_data_91[:6].sum(dim=(0, 1)) > 0) & (_data_91[6:].sum(dim=(0, 1)) > 0)
_raw_81 = _data_91[:, :, _shared_mask]
_rel_81 = _raw_81 / _raw_81.sum(dim=-1, keepdim=True)
_osu_t1_mask = (_rel_81[OSU_IDX, 0, :] > 0).any(dim=0)
_raw_74 = _raw_81[:, :, _osu_t1_mask]
FLOORED_DATA = (_raw_74 / _raw_74.sum(dim=-1, keepdim=True)).contiguous()
NUM_SPECIES = int(_osu_t1_mask.sum())
COND_ENV_IDS = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5], dtype=torch.long)


def euler_passage(N_start, R_start, Theta, W, alpha, c, dt=DT_FIXED):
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


def evaluate_config_5seeds(args):
    K, c_w, lr, l2_alpha = args
    torch.set_num_threads(1)
    epochs, dt = 350, DT_FIXED
    inv_D, fresh_frac = 1.0 / DILUTION_FACTOR, (DILUTION_FACTOR - 1.0) / DILUTION_FACTOR
    seeds = [42, 101, 102, 103, 104]
    srows = []

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        a = nn.Parameter(torch.randn(6, K) * 0.5 + 2.0)
        th_r = nn.Parameter(torch.randn(NUM_SPECIES, K) * 0.1)
        w_r = nn.Parameter(torch.randn(K, K) * 0.1 - 2.0)
        al_r = nn.Parameter(torch.randn(NUM_SPECIES) * 0.05 - 1.0)
        b0_r = nn.Parameter(torch.tensor(float(np.log(np.expm1(5.0 - 0.1)))))
        lc = nn.Parameter(torch.tensor(0.0))
        params = [a, th_r, w_r, al_r, b0_r, lc]
        opt = torch.optim.Adam(params, lr=lr)

        tr_d, tr_e = FLOORED_DATA[OSU_IDX], COND_ENV_IDS[OSU_IDX]
        best_loss = float('inf')
        best_params = [p.detach().clone() for p in params]

        for ep in range(1, epochs + 1):
            opt.zero_grad()
            Theta = F.softplus(th_r)
            W_sp = F.softplus(w_r) * (1.0 - torch.eye(K))
            W = W_sp * torch.clamp(c_w / torch.clamp(W_sp.sum(-1, keepdim=True), min=1e-6), max=1.0)
            alpha = F.softplus(al_r)
            R0_t = F.softplus(a)
            B0 = F.softplus(b0_r) + 0.1
            c = torch.exp(lc)

            N_c, R0, R_p, loss = tr_d[:, 0] * B0, R0_t[tr_e], R0_t[tr_e], 0.0
            tf = max(0.0, 1.0 - ep / (epochs * 0.75))

            for p in range(1, 6):
                Ri = (R_p * inv_D + fresh_frac * R0) if p > 1 else R0
                N0 = torch.clamp(N_c * inv_D, min=0.0) + EPS_SEED * (B0 * inv_D)
                Nf, R_p = euler_passage(N0, Ri, Theta, W, alpha, c, dt=dt)
                tb = Nf.sum(-1, keepdim=True) + 1e-12
                xp = Nf / tb
                tgt = tr_d[:, p]
                loss = loss + (tgt * torch.log((tgt + 1e-6) / (xp + 1e-6))).sum(-1).mean()
                N_c = (tf * tgt + (1.0 - tf) * xp) * tb if tf > 0 else Nf

            loss = loss + l2_alpha * torch.sum(alpha ** 2)
            if not torch.isfinite(loss):
                break
            if tf == 0.0 and loss.item() < best_loss:
                best_loss = loss.item()
                best_params = [p.detach().clone() for p in params]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()

        with torch.no_grad():
            a, th_r, w_r, al_r, b0_r, lc = best_params
            Theta = F.softplus(th_r)
            alpha = F.softplus(al_r)
            R0_t = F.softplus(a)
            B0 = F.softplus(b0_r) + 0.1
            c = torch.exp(lc)
            W_sp = F.softplus(w_r) * (1.0 - torch.eye(K))
            W = W_sp * torch.clamp(c_w / torch.clamp(W_sp.sum(-1, keepdim=True), min=1e-6), max=1.0)

            def ev(idxs):
                d, e = FLOORED_DATA[idxs], COND_ENV_IDS[idxs]
                Nc, R0, Rp, preds, kl = d[:, 0] * B0, R0_t[e], R0_t[e], [], 0.0
                for p in range(1, 6):
                    Ri = (Rp * inv_D + fresh_frac * R0) if p > 1 else R0
                    N0 = torch.clamp(Nc * inv_D, min=0.0) + EPS_SEED * (B0 * inv_D)
                    Nf, Rp = euler_passage(N0, Ri, Theta, W, alpha, c, dt=dt)
                    xp = Nf / (Nf.sum(-1, keepdim=True) + 1e-12)
                    preds.append(xp)
                    tgt = d[:, p]
                    kl += float((tgt * torch.log((tgt + 1e-6) / (xp + 1e-6))).sum(-1).mean().item())
                    Nc = Nf
                pr = torch.stack(preds, 1).numpy()
                tr = d[:, 1:].numpy()
                return pr, kl / 5.0, float(pearsonr(tr.flatten(), pr.flatten())[0])

            op, _, r_osu = ev(OSU_IDX)
            _, kl_30b, r_30b = ev(BRRS_30B_IDX)
            tp, _, r_5b = ev(BRRS_5B_IDX)
            _, _, r_all_brrs = ev(BRRS_ALL_IDX)

            r0, th = R0_t.numpy(), Theta.numpy()
            dm, dtv = r0[2] - r0[0], r0[4] - r0[0]
            vm, vt = dm / (np.linalg.norm(dm) + 1e-12), dtv / (np.linalg.norm(dtv) + 1e-12)
            ang = float(np.degrees(np.arccos(np.clip(np.dot(vm, vt), -1.0, 1.0))))
            trade = float(pearsonr(th @ vm, th @ vt)[0])
            om, otm = float(op[2, -1, 0] * 100.0), float(op[4, -1, 0] * 100.0)
            bm, btm = float(tp[1, -1, 0] * 100.0), float(tp[2, -1, 0] * 100.0)
            srows.append({
                'seed': seed, 'r_osu': r_osu, 'kl_30b': kl_30b, 'r_30b': r_30b,
                'r_5b': r_5b, 'r_all_brrs': r_all_brrs, 'brrs_m': bm, 'brrs_t': btm,
                'ang': ang, 'trade': trade,
                'rev': bool((om > otm) and (bm < 10.51) and (btm > 1.96) and (btm > bm)),
            })

    sdf = pd.DataFrame(srows)
    return {
        'K': K, 'c_w': c_w, 'lr': lr, 'l2': l2_alpha,
        'mean_kl_30b': float(sdf['kl_30b'].mean()),
        'sem_kl_30b': float(sdf['kl_30b'].std() / np.sqrt(len(sdf))),
        'mean_r_osu': float(sdf['r_osu'].mean()),
        'mean_r_30b': float(sdf['r_30b'].mean()),
        'mean_r_5b': float(sdf['r_5b'].mean()),
        'mean_r_brrs': float(sdf['r_all_brrs'].mean()),
        'mean_brrs_m': float(sdf['brrs_m'].mean()),
        'mean_brrs_t': float(sdf['brrs_t'].mean()),
        'mean_ang': float(sdf['ang'].mean()),
        'mean_trade': float(sdf['trade'].mean()),
        'rev_frac': float(sdf['rev'].mean()),
    }


def main():
    cfgs = [
        (K, cw, lr, l2)
        for K in [2, 3, 4]
        for cw in [0.20, 0.40, 0.60, 0.80]
        for lr in [0.01, 0.015, 0.02]
        for l2 in [0.0, 0.01, 0.05]
    ]
    t0 = time.time()
    print(f"Unified German 30-bar Validation ({len(cfgs)} configs x 5 seeds, D={DILUTION_FACTOR:.0f})...", flush=True)
    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as ex:
        df = pd.DataFrame(list(ex.map(evaluate_config_5seeds, cfgs)))
    df = df.sort_values('mean_kl_30b').reset_index(drop=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"Saved {len(df)} ranked rows to {OUT_CSV} in {time.time() - t0:.1f}s")
    print(df.head(15).to_string(index=True))


if __name__ == '__main__':
    main()
