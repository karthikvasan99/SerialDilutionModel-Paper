"""
Systematic 5-Fold Cross-Validation for Venturelli et al. (Ophelia) Dataset
Strictly evaluated within Data/train_data.mat (102 communities).
Test data (Data/test_data.mat) is strictly locked and untouched.

Explicitly models the experimental 24-hour 1:20 serial dilution protocol:
  - Cycle 1 (0 -> 24 h): integrate [0, 2] dimensionless time (1 unit = 12 h) -> read N(12h), N(24h)
  - Transfer 1 (at 24 h): N(24+) = N(24) / 20, R(24+) = R(24) / 20 + (19/20) R_0
  - Cycle 2 (24 -> 48 h): integrate [0, 2] -> read N(36h), N(48h)
  - Transfer 2 (at 48 h): N(48+) = N(48) / 20, R(48+) = R(48) / 20 + (19/20) R_0
  - Cycle 3 (48 -> 60 h): integrate [0, 1] -> read N(60h)

Primary Selection Metric: Discrete Simplex Held-Out KL Divergence (nats).
Training Loss: Generalized KL (I-divergence) for unnormalized positive OD600 abundances (Dixit 2020, Phys. Rev. Res. 2, 023201 Eq. B1).
Also tracks Generalized KL (GKL), Absolute/Relative R2, MAE, and Pearson r.
"""

import os
import time
from concurrent.futures import ProcessPoolExecutor
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import pearsonr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)


class OpheliaByproductODE(nn.Module):
    def __init__(self, K=3, max_crossfeed=0.20, dilution_factor=20.0):
        super().__init__()
        self.N, self.K = 12, K
        self.max_crossfeed = max_crossfeed
        self.dilution_factor = float(dilution_factor)
        # Partition initial total latent resource budget (~3.5) evenly across K so Euler integration
        # starts on the same biological timescale regardless of K without overflow at K=7,8.
        init_r0 = 3.5 / float(K)
        a_mean = float(np.log(np.expm1(init_r0)))
        self.a = nn.Parameter(torch.randn(1, K) * 0.15 + a_mean)
        self.theta_raw = nn.Parameter(torch.randn(12, K) * 0.1 + 0.5)
        self.w_raw = nn.Parameter(torch.randn(K, K) * 0.1 - 2.0)
        self.alpha_raw = nn.Parameter(torch.randn(12) * 0.05 - 0.5)
        self.m_raw = nn.Parameter(torch.randn(12) * 0.05 - 2.0)
        self.log_c = nn.Parameter(torch.tensor(2.0))

    def get_params(self):
        Theta = F.softplus(self.theta_raw)
        alpha = F.softplus(self.alpha_raw)
        R0 = F.softplus(self.a)
        c = torch.exp(self.log_c)

        W_sp = F.softplus(self.w_raw)
        W_sp = W_sp * (1.0 - torch.eye(self.K, device=W_sp.device))
        row_sums = W_sp.sum(dim=-1, keepdim=True)
        scale = torch.clamp(self.max_crossfeed / torch.clamp(row_sums, min=1e-6), max=1.0)
        W = W_sp * scale
        return Theta, W, alpha, R0, c

    def get_mort(self):
        return F.softplus(self.m_raw)

    def ode_deriv(self, t, S, Theta, W, alpha, c):
        N_t = torch.clamp(S[..., :self.N], min=0.0)
        R_t = torch.clamp(S[..., self.N:], min=0.0)
        mort = self.get_mort()
        growth = torch.matmul(R_t, Theta.t()) - mort
        dN = N_t * growth - alpha * (N_t ** 2)
        flux = c * R_t * torch.matmul(N_t, Theta)
        byproduct = torch.matmul(flux, W)
        dR = -flux + byproduct
        return torch.cat([dN, dR], dim=-1)

    def _integrate_12h(self, N_start, R_start, Theta, W, alpha, c, dt=0.1, n_steps=10):
        N = N_start
        R = R_start
        Th_t = Theta.t()
        mort = self.get_mort()
        for _ in range(n_steps):
            N = torch.clamp(N, min=0.0)
            R = torch.clamp(R, min=0.0)
            dN = N * (torch.matmul(R, Th_t) - mort) - alpha * (N * N)
            flux = c * R * torch.matmul(N, Theta)
            dR = -flux + torch.matmul(flux, W)
            N = N + dt * dN
            R = R + dt * dR
        return torch.clamp(N, min=0.0), torch.clamp(R, min=0.0)

    def forward(self, N0, dt=0.01, tf_targets=None, tf_ratio=0.0):
        """Roll out 60 h across explicit 24 h (1:20) serial dilution transfers."""
        Theta, W, alpha, R0_table, c = self.get_params()
        B = N0.size(0)
        R0_fresh = R0_table[0].unsqueeze(0).expand(B, -1)
        inv_D = 1.0 / self.dilution_factor
        fresh_frac = (self.dilution_factor - 1.0) / self.dilution_factor
        n_steps = int(round(1.0 / dt))

        def _blend_tf(N_pred, step_idx):
            if tf_ratio > 0.0 and tf_targets is not None:
                return tf_ratio * tf_targets[:, step_idx, :] + (1.0 - tf_ratio) * N_pred
            return N_pred

        # Cycle 1: 0 h -> 12 h -> 24 h
        N_12, R_12 = self._integrate_12h(N0, R0_fresh, Theta, W, alpha, c, dt=dt, n_steps=n_steps)
        N_24, R_24 = self._integrate_12h(_blend_tf(N_12, 1), R_12, Theta, W, alpha, c, dt=dt, n_steps=n_steps)

        # Transfer 1 (24 h, 1:20 dilution into fresh media)
        N_24_dil = _blend_tf(N_24, 2) * inv_D
        R_24_dil = R_24 * inv_D + fresh_frac * R0_fresh

        # Cycle 2: 24 h -> 36 h -> 48 h
        N_36, R_36 = self._integrate_12h(N_24_dil, R_24_dil, Theta, W, alpha, c, dt=dt, n_steps=n_steps)
        N_48, R_48 = self._integrate_12h(_blend_tf(N_36, 3), R_36, Theta, W, alpha, c, dt=dt, n_steps=n_steps)

        # Transfer 2 (48 h, 1:20 dilution into fresh media)
        N_48_dil = _blend_tf(N_48, 4) * inv_D
        R_48_dil = R_48 * inv_D + fresh_frac * R0_fresh

        # Cycle 3: 48 h -> 60 h
        N_60, _ = self._integrate_12h(N_48_dil, R_48_dil, Theta, W, alpha, c, dt=dt, n_steps=n_steps)

        return torch.stack([N0, N_12, N_24, N_36, N_48, N_60], dim=1)


def evaluate_fold(model, val_data, dt=0.01):
    model.eval()
    with torch.no_grad():
        val_pred = model(val_data[:, 0, :], dt=dt).cpu().numpy()
        val_true = val_data.cpu().numpy()

        vt_flat = val_true[:, 1:, :].flatten()
        vp_flat = val_pred[:, 1:, :].flatten()
        ss_tot = np.sum((vt_flat - np.mean(vt_flat)) ** 2)
        r2_abs = 1.0 - np.sum((vt_flat - vp_flat) ** 2) / ss_tot if ss_tot > 0 else 1.0
        r_abs, _ = pearsonr(vt_flat, vp_flat) if np.std(vp_flat) > 0 else (0.0, 1.0)
        mae_abs = np.mean(np.abs(vt_flat - vp_flat))

        tot_true = val_true.sum(axis=-1, keepdims=True) + 1e-8
        tot_pred = val_pred.sum(axis=-1, keepdims=True) + 1e-8
        rel_true = val_true / tot_true
        rel_pred = val_pred / tot_pred

        rt_flat = rel_true[:, 1:, :].flatten()
        rp_flat = rel_pred[:, 1:, :].flatten()
        ss_tot_rel = np.sum((rt_flat - np.mean(rt_flat)) ** 2)
        r2_rel = 1.0 - np.sum((rt_flat - rp_flat) ** 2) / ss_tot_rel if ss_tot_rel > 0 else 1.0
        r_rel, _ = pearsonr(rt_flat, rp_flat) if np.std(rp_flat) > 0 else (0.0, 1.0)
        mae_rel = np.mean(np.abs(rt_flat - rp_flat))

        q_safe = np.clip(rel_pred[:, 1:, :], 1e-6, 1.0)
        p_safe = rel_true[:, 1:, :]
        kl_matrix = np.where(p_safe > 1e-8, p_safe * np.log(np.clip(p_safe, 1e-8, 1.0) / q_safe), 0.0)
        mean_kl_simplex = float(np.mean(np.sum(kl_matrix, axis=-1)))

        eps = 1e-6
        y = val_true[:, 1:, :]
        y_hat = val_pred[:, 1:, :]
        gkl_matrix = (y + eps) * np.log((y + eps) / (y_hat + eps)) - y + y_hat
        mean_gkl = float(np.mean(np.sum(gkl_matrix, axis=-1)))

        return {
            'kl_simplex': mean_kl_simplex,
            'gkl': mean_gkl,
            'r2_abs': float(r2_abs),
            'pearson_abs': float(r_abs),
            'mae_abs': float(mae_abs),
            'r2_rel': float(r2_rel),
            'pearson_rel': float(r_rel),
            'mae_rel': float(mae_rel),
        }


def compute_gkl_loss(N_pred, N_true, eps=1e-6):
    """Generalized KL divergence (Dixit 2020, Eq. B1) over post-inoculation OD600 trajectories."""
    yp = N_pred[:, 1:, :]
    yt = N_true[:, 1:, :]
    gkl = (yt + eps) * torch.log((yt + eps) / (yp + eps)) - yt + yp
    return gkl.sum(dim=-1).mean()


def run_single_config(args):
    K, cw, l2_alpha, train_np, folds, lr, epochs = args
    torch.set_num_threads(1)
    train_tensor = torch.tensor(train_np, dtype=torch.float32, device='cpu')
    t0_cfg = time.time()
    fold_metrics = []

    for fold_idx in range(len(folds)):
        val_idx = folds[fold_idx]
        train_idx = np.concatenate([folds[i] for i in range(len(folds)) if i != fold_idx])
        fold_train = train_tensor[train_idx]
        fold_val = train_tensor[val_idx]

        torch.manual_seed(42 + fold_idx * 10)
        np.random.seed(42 + fold_idx * 10)

        model = OpheliaByproductODE(K=K, max_crossfeed=cw, dilution_factor=20.0)
        opt = torch.optim.Adam(model.parameters(), lr=lr)

        best_train_loss = float('inf')
        best_weights = {k: v.clone() for k, v in model.state_dict().items()}

        for ep in range(1, epochs + 1):
            tf_ratio = max(0.0, 1.0 - ep / (epochs * 0.75))
            opt.zero_grad()
            N_pred = model(fold_train[:, 0, :], dt=0.01, tf_targets=fold_train, tf_ratio=tf_ratio)
            loss = compute_gkl_loss(N_pred, fold_train, eps=1e-6)
            if l2_alpha > 0.0:
                _, _, alpha, _, _ = model.get_params()
                loss = loss + l2_alpha * torch.sum(alpha ** 2)
            if not torch.isfinite(loss):
                break
            if tf_ratio == 0.0 and loss.item() < best_train_loss:
                best_train_loss = loss.item()
                best_weights = {k: v.clone() for k, v in model.state_dict().items()}
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

        model.load_state_dict(best_weights)
        fold_metrics.append(evaluate_fold(model, fold_val))

    elapsed_cfg = time.time() - t0_cfg
    kl_sim_list = [m['kl_simplex'] for m in fold_metrics]
    gkl_list = [m['gkl'] for m in fold_metrics]
    r2_abs_list = [m['r2_abs'] for m in fold_metrics]
    r_abs_list = [m['pearson_abs'] for m in fold_metrics]
    mae_abs_list = [m['mae_abs'] for m in fold_metrics]
    r2_rel_list = [m['r2_rel'] for m in fold_metrics]
    r_rel_list = [m['pearson_rel'] for m in fold_metrics]
    mae_rel_list = [m['mae_rel'] for m in fold_metrics]

    return {
        'K': K,
        'c_w': cw,
        'l2_alpha': l2_alpha,
        'Mean_HeldOut_KL_Simplex': float(np.mean(kl_sim_list)),
        'Std_HeldOut_KL_Simplex': float(np.std(kl_sim_list)),
        'SEM_HeldOut_KL_Simplex': float(np.std(kl_sim_list) / np.sqrt(len(folds))),
        'Mean_HeldOut_GKL': float(np.mean(gkl_list)),
        'Std_HeldOut_GKL': float(np.std(gkl_list)),
        'Mean_HeldOut_R2_Abs': float(np.mean(r2_abs_list)),
        'Std_HeldOut_R2_Abs': float(np.std(r2_abs_list)),
        'Mean_HeldOut_Pearson_Abs': float(np.mean(r_abs_list)),
        'Mean_HeldOut_MAE_Abs': float(np.mean(mae_abs_list)),
        'Mean_HeldOut_R2_Rel': float(np.mean(r2_rel_list)),
        'Std_HeldOut_R2_Rel': float(np.std(r2_rel_list)),
        'Mean_HeldOut_Pearson_Rel': float(np.mean(r_rel_list)),
        'Mean_HeldOut_MAE_Rel': float(np.mean(mae_rel_list)),
        'Fold1_KL': kl_sim_list[0],
        'Fold2_KL': kl_sim_list[1],
        'Fold3_KL': kl_sim_list[2],
        'Fold4_KL': kl_sim_list[3],
        'Fold5_KL': kl_sim_list[4],
        'Fold1_R2_Abs': r2_abs_list[0],
        'Fold2_R2_Abs': r2_abs_list[1],
        'Fold3_R2_Abs': r2_abs_list[2],
        'Fold4_R2_Abs': r2_abs_list[3],
        'Fold5_R2_Abs': r2_abs_list[4],
        '_elapsed': elapsed_cfg,
    }


def main():
    train_mat = loadmat(os.path.join(PROJECT_ROOT, 'Data', 'train_data.mat'))['train_data']
    train_valid = np.array([
        np.nan_to_num(train_mat[i], nan=0.0)
        for i in range(train_mat.shape[0])
        if not np.isnan(train_mat[i][0]).any() and np.sum(train_mat[i][0]) > 1e-4
    ], dtype=np.float32)

    N_comms, N_timepoints, S = train_valid.shape
    print(f"Loaded {N_comms} training communities (S={S}, T={N_timepoints}) with explicit 24h 1:20 transfers.")

    N_FOLDS = 5
    np.random.seed(42)
    shuffled_indices = np.random.permutation(N_comms)
    folds = np.array_split(shuffled_indices, N_FOLDS)
    print(f"5-Fold Partition sizes: {[len(f) for f in folds]}")

    K_LIST = [2, 3, 4, 5, 6, 7, 8]
    CW_LIST = [0.20, 0.40, 0.60, 0.80]
    L2_LIST = [0.0, 0.0001, 0.001, 0.01]
    LR = 0.020
    EPOCHS = 400

    tasks = [(K, cw, l2, train_valid, folds, LR, EPOCHS) for K in K_LIST for cw in CW_LIST for l2 in L2_LIST]
    n_workers = min(len(tasks), max(1, (os.cpu_count() or 4) - 2))
    print(f"Running {len(tasks)} configurations x {N_FOLDS} folds ({EPOCHS} epochs, 75% every-12h TF, lr={LR}) across {n_workers} CPU workers...", flush=True)

    start_all = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for idx, res_row in enumerate(ex.map(run_single_config, tasks), 1):
            elapsed_cfg = res_row.pop('_elapsed')
            results.append(res_row)
            print(
                f"[{idx:3d}/{len(tasks)}] K={res_row['K']:d}, c_w={res_row['c_w']:.2f}, l2={res_row['l2_alpha']:.4f} | "
                f"Held-Out Simplex KL: {res_row['Mean_HeldOut_KL_Simplex']:.4f} +/- {res_row['SEM_HeldOut_KL_Simplex']:.4f} | "
                f"Abs R2: {res_row['Mean_HeldOut_R2_Abs']:.4f} | Rel R2: {res_row['Mean_HeldOut_R2_Rel']:.4f} ({elapsed_cfg:.1f}s)",
                flush=True
            )

    print(f"\nAll {len(tasks)} configurations finished in {(time.time() - start_all) / 60:.2f} minutes.")

    df = pd.DataFrame(results).sort_values(by='Mean_HeldOut_KL_Simplex', ascending=True).reset_index(drop=True)
    out_csv = os.path.join(PROJECT_ROOT, 'Data', 'Ophelia_HeldOut_KL_5Fold_Search_Results.csv')
    df.to_csv(out_csv, index=False)
    print(f"Saved complete 5-fold CV results to {out_csv}")

    print("\n" + "=" * 80)
    print("TOP 10 CONFIGURATIONS RANKED BY HELD-OUT SIMPLEX KL DIVERGENCE")
    print("=" * 80)
    cols_show = ['K', 'c_w', 'l2_alpha', 'Mean_HeldOut_KL_Simplex', 'SEM_HeldOut_KL_Simplex', 'Mean_HeldOut_GKL', 'Mean_HeldOut_R2_Abs', 'Mean_HeldOut_R2_Rel', 'Mean_HeldOut_MAE_Abs']
    print(df[cols_show].head(10).to_string(index=True))


if __name__ == '__main__':
    main()
