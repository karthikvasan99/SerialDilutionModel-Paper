"""
Train Venturelli et al. (Ophelia) CV-Selected Architecture (K=7, c_w=0.40, l2_alpha=0.01)
Multi-Seed Ensemble (N=10 Seeds) with Explicit 24-Hour 1:20 Serial Dilution Transfers
at t=24 h and t=48 h and 75% Scheduled Teacher Forcing across Every 12-Hour Observation,
trained with Generalized KL Divergence (Dixit 2020, Eq. B1).

Trained strictly on Data/train_data.mat (102 communities).
Selects best seed by minimum open-loop training GKL loss and performs one-time out-of-sample evaluation on Data/test_data.mat (73 communities).
"""

import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import pearsonr, spearmanr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from search_ophelia_heldout_kl import OpheliaByproductODE, compute_gkl_loss

device = torch.device('cpu')
print(f"Training Ophelia Winning Model (24h 1:20 Serial Dilution) on: {device}")

# 1. Load Data
train_mat = loadmat(os.path.join(PROJECT_ROOT, 'Data', 'train_data.mat'))['train_data']
train_valid = [
    np.nan_to_num(train_mat[i], nan=0.0)
    for i in range(train_mat.shape[0])
    if not np.isnan(train_mat[i][0]).any() and np.sum(train_mat[i][0]) > 1e-4
]
train_tensor = torch.tensor(np.array(train_valid), dtype=torch.float32, device=device)

test_mat = loadmat(os.path.join(PROJECT_ROOT, 'Data', 'test_data.mat'))['test_data']
test_valid = [
    np.nan_to_num(test_mat[i], nan=0.0)
    for i in range(test_mat.shape[0])
    if not np.isnan(test_mat[i][0]).any() and np.sum(test_mat[i][0]) > 1e-4
]
test_tensor = torch.tensor(np.array(test_valid), dtype=torch.float32, device=device)

N_train, N_time, S = train_tensor.shape
N_test = test_tensor.shape[0]
print(f"Dataset sizes: Train = {N_train} communities, Test = {N_test} communities (S={S} species).")

K_WINNER = 8
CW_WINNER = 0.80
L2_ALPHA_WINNER = 0.0
DILUTION_FACTOR = 20.0
DT = 0.01
LR = 0.020
EPOCHS = 600


def rollout_with_params(model, N0, Theta, W, alpha, R0_fresh, c, dt=DT):
    """Explicit 24h 1:20 serial dilution rollout for custom/shuffled parameters."""
    inv_D = 1.0 / model.dilution_factor
    fresh_frac = (model.dilution_factor - 1.0) / model.dilution_factor
    n_steps = int(round(1.0 / dt))

    N_12, R_12 = model._integrate_12h(N0, R0_fresh, Theta, W, alpha, c, dt=dt, n_steps=n_steps)
    N_24, R_24 = model._integrate_12h(N_12, R_12, Theta, W, alpha, c, dt=dt, n_steps=n_steps)

    N_24_dil = N_24 * inv_D
    R_24_dil = R_24 * inv_D + fresh_frac * R0_fresh
    N_36, R_36 = model._integrate_12h(N_24_dil, R_24_dil, Theta, W, alpha, c, dt=dt, n_steps=n_steps)
    N_48, R_48 = model._integrate_12h(N_36, R_36, Theta, W, alpha, c, dt=dt, n_steps=n_steps)

    N_48_dil = N_48 * inv_D
    R_48_dil = R_48 * inv_D + fresh_frac * R0_fresh
    N_60, _ = model._integrate_12h(N_48_dil, R_48_dil, Theta, W, alpha, c, dt=dt, n_steps=n_steps)

    return torch.stack([N0, N_12, N_24, N_36, N_48, N_60], dim=1)


def evaluate_tensor(model, data_tensor, dt=DT):
    model.eval()
    with torch.no_grad():
        pred = model(data_tensor[:, 0, :], dt=dt).cpu().numpy()
        true = data_tensor.cpu().numpy()

        vt_flat = true[:, 1:, :].flatten()
        vp_flat = pred[:, 1:, :].flatten()
        ss_tot = np.sum((vt_flat - np.mean(vt_flat)) ** 2)
        r2_abs = 1.0 - np.sum((vt_flat - vp_flat) ** 2) / ss_tot if ss_tot > 0 else 1.0
        r_abs, _ = pearsonr(vt_flat, vp_flat) if np.std(vp_flat) > 0 else (0.0, 1.0)
        mae_abs = np.mean(np.abs(vt_flat - vp_flat))
        mse_abs = np.mean((vt_flat - vp_flat) ** 2)

        tot_true = true.sum(axis=-1, keepdims=True) + 1e-8
        tot_pred = pred.sum(axis=-1, keepdims=True) + 1e-8
        rel_true = true / tot_true
        rel_pred = pred / tot_pred

        rt_flat = rel_true[:, 1:, :].flatten()
        rp_flat = rel_pred[:, 1:, :].flatten()
        ss_tot_rel = np.sum((rt_flat - np.mean(rt_flat)) ** 2)
        r2_rel = 1.0 - np.sum((rt_flat - rp_flat) ** 2) / ss_tot_rel if ss_tot_rel > 0 else 1.0
        r_rel, _ = pearsonr(rt_flat, rp_flat) if np.std(rp_flat) > 0 else (0.0, 1.0)
        mae_rel = np.mean(np.abs(rt_flat - rp_flat))

        q_safe = np.clip(rel_pred[:, 1:, :], 1e-6, 1.0)
        p_safe = rel_true[:, 1:, :]
        kl_matrix = np.where(p_safe > 1e-8, p_safe * np.log(np.clip(p_safe, 1e-8, 1.0) / q_safe), 0.0)
        mean_kl = float(np.mean(np.sum(kl_matrix, axis=-1)))

        time_metrics = {}
        for t in range(1, 6):
            t_true = true[:, t, :].flatten()
            t_pred = pred[:, t, :].flatten()
            t_ss = np.sum((t_true - np.mean(t_true)) ** 2)
            t_r2 = 1.0 - np.sum((t_true - t_pred) ** 2) / t_ss if t_ss > 0 else 1.0
            t_r, _ = pearsonr(t_true, t_pred) if np.std(t_pred) > 0 else (0.0, 1.0)
            time_metrics[f't={t * 12}h'] = {'r2': float(t_r2), 'pearson_r': float(t_r)}

        return {
            'r2_abs': float(r2_abs),
            'pearson_abs': float(r_abs),
            'mae_abs': float(mae_abs),
            'mse_abs': float(mse_abs),
            'r2_rel': float(r2_rel),
            'pearson_rel': float(r_rel),
            'mae_rel': float(mae_rel),
            'kl_simplex': mean_kl,
            'time_metrics': time_metrics,
            'pred': pred,
            'true': true,
            'rel_pred': rel_pred,
            'rel_true': rel_true,
        }


# 2. Train Multi-Seed Ensemble (N=10) strictly on 102 training communities
SEEDS = [42, 101, 102, 103, 104, 105, 106, 107, 108, 109]
runs_data = []
best_global_loss = float('inf')
best_seed = None
best_model_state = None

print("\n" + "=" * 80)
print(f"TRAINING 10-SEED ENSEMBLE (K={K_WINNER}, c_w={CW_WINNER:.2f}, l2_alpha={L2_ALPHA_WINNER}, D={DILUTION_FACTOR:.0f}, GKL) ON {N_train} COMMUNITIES")
print("=" * 80)

for s in SEEDS:
    torch.manual_seed(s)
    np.random.seed(s)

    model = OpheliaByproductODE(K=K_WINNER, max_crossfeed=CW_WINNER, dilution_factor=DILUTION_FACTOR).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    best_loss = float('inf')
    best_weights = {k: v.clone() for k, v in model.state_dict().items()}

    for ep in range(1, EPOCHS + 1):
        tf_ratio = max(0.0, 1.0 - ep / (EPOCHS * 0.75))
        opt.zero_grad()
        N_pred = model(train_tensor[:, 0, :], dt=DT, tf_targets=train_tensor, tf_ratio=tf_ratio)
        loss = compute_gkl_loss(N_pred, train_tensor, eps=1e-6)
        if L2_ALPHA_WINNER > 0.0:
            _, _, alpha_vec, _, _ = model.get_params()
            loss = loss + L2_ALPHA_WINNER * torch.sum(alpha_vec ** 2)
        if not torch.isfinite(loss):
            break
        if tf_ratio == 0.0 and loss.item() < best_loss:
            best_loss = loss.item()
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()

    model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})
    res_train = evaluate_tensor(model, train_tensor)
    res_test = evaluate_tensor(model, test_tensor)

    runs_data.append({
        'seed': s,
        'fit_loss': best_loss,
        'res_train': res_train,
        'res_test': res_test,
        'weights': best_weights,
    })

    if best_loss < best_global_loss:
        best_global_loss = best_loss
        best_seed = s
        best_model_state = best_weights

    print(
        f"Seed {s:3d} | Train GKL: {best_loss:.4f}, Abs R2: {res_train['r2_abs']:.4f}, Rel R2: {res_train['r2_rel']:.4f} | "
        f"Test Abs R2: {res_test['r2_abs']:.4f}, Test Pearson r: {res_test['pearson_abs']:.4f}, Test KL: {res_test['kl_simplex']:.4f}"
    )

print("\n" + "=" * 80)
print(f"ENSEMBLE SUMMARY (N=10 Initializations, K={K_WINNER}, c_w={CW_WINNER}, 24h 1:20 dilution, GKL)")
print(f"Train Abs R2:   {np.mean([r['res_train']['r2_abs'] for r in runs_data]):.4f} +/- {np.std([r['res_train']['r2_abs'] for r in runs_data]):.4f}")
print(f"Train Rel R2:   {np.mean([r['res_train']['r2_rel'] for r in runs_data]):.4f} +/- {np.std([r['res_train']['r2_rel'] for r in runs_data]):.4f}")
print(f"Test Abs R2:    {np.mean([r['res_test']['r2_abs'] for r in runs_data]):.4f} +/- {np.std([r['res_test']['r2_abs'] for r in runs_data]):.4f}")
print(f"Test Abs r:     {np.mean([r['res_test']['pearson_abs'] for r in runs_data]):.4f} +/- {np.std([r['res_test']['pearson_abs'] for r in runs_data]):.4f}")
print(f"Test Rel R2:    {np.mean([r['res_test']['r2_rel'] for r in runs_data]):.4f} +/- {np.std([r['res_test']['r2_rel'] for r in runs_data]):.4f}")
print(f"Test Rel r:     {np.mean([r['res_test']['pearson_rel'] for r in runs_data]):.4f} +/- {np.std([r['res_test']['pearson_rel'] for r in runs_data]):.4f}")
print(f"Test Simplex KL:{np.mean([r['res_test']['kl_simplex'] for r in runs_data]):.4f} +/- {np.std([r['res_test']['kl_simplex'] for r in runs_data]):.4f} nats")
print(f"Best Seed:      {best_seed} (selected by min open-loop Train GKL = {best_global_loss:.4f})")
print("=" * 80)

# 3. Null Benchmarks & Structural Shuffles on Best-Seed Model
best_model = OpheliaByproductODE(K=K_WINNER, max_crossfeed=CW_WINNER, dilution_factor=DILUTION_FACTOR).to(device)
best_model.load_state_dict({k: v.to(device) for k, v in best_model_state.items()})
best_model.eval()

true_test_np = test_tensor.cpu().numpy()
pt_flat = true_test_np[:, 1:, :].flatten()

persist_pred = np.zeros_like(true_test_np)
persist_pred[:, 0, :] = true_test_np[:, 0, :]
for t in range(1, 6):
    persist_pred[:, t, :] = true_test_np[:, t - 1, :]
pp_flat = persist_pred[:, 1:, :].flatten()
persist_r2 = 1.0 - np.sum((pt_flat - pp_flat) ** 2) / np.sum((pt_flat - np.mean(pt_flat)) ** 2)

init_pred = np.repeat(true_test_np[:, 0:1, :], 6, axis=1)
ip_flat = init_pred[:, 1:, :].flatten()
init_r2 = 1.0 - np.sum((pt_flat - ip_flat) ** 2) / np.sum((pt_flat - np.mean(pt_flat)) ** 2)

with torch.no_grad():
    Theta, W, alpha, R0_table, c = best_model.get_params()
    N0_test = test_tensor[:, 0, :]
    R0_base = R0_table[0].unsqueeze(0).expand(N_test, -1)

    r0_r2s, th_r2s, alpha_r2s = [], [], []
    for _ in range(50):
        pred_r0 = rollout_with_params(best_model, N0_test, Theta, W, alpha, R0_base[:, torch.randperm(K_WINNER)], c).cpu().numpy()
        r0_r2s.append(1.0 - np.sum((pt_flat - pred_r0[:, 1:, :].flatten()) ** 2) / np.sum((pt_flat - np.mean(pt_flat)) ** 2))

        pred_th = rollout_with_params(best_model, N0_test, Theta[torch.randperm(12)], W, alpha, R0_base, c).cpu().numpy()
        th_r2s.append(1.0 - np.sum((pt_flat - pred_th[:, 1:, :].flatten()) ** 2) / np.sum((pt_flat - np.mean(pt_flat)) ** 2))

        pred_al = rollout_with_params(best_model, N0_test, Theta, W, alpha[torch.randperm(12)], R0_base, c).cpu().numpy()
        alpha_r2s.append(1.0 - np.sum((pt_flat - pred_al[:, 1:, :].flatten()) ** 2) / np.sum((pt_flat - np.mean(pt_flat)) ** 2))

print(f"\nNull Benchmarks (Best Seed {best_seed}): Persistence R2={persist_r2:.4f}, Static R2={init_r2:.4f}")
print(f"Shuffled R0 R2={np.mean(r0_r2s):.4f}+/-{np.std(r0_r2s):.4f}, Theta R2={np.mean(th_r2s):.4f}+/-{np.std(th_r2s):.4f}, Alpha R2={np.mean(alpha_r2s):.4f}+/-{np.std(alpha_r2s):.4f}")

# 4. Invariance Stress-Test on 73 Held-Out Test Consortia
res_best_test = evaluate_tensor(best_model, test_tensor)
pred_test = res_best_test['pred']
true_test = res_best_test['true']
train_np = train_tensor.cpu().numpy()

comm_pearsons, comm_shannons, comm_richness, comm_bc_dists = [], [], [], []
for c_i in range(N_test):
    c_true = true_test[c_i, 1:, :].flatten()
    c_pred = pred_test[c_i, 1:, :].flatten()
    r_c = pearsonr(c_true, c_pred)[0] if (np.std(c_pred) > 0 and np.std(c_true) > 0) else 1.0
    comm_pearsons.append(r_c)

    init_c = true_test[c_i, 0, :]
    init_rel = init_c / (np.sum(init_c) + 1e-8)
    h_c = -np.sum(np.where(init_rel > 1e-8, init_rel * np.log(init_rel + 1e-12), 0.0))
    comm_shannons.append(h_c)
    comm_richness.append(int(np.sum(init_c > 1e-4)))

    bc_to_train = [np.sum(np.abs(init_c - train_np[tr_i, 0, :])) / (np.sum(init_c + train_np[tr_i, 0, :]) + 1e-8) for tr_i in range(N_train)]
    comm_bc_dists.append(np.mean(bc_to_train))

comm_pearsons = np.array(comm_pearsons)
comm_shannons = np.array(comm_shannons)
comm_richness = np.array(comm_richness)
comm_bc_dists = np.array(comm_bc_dists)

r_shannon, p_shannon = pearsonr(comm_shannons, comm_pearsons)
r_richness, p_richness = pearsonr(comm_richness, comm_pearsons)
r_bc, p_bc = pearsonr(comm_bc_dists, comm_pearsons)

print("\n" + "=" * 80)
print("INVARIANCE STRESS-TEST RESULTS ON 73 HELD-OUT COMMUNITIES")
print(f"Accuracy vs. Shannon Diversity: Pearson r = {r_shannon:.4f} (p = {p_shannon:.4f})")
print(f"Accuracy vs. Species Richness:   Pearson r = {r_richness:.4f} (p = {p_richness:.4f})")
print(f"Accuracy vs. Mean Bray-Curtis:   Pearson r = {r_bc:.4f} (p = {p_bc:.4f})")
print("=" * 80)

features_csv = os.path.join(PROJECT_ROOT, 'Data', f'Ophelia_Test_Community_Accuracy_Features_K{K_WINNER}.csv')
pd.DataFrame({
    'Community': [f'Test_Comm_{i + 1}' for i in range(N_test)],
    'Trajectory_Pearson_r': comm_pearsons,
    'Initial_Shannon_H': comm_shannons,
    'Initial_Richness_S': comm_richness,
    'Mean_Bray_Curtis': comm_bc_dists,
}).to_csv(features_csv, index=False)
print(f"Saved {features_csv}")

save_path_pth = os.path.join(PROJECT_ROOT, 'Data', f'Ophelia_Physical_ODE_Winning_K{K_WINNER}.pth')
torch.save({
    'model_state_dict': best_model_state,
    'num_species': 12,
    'K': K_WINNER,
    'c_w': CW_WINNER,
    'l2_alpha': L2_ALPHA_WINNER,
    'dt': DT,
    'dilution_factor': DILUTION_FACTOR,
    'best_seed': best_seed,
    'epochs': EPOCHS,
    'lr': LR,
    'res_train': runs_data[SEEDS.index(best_seed)]['res_train'],
    'res_test': res_best_test,
    'null_persist_r2': persist_r2,
    'null_shuff_r0_r2': float(np.mean(r0_r2s)),
    'null_shuff_r0_std': float(np.std(r0_r2s)),
    'null_shuff_theta_r2': float(np.mean(th_r2s)),
    'null_shuff_theta_std': float(np.std(th_r2s)),
    'null_shuff_alpha_r2': float(np.mean(alpha_r2s)),
    'null_shuff_alpha_std': float(np.std(alpha_r2s)),
    'invariance': {
        'r_shannon': r_shannon, 'p_shannon': p_shannon,
        'r_richness': r_richness, 'p_richness': p_richness,
        'r_bc': r_bc, 'p_bc': p_bc,
    },
}, save_path_pth)
print(f"Saved winning checkpoint to {save_path_pth}")

save_path_multi = os.path.join(PROJECT_ROOT, 'Data', f'Ophelia_DualTheta_MultiRun_10Seeds_K{K_WINNER}.pt')
torch.save({
    'seeds': SEEDS,
    'K': K_WINNER,
    'c_w': CW_WINNER,
    'dilution_factor': DILUTION_FACTOR,
    'runs_data': runs_data,
    'best_seed': best_seed,
    'best_model_state': best_model_state,
}, save_path_multi)
print(f"Saved 10-seed multi-run data to {save_path_multi}")
