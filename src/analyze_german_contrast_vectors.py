"""
Analyze Livestock Rumen Microbiome (Plata et al.) via the Unified Byproduct
Cross-Feeding Consumer-Resource Neural ODE (diag(W) = 0, c_w = 0.80, D = 500, eps_seed = 1e-6, dt = 0.01).

Trains strictly across the 6 Cow OSU conditions using CV-selected hyperparameters
(K = 3, c_w = 0.80, lr = 0.015, l2_alpha = 0.0, b0_init = 5.0, eps_seed = 1e-6 on unfloored normalized targets,
350 epochs with scheduled teacher forcing annealing beta_tf: 1.0 -> 0.0 over the first 75% of epochs).
Evaluates 5 initializations [42, 101, 102, 103, 104], saving both the 5-seed ensemble predictions
and the winning minimum-OSU-loss checkpoint (zero Cow BRRS exposure).

Saves frozen parameters to Data/German_champion_model_params.pt and exports 5-bar / main
contrast projections to Data/German_Contrast_Vector_Strain_Affinities.csv.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.stats import pearsonr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
PAPER_FIG_DIR = os.path.join(PROJECT_ROOT, 'Paper', 'figures')
os.makedirs(PAPER_FIG_DIR, exist_ok=True)

device = torch.device('cpu')
print(f"Executing Unified Contrast Vector Analysis on: {device}", flush=True)

# 1. Load Data
data_path = os.path.join(PROJECT_ROOT, 'Data', 'German_processed_data.pt')
raw_data = torch.load(data_path, map_location=device, weights_only=False)
raw_strains = raw_data['strains']
raw_traj = torch.stack(list(raw_data['trajectories'].values()), dim=0)

peaks = raw_traj.amax(dim=(0, 1))
mask_1pct = peaks >= 0.01
strains_91 = [raw_strains[i] for i in range(len(raw_strains)) if mask_1pct[i]]
data_91 = raw_traj[:, :, mask_1pct]

shared_mask = (data_91[:6].sum(dim=(0, 1)) > 0) & (data_91[6:].sum(dim=(0, 1)) > 0)
strains_81 = [strains_91[i] for i in range(len(strains_91)) if shared_mask[i]]

raw_81 = data_91[:, :, shared_mask].to(device)
rel_81 = raw_81 / raw_81.sum(dim=-1, keepdim=True)
osu_t1_mask = (rel_81[6:, 0, :] > 0).any(dim=0)
strains_81 = [strains_81[i] for i in range(len(strains_81)) if osu_t1_mask[i]]
raw_74 = raw_81[:, :, osu_t1_mask]
floored_data = raw_74 / raw_74.sum(dim=-1, keepdim=True)

N, K = len(strains_81), 3
C_W = 0.80
DILUTION_FACTOR = 500.0
EPS_SEED = 1e-6
DT = 0.01
LR = 0.015
L2_ALPHA = 0.0
B0_INIT = 5.0
EPOCHS = 350
SEEDS = [42, 101, 102, 103, 104]
cond_env_ids = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5], dtype=torch.long, device=device)


class UnifiedRumenByproductODE(nn.Module):
    def __init__(self, N, K, max_crossfeed=0.20, dilution_factor=200.0, b0_init=5.0):
        super().__init__()
        self.N, self.K = N, K
        self.max_crossfeed = max_crossfeed
        self.dilution_factor = float(dilution_factor)
        self.a = nn.Parameter(torch.randn(6, K) * 0.5 + 2.0)
        self.theta_raw = nn.Parameter(torch.randn(N, K) * 0.1)
        self.w_raw = nn.Parameter(torch.randn(K, K) * 0.1 - 2.0)
        self.alpha_raw = nn.Parameter(torch.randn(N) * 0.05 - 1.0)
        b0_raw_v = float(np.log(np.expm1(max(b0_init - 0.1, 1e-4))))
        self.b0_raw = nn.Parameter(torch.tensor(b0_raw_v))
        self.log_c = nn.Parameter(torch.tensor(0.0))

    def get_params(self):
        Theta = F.softplus(self.theta_raw)
        W_sp = F.softplus(self.w_raw) * (1.0 - torch.eye(self.K, device=self.w_raw.device))
        row_sums = W_sp.sum(dim=-1, keepdim=True)
        W = W_sp * torch.clamp(self.max_crossfeed / torch.clamp(row_sums, min=1e-6), max=1.0)
        alpha = F.softplus(self.alpha_raw)
        R0 = F.softplus(self.a)
        B0 = F.softplus(self.b0_raw) + 0.1
        c = torch.exp(self.log_c)
        return Theta, W, alpha, R0, B0, c

    @staticmethod
    def euler_passage(N_start, R_start, Theta, W, alpha, c, dt=0.05):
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


def evaluate_split(model, idxs):
    Theta, W, alpha, R0_table, B0, c = model.get_params()
    d = floored_data[idxs]
    envs = cond_env_ids[idxs]
    inv_D = 1.0 / model.dilution_factor
    fresh_frac = (model.dilution_factor - 1.0) / model.dilution_factor
    N_curr = d[:, 0, :] * B0
    R0 = R0_table[envs]
    R_prev = R0
    preds = []
    kl_sum = 0.0
    for p in range(1, 6):
        R_in = (R_prev * inv_D + fresh_frac * R0) if p > 1 else R0
        N0 = torch.clamp(N_curr * inv_D, min=0.0) + EPS_SEED * (B0 * inv_D)
        N_fin, R_prev = model.euler_passage(N0, R_in, Theta, W, alpha, c, dt=DT)
        xp = N_fin / (N_fin.sum(dim=-1, keepdim=True) + 1e-12)
        preds.append(xp)
        tgt = d[:, p, :]
        kl_sum += float((tgt * torch.log((tgt + 1e-6) / (xp + 1e-6))).sum(dim=-1).mean().item())
        N_curr = N_fin
    pr = torch.stack(preds, dim=1).numpy()
    tr = d[:, 1:, :].numpy()
    return pr, kl_sum / 5.0, float(pearsonr(tr.flatten(), pr.flatten())[0])


# Train 5-seed ensemble strictly on Cow OSU
train_indices = [6, 7, 8, 9, 10, 11]
train_data = floored_data[train_indices]
train_seed = train_data[:, 0, :]
train_envs = cond_env_ids[train_indices]
inv_D = 1.0 / DILUTION_FACTOR
fresh_frac = (DILUTION_FACTOR - 1.0) / DILUTION_FACTOR

best_overall_loss = float('inf')
best_overall_seed = None
best_overall_weights = None
all_seed_preds = []

for s in SEEDS:
    torch.manual_seed(s)
    np.random.seed(s)
    m = UnifiedRumenByproductODE(N, K, max_crossfeed=C_W, dilution_factor=DILUTION_FACTOR, b0_init=B0_INIT).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=LR)

    best_loss = float('inf')
    best_weights = {k: v.cpu().clone() for k, v in m.state_dict().items()}

    for ep in range(1, EPOCHS + 1):
        opt.zero_grad()
        Theta, W, alpha, R0_table, B0, c = m.get_params()
        N_curr = train_seed * B0
        R0 = R0_table[train_envs]
        R_prev = R0
        loss = 0.0
        tf_ratio = max(0.0, 1.0 - (ep / (EPOCHS * 0.75)))

        for p in range(1, 6):
            N0 = torch.clamp(N_curr * inv_D, min=0.0) + EPS_SEED * (B0 * inv_D)
            R_in = (R_prev * inv_D + fresh_frac * R0) if p > 1 else R0
            N_final, R_prev = m.euler_passage(N0, R_in, Theta, W, alpha, c, dt=DT)
            tot_bio = N_final.sum(dim=-1, keepdim=True) + 1e-12
            x_pred = N_final / tot_bio
            target = train_data[:, p, :]
            loss = loss + (target * torch.log((target + 1e-6) / (x_pred + 1e-6))).sum(dim=-1).mean()
            N_curr = (tf_ratio * target + (1.0 - tf_ratio) * x_pred) * tot_bio if tf_ratio > 0 else N_final

        loss = loss + L2_ALPHA * torch.sum(alpha ** 2)
        if not torch.isfinite(loss):
            break
        if tf_ratio == 0.0 and loss.item() < best_loss:
            best_loss = loss.item()
            best_weights = {k: v.cpu().clone() for k, v in m.state_dict().items()}
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
        opt.step()

    m.load_state_dict({k: v.to(device) for k, v in best_weights.items()})
    m.eval()
    with torch.no_grad():
        op, kl_osu, r_osu = evaluate_split(m, train_indices)
        pr_full, _, _ = evaluate_split(m, list(range(12)))
    all_seed_preds.append(pr_full)
    print(f"Seed {s:3d} | Open-loop OSU Loss={best_loss:.5f}, KL={kl_osu:.4f}, OSU r={r_osu:.4f}", flush=True)
    if best_loss < best_overall_loss:
        best_overall_loss = best_loss
        best_overall_seed = s
        best_overall_weights = best_weights

ens_preds = np.mean(all_seed_preds, axis=0)
ens_preds = ens_preds / (ens_preds.sum(axis=-1, keepdims=True) + 1e-12)

model = UnifiedRumenByproductODE(N, K, max_crossfeed=C_W, dilution_factor=DILUTION_FACTOR, b0_init=B0_INIT).to(device)
model.load_state_dict({k: v.to(device) for k, v in best_overall_weights.items()})
model.eval()

with torch.no_grad():
    Theta, W, alpha, R0_table, B0, c = model.get_params()
    op, kl_osu, r_osu = evaluate_split(model, train_indices)
    vp, kl_30b, r_30b = evaluate_split(model, [1, 3, 5])
    tp, kl_5b, r_5b = evaluate_split(model, [0, 2, 4])
    ap, kl_brrs, r_brrs = evaluate_split(model, [0, 1, 2, 3, 4, 5])

theta_np = Theta.detach().cpu().numpy()
r0_np = R0_table.detach().cpu().numpy()
b0_val = float(B0.item())
c_val = float(c.item())

def _ens_eval(idxs):
    tr = floored_data[idxs, 1:, :].numpy()
    pr = ens_preds[idxs]
    r = float(pearsonr(tr.flatten(), pr.flatten())[0])
    kl = float(np.mean(np.sum(tr * np.log((tr + 1e-6) / (pr + 1e-6)), axis=-1)))
    bc = float(0.5 * np.mean(np.sum(np.abs(tr - pr), axis=-1)))
    return pr, kl, r, bc

_, kl_osu_e, r_osu_e, _ = _ens_eval(train_indices)
_, kl_30b_e, r_30b_e, bc_30b_e = _ens_eval([1, 3, 5])
_, kl_5b_e, r_5b_e, bc_5b_e = _ens_eval([0, 2, 4])
_, kl_brrs_e, r_brrs_e, bc_brrs_e = _ens_eval([0, 1, 2, 3, 4, 5])

print(f"\nWinning Seed: {best_overall_seed} (selected by min open-loop OSU loss = {best_overall_loss:.5f})")
print(f"Learned B0 = {b0_val:.4f}, c = {c_val:.4f}")
print(f"[Best Seed {best_overall_seed}] OSU r={r_osu:.4f} (KL={kl_osu:.4f}) | BRRS 30b r={r_30b:.4f} (KL={kl_30b:.4f}) | BRRS 5b r={r_5b:.4f} | BRRS All r={r_brrs:.4f} (KL={kl_brrs:.4f})")
print(f"[5-Seed Ens ] OSU r={r_osu_e:.4f} (KL={kl_osu_e:.4f}) | BRRS 30b r={r_30b_e:.4f} (KL={kl_30b_e:.4f}, BC={bc_30b_e:.4f}) | BRRS 5b r={r_5b_e:.4f} (KL={kl_5b_e:.4f}, BC={bc_5b_e:.4f}) | BRRS All r={r_brrs_e:.4f} (KL={kl_brrs_e:.4f}, BC={bc_brrs_e:.4f})")
print(f"Methanomicrobium T6 [%] BestSeed: OSU(+MeOH={op[2,-1,0]*100:.2f}%, +TMA={op[4,-1,0]*100:.2f}%) | BRRS(+MeOH={ap[2,-1,0]*100:.2f}%, +TMA={ap[4,-1,0]*100:.2f}%)")
print(f"Methanomicrobium T6 [%] 5-SeedEns: OSU(+MeOH={ens_preds[8,-1,0]*100:.2f}%, +TMA={ens_preds[10,-1,0]*100:.2f}%) | BRRS(+MeOH={ens_preds[2,-1,0]*100:.2f}%, +TMA={ens_preds[4,-1,0]*100:.2f}%)")

# Save frozen champion checkpoint
ckpt_path = os.path.join(PROJECT_ROOT, 'Data', 'German_champion_model_params.pt')
torch.save({
    'Theta': Theta.detach().cpu(),
    'W': W.detach().cpu(),
    'alpha': alpha.detach().cpu(),
    'R0_table': R0_table.detach().cpu(),
    'B0': B0.detach().cpu(),
    'c': c.detach().cpu(),
    'dilution_factor': DILUTION_FACTOR,
    'eps_seed': EPS_SEED,
    'c_w': C_W,
    'l2_alpha': L2_ALPHA,
    'dt': DT,
    'best_seed': best_overall_seed,
    'ensemble_preds': torch.tensor(ens_preds, dtype=torch.float32),
    'strains_81': strains_81,
}, ckpt_path)
print(f"Saved champion checkpoint to: {ckpt_path}")

# 2. Extract Conditions and Compute Contrast Vectors (5-bar & main factorial)
r_noadd_5b, r_noadd_30b = r0_np[0], r0_np[1]
r_meoh_5b, r_meoh_30b = r0_np[2], r0_np[3]
r_tma_5b, r_tma_30b = r0_np[4], r0_np[5]

delta_meoh_5b = r_meoh_5b - r_noadd_5b
delta_tma_5b = r_tma_5b - r_noadd_5b
v_meoh_5b = delta_meoh_5b / np.linalg.norm(delta_meoh_5b)
v_tma_5b = delta_tma_5b / np.linalg.norm(delta_tma_5b)
cos_5b = float(np.dot(v_meoh_5b, v_tma_5b))
angle_5b = float(np.degrees(np.arccos(np.clip(cos_5b, -1.0, 1.0))))

delta_meoh_main = 0.5 * ((r_meoh_5b - r_noadd_5b) + (r_meoh_30b - r_noadd_30b))
delta_tma_main = 0.5 * ((r_tma_5b - r_noadd_5b) + (r_tma_30b - r_noadd_30b))
delta_press_main = (1.0 / 3.0) * ((r_noadd_30b - r_noadd_5b) + (r_meoh_30b - r_meoh_5b) + (r_tma_30b - r_tma_5b))

v_meoh = delta_meoh_main / np.linalg.norm(delta_meoh_main)
v_tma = delta_tma_main / np.linalg.norm(delta_tma_main)
v_press = delta_press_main / np.linalg.norm(delta_press_main)

proj_meoh_5b = np.dot(theta_np, v_meoh_5b)
proj_tma_5b = np.dot(theta_np, v_tma_5b)
diff_proj_5b = proj_meoh_5b - proj_tma_5b

u_h2co2 = r_noadd_5b / np.linalg.norm(r_noadd_5b)
proj_h2co2_5b = np.dot(theta_np, u_h2co2)
trade_r, trade_p = pearsonr(proj_meoh_5b, proj_tma_5b)

print(f"\n5-bar Delta_MeOH = {np.round(delta_meoh_5b, 4)}, Delta_TMA = {np.round(delta_tma_5b, 4)}")
print(f"5-bar Subspace Angle: {angle_5b:.2f} deg (cos={cos_5b:+.4f})")
print(f"5-bar MeOH vs TMA Trade-off: r={trade_r:.4f} (p={trade_p:.2e})")
print(f"Methanomicrobium sp.: H2:CO2={proj_h2co2_5b[0]:.4f} (rank {(proj_h2co2_5b > proj_h2co2_5b[0]).sum() + 1}/{N}), MeOH={proj_meoh_5b[0]:.4f}, TMA={proj_tma_5b[0]:.4f}")

# Save CSV with 5-bar columns expected by downstream Fig S2 script
df_strains = pd.DataFrame({
    'Strain_Index': np.arange(N),
    'Strain_Name': strains_81,
    'Raw_Theta_R0': theta_np[:, 0],
    'Raw_Theta_R1': theta_np[:, 1],
    'Raw_Theta_R2': theta_np[:, 2],
    'Projected_Affinity_MeOH_5b': proj_meoh_5b,
    'Projected_Affinity_TMA_5b': proj_tma_5b,
    'Chemical_Preference_MeOH_minus_TMA_5b': diff_proj_5b,
    'Self_Limitation_Alpha': alpha.detach().cpu().numpy(),
})
out_csv = os.path.join(PROJECT_ROOT, 'Data', 'German_Contrast_Vector_Strain_Affinities.csv')
df_strains.to_csv(out_csv, index=False)
print(f"Saved strain contrast projections to: {out_csv}", flush=True)
