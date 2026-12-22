import os
import sys
from concurrent.futures import ProcessPoolExecutor
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd

device = torch.device('cpu')
DT = 0.01

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
data_path = os.path.join(PROJECT_ROOT, 'Data', 'Pollard_Averaged_Vessel_Tensors.pt')
data = torch.load(data_path, map_location=device, weights_only=False)

no_c_tensor = data['no_c_tensor'].to(device)       # (3, 6, 50)
mucin_c_tensor = data['mucin_c_tensor'].to(device) # (3, 6, 50)
mucin_s_tensor = data['mucin_s_tensor'].to(device) # (3, 6, 50)
strains = data['strains']
N = 50

# Load inoculum P0
df = pd.read_csv(os.path.join(PROJECT_ROOT, 'Data', 'SupplementaryDataS2.csv'))
sums = df.groupby(['sampleType', 'passage', 'replicate'])['Read_Fraction'].sum()
df['Relative_Abundance'] = df['Read_Fraction'] / 100.0 if sums.mean() > 50 else df['Read_Fraction']
inoc = df[df['sampleType'] == 'inoculum'].pivot_table(index='replicate', columns='Strain_Name', values='Relative_Abundance', fill_value=0.0).reindex(columns=strains, fill_value=0.0)
inoc_norm = inoc.div(inoc.sum(axis=1), axis=0)
p0 = torch.tensor(inoc_norm.mean(axis=0).values, dtype=torch.float32, device=device).unsqueeze(0).expand(3, -1)

def compute_kl(t, p, eps=1e-12, clamp_min=1e-9):
    ratio = torch.clamp(t, min=eps) / torch.clamp(p, min=clamp_min)
    kl = torch.sum(torch.where(t > 0, t * torch.log(ratio), torch.zeros_like(t)), dim=-1)
    return kl.mean().item()

class ModularCRM(nn.Module):
    def __init__(self, N=50, K=3, c_w=0.50, b0_val=10.0, log_c_init=0.0):
        super().__init__()
        self.N, self.K = N, K
        self.c_w = c_w
        self.b0_init = float(b0_val)
        b0_raw_init = float(np.log(np.expm1(max(self.b0_init - 0.1, 1e-4)))) if self.b0_init < 15.0 else float(self.b0_init - 0.1)
        self.b0_raw = nn.Parameter(torch.tensor(b0_raw_init))
        self.log_c = nn.Parameter(torch.tensor(float(log_c_init)))

        self.theta_raw = nn.Parameter(torch.randn(N, K) * 0.1)
        self.w_raw = nn.Parameter(torch.randn(K, K) * 0.1)
        self.alpha_raw = nn.Parameter(torch.randn(N) * 0.1)
        self.m_raw = nn.Parameter(torch.randn(N) * 0.05 - 2.0)
        
        # Strain-specific attachment and detachment rates (50 each)
        self.k_attach_raw = nn.Parameter(torch.randn(N) * 0.1 - 1.0)
        self.k_detach_raw = nn.Parameter(torch.randn(N) * 0.1 - 1.0)
        
        self.a_base = nn.Parameter(torch.randn(K) * 0.5 + 2.0)
        self.a_delta = nn.Parameter(torch.randn(K) * 0.2 - 0.5)

    def get_scales(self):
        B0 = F.softplus(self.b0_raw) + 0.1
        c = torch.exp(self.log_c)
        return B0, c

    def get_params(self):
        Theta = F.softplus(self.theta_raw)
        alpha = F.softplus(self.alpha_raw)
        k_attach = F.softplus(self.k_attach_raw)
        k_detach = F.softplus(self.k_detach_raw)
        R0_base = F.softplus(self.a_base)
        R0_mucin = R0_base + F.softplus(self.a_delta)
        W_sp = F.softplus(self.w_raw) * (1.0 - torch.eye(self.K, device=device))
        scale = torch.clamp(self.c_w / torch.clamp(W_sp.sum(dim=-1, keepdim=True), min=1e-6), max=1.0)
        W = W_sp * scale
        return Theta, W, alpha, k_attach, k_detach, R0_base, R0_mucin

    def get_mort(self):
        return F.softplus(self.m_raw)

    def forward_carrier(self, p0_vec, is_mucin=True, tf_targets=None, tf_ratio=0.0, dt=DT):
        Theta, W, alpha, k_attach, k_detach, R0_base, R0_mucin = self.get_params()
        B0, c = self.get_scales()
        Th_t = Theta.t()
        R0_cond = R0_mucin if is_mucin else R0_base
        R0_batch = R0_cond.unsqueeze(0).expand(p0_vec.size(0), -1)

        preds_c, preds_s = [], []
        Nc_curr = torch.zeros_like(p0_vec)
        Ns_curr = p0_vec * B0
        n_steps = int(round(1.0 / dt))

        for p in range(6):
            if p == 0:
                Nc_0 = Nc_curr
                Ns_0 = Ns_curr
                R_0 = R0_batch
            else:
                if tf_ratio > 0.0 and tf_targets is not None:
                    target_c, _ = tf_targets
                    Nc_tf = tf_ratio * (target_c[:, p-1, :] * Nc_curr.sum(dim=-1, keepdim=True)) + (1.0 - tf_ratio) * Nc_curr
                else:
                    Nc_tf = Nc_curr
                # Strictly bead carryover only: 20% bead biomass, zero supernatant & zero residual resources
                Nc_0 = torch.clamp(0.20 * Nc_tf, min=0.0)
                Ns_0 = torch.zeros_like(Ns_curr)
                R_0 = R0_batch

            Nc, Ns, Rt = Nc_0, Ns_0, R_0
            mort = self.get_mort()
            for _ in range(n_steps):
                Ncc = torch.clamp(Nc, min=0.0)
                Nsc = torch.clamp(Ns, min=0.0)
                Rtc = torch.clamp(Rt, min=0.0)
                growth = torch.matmul(Rtc, Th_t) - mort
                dNc = Ncc * growth - alpha * (Ncc ** 2) - k_detach * Ncc + k_attach * Nsc
                dNs = Nsc * growth - alpha * (Nsc ** 2) + k_detach * Ncc - k_attach * Nsc
                flux = c * Rtc * torch.matmul(Ncc + Nsc, Theta)
                dRt = -flux + torch.matmul(flux, W)
                Nc = Nc + dt * dNc
                Ns = Ns + dt * dNs
                Rt = Rt + dt * dRt

            Nc_curr = torch.clamp(Nc, min=0.0)
            Ns_curr = torch.clamp(Ns, min=0.0)
            preds_c.append(Nc_curr / (Nc_curr.sum(dim=-1, keepdim=True) + 1e-8))
            preds_s.append(Ns_curr / (Ns_curr.sum(dim=-1, keepdim=True) + 1e-8))

        return torch.stack(preds_c, dim=1), torch.stack(preds_s, dim=1)

    def forward_no_carrier(self, p0_vec, tf_target=None, tf_ratio=0.0, dt=DT):
        Theta, W, alpha, k_attach, k_detach, R0_base, R0_mucin = self.get_params()
        B0, c = self.get_scales()
        Th_t = Theta.t()
        R0_batch = R0_base.unsqueeze(0).expand(p0_vec.size(0), -1)

        preds = []
        N_curr = p0_vec * B0
        Rt_curr = R0_batch
        eta = 1.0 / 15000.0
        n_steps = int(round(1.0 / dt))

        for p in range(6):
            if p == 0:
                N_0 = N_curr
                R_0 = R0_batch
            else:
                if tf_ratio > 0.0 and tf_target is not None:
                    N_tf = tf_ratio * (tf_target[:, p-1, :] * N_curr.sum(dim=-1, keepdim=True)) + (1.0 - tf_ratio) * N_curr
                else:
                    N_tf = N_curr
                N_0 = torch.clamp(eta * N_tf, min=0.0)
                R_0 = eta * Rt_curr + (1.0 - eta) * R0_batch

            Nt, Rt = N_0, R_0
            mort = self.get_mort()
            for _ in range(n_steps):
                Ntc = torch.clamp(Nt, min=0.0)
                Rtc = torch.clamp(Rt, min=0.0)
                dNt = Ntc * (torch.matmul(Rtc, Th_t) - mort) - alpha * (Ntc ** 2)
                flux = c * Rtc * torch.matmul(Ntc, Theta)
                dRt = -flux + torch.matmul(flux, W)
                Nt = Nt + dt * dNt
                Rt = Rt + dt * dRt

            N_curr = torch.clamp(Nt, min=0.0)
            Rt_curr = torch.clamp(Rt, min=0.0)
            preds.append(N_curr / (N_curr.sum(dim=-1, keepdim=True) + 1e-8))

        return torch.stack(preds, dim=1)

ModularCRM_FixedB0 = ModularCRM  # backwards-compatible alias

def evaluate_loocv_fold(args):
    cfg_idx, config, val_vessel, epochs, lr = args
    torch.set_num_threads(1)
    K = config['K']
    c_w = config['c_w']
    b0_val = config['b0_val']
    reg_alpha = config['reg_alpha']

    train_vessels = [v for v in range(3) if v != val_vessel]
    p0_train = p0[train_vessels]
    p0_val = p0[val_vessel:val_vessel+1]
    no_train = no_c_tensor[train_vessels]
    no_val = no_c_tensor[val_vessel:val_vessel+1]
    mu_c_train = mucin_c_tensor[train_vessels]
    mu_s_train = mucin_s_tensor[train_vessels]
    mu_c_val = mucin_c_tensor[val_vessel:val_vessel+1]
    mu_s_val = mucin_s_tensor[val_vessel:val_vessel+1]

    torch.manual_seed(42 + val_vessel)
    np.random.seed(42 + val_vessel)
    model = ModularCRM(N=50, K=K, c_w=c_w, b0_val=b0_val).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_loss = float('inf')
    best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        tf_ratio = max(0.0, 1.0 - (epoch / (epochs * 0.75)))

        p_no = model.forward_no_carrier(p0_train, tf_target=no_train, tf_ratio=tf_ratio)
        ratio_no = torch.clamp(no_train, min=1e-12) / torch.clamp(p_no, min=1e-9)
        loss = torch.sum(torch.where(no_train > 0, no_train * torch.log(ratio_no), torch.zeros_like(no_train)), dim=-1).mean()

        p_mu_c, p_mu_s = model.forward_carrier(p0_train, is_mucin=True, tf_targets=(mu_c_train, mu_s_train), tf_ratio=tf_ratio)
        ratio_mu_c = torch.clamp(mu_c_train, min=1e-12) / torch.clamp(p_mu_c, min=1e-9)
        ratio_mu_s = torch.clamp(mu_s_train, min=1e-12) / torch.clamp(p_mu_s, min=1e-9)
        loss += torch.sum(torch.where(mu_c_train > 0, mu_c_train * torch.log(ratio_mu_c), torch.zeros_like(mu_c_train)), dim=-1).mean() + \
                torch.sum(torch.where(mu_s_train > 0, mu_s_train * torch.log(ratio_mu_s), torch.zeros_like(mu_s_train)), dim=-1).mean()

        _, _, alpha, _, _, _, _ = model.get_params()
        if reg_alpha > 0.0:
            loss += reg_alpha * torch.sum(alpha ** 2)
        if not torch.isfinite(loss):
            break
        if tf_ratio == 0.0 and loss.item() < best_loss:
            best_loss = loss.item()
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

    model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})
    model.eval()
    with torch.no_grad():
        pred_no_val = model.forward_no_carrier(p0_val, tf_ratio=0.0)
        pred_mu_c_val, pred_mu_s_val = model.forward_carrier(p0_val, is_mucin=True, tf_ratio=0.0)
        kl_no = compute_kl(no_val, pred_no_val)
        kl_mu = 0.5 * (compute_kl(mu_c_val, pred_mu_c_val) + compute_kl(mu_s_val, pred_mu_s_val))

    return cfg_idx, val_vessel, 0.5 * (kl_no + kl_mu), kl_no, kl_mu


def evaluate_loocv(config, epochs=250, lr=0.015):
    val_kls, val_kls_no, val_kls_mu = [], [], []
    for val_vessel in range(3):
        _, _, kl_comb, kl_no, kl_mu = evaluate_loocv_fold((0, config, val_vessel, epochs, lr))
        val_kls.append(kl_comb)
        val_kls_no.append(kl_no)
        val_kls_mu.append(kl_mu)
    K = config['K']
    return {
        'K': K,
        'c_w': config['c_w'],
        'b0_val': config['b0_val'],
        'reg_alpha': config['reg_alpha'],
        'params': 50*K + K*K + 50 + 50 + 50 + 2*K + 2,
        'mean_val_kl': float(np.mean(val_kls)),
        'std_val_kl': float(np.std(val_kls)),
        'val_kl_no': float(np.mean(val_kls_no)),
        'val_kl_mu': float(np.mean(val_kls_mu))
    }

if __name__ == '__main__':
    grid = [
        # --- Axis 1: Model Order K Sweep (b0_init=5.0, c_w=0.50, reg_alpha=0.0) ---
        {'K': 3, 'c_w': 0.50, 'b0_val': 5.0, 'reg_alpha': 0.0000},
        {'K': 4, 'c_w': 0.50, 'b0_val': 5.0, 'reg_alpha': 0.0000},
        {'K': 5, 'c_w': 0.50, 'b0_val': 5.0, 'reg_alpha': 0.0000},
        {'K': 6, 'c_w': 0.50, 'b0_val': 5.0, 'reg_alpha': 0.0000},
        {'K': 7, 'c_w': 0.50, 'b0_val': 5.0, 'reg_alpha': 0.0000},

        # --- Axis 2: Cross-Feeding Budget c_w Sweep on K=4 and K=5 (b0_init=5.0) ---
        {'K': 4, 'c_w': 0.25, 'b0_val': 5.0, 'reg_alpha': 0.0000},
        {'K': 4, 'c_w': 0.75, 'b0_val': 5.0, 'reg_alpha': 0.0000},
        {'K': 4, 'c_w': 0.85, 'b0_val': 5.0, 'reg_alpha': 0.0000},
        {'K': 5, 'c_w': 0.25, 'b0_val': 5.0, 'reg_alpha': 0.0000},
        {'K': 5, 'c_w': 0.75, 'b0_val': 5.0, 'reg_alpha': 0.0000},
        {'K': 5, 'c_w': 0.85, 'b0_val': 5.0, 'reg_alpha': 0.0000},
        {'K': 5, 'c_w': 0.90, 'b0_val': 5.0, 'reg_alpha': 0.0000},

        # --- Axis 3: Inoculum Biomass Init b0_init Sweep on K=4 and K=5 ---
        {'K': 4, 'c_w': 0.75, 'b0_val': 2.0,  'reg_alpha': 0.0000},
        {'K': 4, 'c_w': 0.85, 'b0_val': 2.0,  'reg_alpha': 0.0000},
        {'K': 4, 'c_w': 0.85, 'b0_val': 10.0, 'reg_alpha': 0.0000},
        {'K': 5, 'c_w': 0.50, 'b0_val': 2.0,  'reg_alpha': 0.0000},
        {'K': 5, 'c_w': 0.85, 'b0_val': 2.0,  'reg_alpha': 0.0000},
        {'K': 5, 'c_w': 0.50, 'b0_val': 15.0, 'reg_alpha': 0.0000},

        # --- Axis 4: Self-Inhibition Regularization reg_alpha Sweep (sum over alpha^2) ---
        {'K': 4, 'c_w': 0.85, 'b0_val': 2.0, 'reg_alpha': 0.00002},
        {'K': 4, 'c_w': 0.85, 'b0_val': 2.0, 'reg_alpha': 0.00020},
        {'K': 4, 'c_w': 0.85, 'b0_val': 2.0, 'reg_alpha': 0.00100},
    ]

    print("\n" + "="*110, flush=True)
    print("THOROUGH LOOCV SEARCH: LEARNABLE B0 (b0_init) & LEARNABLE log_c (dt=0.01, NO Theta/W L2)", flush=True)
    print("Goal: Minimum LOOCV KL on No Carrier + Mucin Agar with unified Euler dt=0.01", flush=True)
    print("="*110, flush=True)
    print(f"{'Idx':>3} | {'K':>2} | {'c_w':>4} | {'b0':>4} | {'reg_a':>8} | {'Params':>6} | {'LOOCV Comb KL':>14} | {'Std':>6} | {'Val NoCar':>10} | {'Val Mucin':>10}", flush=True)
    print("-"*110, flush=True)

    csv_path = os.path.join(PROJECT_ROOT, 'Data', 'LOOCV_StrainSpecific_FixedB0_Search.csv')
    fold_jobs = [(i, cfg, v, 250, 0.015) for i, cfg in enumerate(grid) for v in range(3)]
    with ProcessPoolExecutor(max_workers=min(len(fold_jobs), os.cpu_count() or 4, 18)) as ex:
        fold_out = list(ex.map(evaluate_loocv_fold, fold_jobs))
    results = []
    for i, cfg in enumerate(grid):
        f_i = [x for x in fold_out if x[0] == i]
        K = cfg['K']
        results.append({
            'K': K,
            'c_w': cfg['c_w'],
            'b0_val': cfg['b0_val'],
            'reg_alpha': cfg['reg_alpha'],
            'params': 50*K + K*K + 50 + 50 + 50 + 2*K + 2,
            'mean_val_kl': float(np.mean([x[2] for x in f_i])),
            'std_val_kl': float(np.std([x[2] for x in f_i])),
            'val_kl_no': float(np.mean([x[3] for x in f_i])),
            'val_kl_mu': float(np.mean([x[4] for x in f_i])),
        })
    for idx, res in enumerate(results, 1):
        print(f"{idx:3d} | {res['K']:2d} | {res['c_w']:4.2f} | {res['b0_val']:4.1f} | {res['reg_alpha']:8.5f} | {res['params']:6d} | {res['mean_val_kl']:14.4f} | {res['std_val_kl']:6.4f} | {res['val_kl_no']:10.4f} | {res['val_kl_mu']:10.4f}", flush=True)
    df_res = pd.DataFrame(results)
    df_res.to_csv(csv_path, index=False)

    print("="*110, flush=True)
    best_idx = df_res['mean_val_kl'].idxmin()
    best_row = df_res.loc[best_idx]
    print(f"\nOVERALL WINNING CONFIGURATION (COARSE SWEEP):", flush=True)
    print(f"K = {int(best_row['K'])}, c_w = {best_row['c_w']:.2f}, b0 = {best_row['b0_val']:.2f}, reg_alpha = {best_row['reg_alpha']:.5f}", flush=True)
    print(f"Validation KL = {best_row['mean_val_kl']:.4f} +/- {best_row['std_val_kl']:.4f} nats (NoCar: {best_row['val_kl_no']:.4f}, Mucin: {best_row['val_kl_mu']:.4f})", flush=True)
    print(f"Full results saved to {csv_path}", flush=True)
