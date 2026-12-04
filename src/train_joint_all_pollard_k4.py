"""
Train the physical two-patch ModularCRM model jointly across ALL conditions
in Jin et al. (Pollard) dataset (No Carrier, Plain Agar, and Mucin Agar) using the
exact LOOCV-selected hyperparameter configuration:
  - K = 4, c_w = 0.85, learnable B0 (init = 2.0) & log_c (init = 0.0), reg_alpha = 2e-5 (no Theta/W L2)
  - dt = 0.01, lr = 0.015, epochs = 350, 5 seeds ([42, 101..104], min open-loop loss), tf_decay = 0.75

Physical sharing structure:
  - Identical basal resource vector R0_base across No Carrier and Plain Agar
  - Additive mucin resource vector R0_mucin = R0_base + delta_mucin for Mucin Agar
  - Shared strain-specific attachment/shedding rates (k_attach, k_detach) between Plain Agar and Mucin Agar
  - Shared consumption affinities Theta, cross-feeding W, and self-limitation alpha across ALL conditions

Exports:
  - Data/Joint_AllConditions_ModularCRM_K4.pt
  - Data/Pollard_Joint_AllConditions_Theta_K4.csv
  - Data/Pollard_Joint_AllConditions_FitSummary_K4.csv
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from thorough_loocv_fixed_b0 import ModularCRM, compute_kl

device = torch.device('cpu')


def compute_r2(true_vals, pred_vals):
    diff_sq = np.sum((true_vals - pred_vals) ** 2)
    tot_sq = np.sum((true_vals - np.mean(true_vals)) ** 2)
    return float(1.0 - diff_sq / tot_sq)


def kl_loss_mean(target, pred):
    ratio = torch.clamp(target, min=1e-12) / torch.clamp(pred, min=1e-9)
    return torch.sum(
        torch.where(target > 0, target * torch.log(ratio), torch.zeros_like(target)),
        dim=-1
    ).mean()


def eval_array_metrics(obs_np, pred_np, obs_t, pred_t):
    o = obs_np.flatten()
    p = pred_np.flatten()
    r2 = compute_r2(o, p)
    r_lin, p_lin = pearsonr(o, p)
    rho, p_spear = spearmanr(o, p)
    kl = compute_kl(obs_t, pred_t)
    return {
        'R2': float(r2),
        'Pearson_r': float(r_lin),
        'Pearson_p': float(p_lin),
        'Spearman_rho': float(rho),
        'KL_nats': float(kl),
    }


def main():
    print(f"Using compute device: {device}", flush=True)

    # 1. Load preprocessed vessel-averaged data (50 core strains)
    data_path = os.path.join(PROJECT_ROOT, 'Data', 'Pollard_Averaged_Vessel_Tensors.pt')
    data = torch.load(data_path, map_location=device, weights_only=False)

    no_c_tensor = data['no_c_tensor'].to(device)       # (3, 6, 50)
    plain_c_tensor = data['plain_c_tensor'].to(device) # (3, 6, 50)
    plain_s_tensor = data['plain_s_tensor'].to(device) # (3, 6, 50)
    mucin_c_tensor = data['mucin_c_tensor'].to(device) # (3, 6, 50)
    mucin_s_tensor = data['mucin_s_tensor'].to(device) # (3, 6, 50)
    strains = data['strains']
    N = len(strains)

    # Load P0 inoculum composition
    df_s2 = pd.read_csv(os.path.join(PROJECT_ROOT, 'Data', 'SupplementaryDataS2.csv'))
    sums = df_s2.groupby(['sampleType', 'passage', 'replicate'])['Read_Fraction'].sum()
    df_s2['Relative_Abundance'] = df_s2['Read_Fraction'] / 100.0 if sums.mean() > 50 else df_s2['Read_Fraction']
    inoc = (
        df_s2[df_s2['sampleType'] == 'inoculum']
        .pivot_table(index='replicate', columns='Strain_Name', values='Relative_Abundance', fill_value=0.0)
        .reindex(columns=strains, fill_value=0.0)
    )
    inoc_norm = inoc.div(inoc.sum(axis=1), axis=0)
    p0 = torch.tensor(inoc_norm.mean(axis=0).values, dtype=torch.float32, device=device).unsqueeze(0).expand(3, -1)

    # 2. Exact hyperparameters matching zero-shot LOOCV winner (dt=0.01)
    K = 4
    c_w = 0.85
    b0_val = 2.0
    reg_alpha = 2e-5
    epochs = 350
    lr = 0.015
    seeds = (42, 101, 102, 103, 104)

    best_overall_loss = float('inf')
    seed = None
    best_overall_weights = None

    for s in seeds:
        torch.manual_seed(s)
        np.random.seed(s)

        m_cand = ModularCRM(N=N, K=K, c_w=c_w, b0_val=b0_val).to(device)
        optimizer = torch.optim.Adam(m_cand.parameters(), lr=lr)

        best_loss = float('inf')
        best_weights = {k: v.cpu().clone() for k, v in m_cand.state_dict().items()}

        for epoch in range(1, epochs + 1):
            m_cand.train()
            optimizer.zero_grad()
            tf_ratio = max(0.0, 1.0 - (epoch / (epochs * 0.75)))

            # Regime 1: No Carrier (uses R0_base)
            p_no = m_cand.forward_no_carrier(p0, tf_target=no_c_tensor, tf_ratio=tf_ratio)
            loss_no = kl_loss_mean(no_c_tensor, p_no)

            # Regime 2: Plain Agar (uses identical R0_base + shared adhesion rates)
            p_pl_c, p_pl_s = m_cand.forward_carrier(
                p0, is_mucin=False, tf_targets=(plain_c_tensor, plain_s_tensor), tf_ratio=tf_ratio
            )
            loss_pl = kl_loss_mean(plain_c_tensor, p_pl_c) + kl_loss_mean(plain_s_tensor, p_pl_s)

            # Regime 3: Mucin Agar (uses R0_mucin + shared adhesion rates)
            p_mu_c, p_mu_s = m_cand.forward_carrier(
                p0, is_mucin=True, tf_targets=(mucin_c_tensor, mucin_s_tensor), tf_ratio=tf_ratio
            )
            loss_mu = kl_loss_mean(mucin_c_tensor, p_mu_c) + kl_loss_mean(mucin_s_tensor, p_mu_s)

            _, _, alpha, _, _, _, _ = m_cand.get_params()
            reg_loss = reg_alpha * torch.sum(alpha ** 2) if reg_alpha > 0.0 else 0.0
            loss = loss_no + loss_pl + loss_mu + reg_loss

            if not torch.isfinite(loss):
                break
            if tf_ratio == 0.0 and loss.item() < best_loss:
                best_loss = loss.item()
                best_weights = {k: v.cpu().clone() for k, v in m_cand.state_dict().items()}

            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_cand.parameters(), 5.0)
            optimizer.step()

        m_cand.load_state_dict({k: v.to(device) for k, v in best_weights.items()})
        with torch.no_grad():
            B0_val, c_val = m_cand.get_scales()
        print(
            f"Seed {s:3d} | Open-loop Joint Loss={best_loss:.4f} (B0={float(B0_val):.2f}, c={float(c_val):.3f})",
            flush=True,
        )
        if best_loss < best_overall_loss:
            best_overall_loss = best_loss
            seed = s
            best_overall_weights = best_weights

    model = ModularCRM(N=N, K=K, c_w=c_w, b0_val=b0_val).to(device)
    model.load_state_dict({k: v.to(device) for k, v in best_overall_weights.items()})
    with torch.no_grad():
        B0_fin, c_fin = model.get_scales()
    print(f"Selected Joint Winner Seed {seed} (loss={best_overall_loss:.4f}, B0={float(B0_fin):.2f}, c={float(c_fin):.3f})", flush=True)

    # 3. Open-loop (tf_ratio=0.0) Evaluation Across All Conditions
    model.eval()
    with torch.no_grad():
        pred_no = model.forward_no_carrier(p0, tf_ratio=0.0)
        pred_pl_c, pred_pl_s = model.forward_carrier(p0, is_mucin=False, tf_ratio=0.0)
        pred_mu_c, pred_mu_s = model.forward_carrier(p0, is_mucin=True, tf_ratio=0.0)
        Theta, W, alpha, k_attach, k_detach, R0_base, R0_mucin = model.get_params()

    metrics_rows = []
    specs = [
        ('No_Carrier_Supernatant', no_c_tensor, pred_no),
        ('Plain_Agar_Carrier', plain_c_tensor, pred_pl_c),
        ('Plain_Agar_Supernatant', plain_s_tensor, pred_pl_s),
        ('Mucin_Agar_Carrier', mucin_c_tensor, pred_mu_c),
        ('Mucin_Agar_Supernatant', mucin_s_tensor, pred_mu_s),
    ]
    for name, obs_t, pred_t in specs:
        m = eval_array_metrics(obs_t.cpu().numpy(), pred_t.cpu().numpy(), obs_t, pred_t)
        m['Subset'] = name
        metrics_rows.append(m)

    # Combined Plain, Combined Mucin, and Global All-5 subsets
    pl_obs = np.concatenate([plain_c_tensor.cpu().numpy(), plain_s_tensor.cpu().numpy()])
    pl_prd = np.concatenate([pred_pl_c.cpu().numpy(), pred_pl_s.cpu().numpy()])
    metrics_rows.append({
        'Subset': 'Plain_Agar_Combined',
        'R2': compute_r2(pl_obs.flatten(), pl_prd.flatten()),
        'Pearson_r': float(pearsonr(pl_obs.flatten(), pl_prd.flatten())[0]),
        'Pearson_p': float(pearsonr(pl_obs.flatten(), pl_prd.flatten())[1]),
        'Spearman_rho': float(spearmanr(pl_obs.flatten(), pl_prd.flatten())[0]),
        'KL_nats': 0.5 * (metrics_rows[1]['KL_nats'] + metrics_rows[2]['KL_nats']),
    })

    mu_obs = np.concatenate([mucin_c_tensor.cpu().numpy(), mucin_s_tensor.cpu().numpy()])
    mu_prd = np.concatenate([pred_mu_c.cpu().numpy(), pred_mu_s.cpu().numpy()])
    metrics_rows.append({
        'Subset': 'Mucin_Agar_Combined',
        'R2': compute_r2(mu_obs.flatten(), mu_prd.flatten()),
        'Pearson_r': float(pearsonr(mu_obs.flatten(), mu_prd.flatten())[0]),
        'Pearson_p': float(pearsonr(mu_obs.flatten(), mu_prd.flatten())[1]),
        'Spearman_rho': float(spearmanr(mu_obs.flatten(), mu_prd.flatten())[0]),
        'KL_nats': 0.5 * (metrics_rows[3]['KL_nats'] + metrics_rows[4]['KL_nats']),
    })

    all_obs = np.concatenate([no_c_tensor.cpu().numpy().flatten(), pl_obs.flatten(), mu_obs.flatten()])
    all_prd = np.concatenate([pred_no.cpu().numpy().flatten(), pl_prd.flatten(), mu_prd.flatten()])
    metrics_rows.append({
        'Subset': 'All_Conditions_Global',
        'R2': compute_r2(all_obs, all_prd),
        'Pearson_r': float(pearsonr(all_obs, all_prd)[0]),
        'Pearson_p': float(pearsonr(all_obs, all_prd)[1]),
        'Spearman_rho': float(spearmanr(all_obs, all_prd)[0]),
        'KL_nats': float(np.mean([r['KL_nats'] for r in metrics_rows[:5]])),
    })

    df_metrics = pd.DataFrame(metrics_rows)[['Subset', 'R2', 'Pearson_r', 'Spearman_rho', 'KL_nats', 'Pearson_p']]
    print("\n=== OPEN-LOOP ALL-CONDITION FIT SUMMARY ===", flush=True)
    print(df_metrics.to_string(index=False), flush=True)

    # 4. Save Checkpoint and Clean Parameter Exports for Michael Chung
    Theta_np = Theta.cpu().numpy()
    W_np = W.cpu().numpy()
    alpha_np = alpha.cpu().numpy()
    k_att_np = k_attach.cpu().numpy()
    k_shd_np = k_detach.cpu().numpy()
    r0_base_np = R0_base.cpu().numpy()
    r0_mucin_np = R0_mucin.cpu().numpy()

    ckpt_out = os.path.join(PROJECT_ROOT, 'Data', f'Joint_AllConditions_ModularCRM_K{K}.pt')
    torch.save({
        'state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
        'strains': strains,
        'Theta': torch.tensor(Theta_np),
        'W': torch.tensor(W_np),
        'alpha': torch.tensor(alpha_np),
        'k_attach': torch.tensor(k_att_np),
        'k_detach': torch.tensor(k_shd_np),
        'R0_base': torch.tensor(r0_base_np),
        'R0_mucin': torch.tensor(r0_mucin_np),
        'K': K,
        'c_w': c_w,
        'b0_val': b0_val,
        'B0_learned': float(B0_fin),
        'c_learned': float(c_fin),
        'reg_alpha': reg_alpha,
        'dt': 0.01,
        'epochs': epochs,
        'lr': lr,
        'seed': seed,
        'metrics': metrics_rows,
    }, ckpt_out)

    # Strain-level trait table
    theta_cols = {f'Theta_R{k+1}': Theta_np[:, k] for k in range(K)}
    df_theta = pd.DataFrame({
        'Strain_Index': np.arange(N),
        'Strain_Name': strains,
        **theta_cols,
        'Theta_L2_Norm': np.linalg.norm(Theta_np, axis=1),
        'Self_Limitation_alpha': alpha_np,
        'Attachment_Rate_k_attach': k_att_np,
        'Shedding_Rate_k_shed': k_shd_np,
        'Biofilm_Partition_Ratio_k_att_over_k_shed': k_att_np / np.maximum(k_shd_np, 1e-8),
        'Mean_Obs_NoCarrier': no_c_tensor.cpu().numpy().mean(axis=(0, 1)),
        'Mean_Obs_PlainCarrier': plain_c_tensor.cpu().numpy().mean(axis=(0, 1)),
        'Mean_Obs_PlainSupernatant': plain_s_tensor.cpu().numpy().mean(axis=(0, 1)),
        'Mean_Obs_MucinCarrier': mucin_c_tensor.cpu().numpy().mean(axis=(0, 1)),
        'Mean_Obs_MucinSupernatant': mucin_s_tensor.cpu().numpy().mean(axis=(0, 1)),
    })

    theta_csv = os.path.join(PROJECT_ROOT, 'Data', f'Pollard_Joint_AllConditions_Theta_K{K}.csv')
    df_theta.to_csv(theta_csv, index=False)

    fit_csv = os.path.join(PROJECT_ROOT, 'Data', f'Pollard_Joint_AllConditions_FitSummary_K{K}.csv')
    df_metrics.to_csv(fit_csv, index=False)

    print(f"\nR0_base (shared No Carrier & Plain Agar): {np.round(r0_base_np, 4)}")
    print(f"R0_mucin (Mucin Agar):                   {np.round(r0_mucin_np, 4)}")
    print(f"Cross-feeding W (row sums {np.round(W_np.sum(axis=1), 4)}):\n{np.round(W_np, 4)}")
    print(f"\nSaved exports:\n  - {ckpt_out}\n  - {theta_csv}\n  - {fit_csv}", flush=True)


if __name__ == '__main__':
    main()
