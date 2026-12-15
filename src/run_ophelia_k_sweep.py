"""Train 20-seed Venturelli (Ophelia) ensembles across K in {2..8} (c_w=0.80, l2=0.0, dt=0.01)
and save Data/Ophelia_K_Sweep_Test_Accuracy.csv (plotted alongside 5-fold CV KL in Supplementary Fig. 1).
"""
import os
import sys
import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat
from scipy.stats import spearmanr

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(REPO_ROOT, 'Data')
sys.path.insert(0, SRC_DIR)

import search_ophelia_heldout_kl as S

SEEDS = [42] + list(range(101, 120))
C_W, L2_ALPHA, LR, EPOCHS, DT, DILUTION_FACTOR = 0.80, 0.0, 0.020, 600, 0.01, 20.0


def main():
    dev = S.device
    train_np = loadmat(os.path.join(DATA_DIR, 'train_data.mat'))['train_data']
    test_np = loadmat(os.path.join(DATA_DIR, 'test_data.mat'))['test_data']
    train_t = torch.tensor(train_np, dtype=torch.float32, device=dev)
    test_t = torch.tensor(test_np, dtype=torch.float32, device=dev)

    Mt = test_np[:, 1:, :]
    pres = test_np[:, 0, :] > 0
    pres3 = np.repeat(pres[:, None, :], 5, axis=1)
    rel = lambda z: z / (z.sum(axis=-1, keepdims=True) + 1e-12)

    rows = []
    for K in range(2, 9):
        preds = []
        n_params = None
        for s in SEEDS:
            torch.manual_seed(s)
            np.random.seed(s)
            model = S.OpheliaByproductODE(K=K, max_crossfeed=C_W, dilution_factor=DILUTION_FACTOR).to(dev)
            if n_params is None:
                n_params = sum(p.numel() for p in model.parameters())
            opt = torch.optim.Adam(model.parameters(), lr=LR)
            best_loss = float('inf')
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            for ep in range(1, EPOCHS + 1):
                tf = max(0.0, 1.0 - ep / (EPOCHS * 0.75))
                opt.zero_grad()
                pred = model(train_t[:, 0, :], dt=DT, tf_targets=train_t, tf_ratio=tf)
                loss = S.compute_gkl_loss(pred, train_t, eps=1e-6)
                if L2_ALPHA > 0.0:
                    _, _, alpha_vec, _, _ = model.get_params()
                    loss = loss + L2_ALPHA * torch.sum(alpha_vec ** 2)
                if not torch.isfinite(loss):
                    break
                if tf == 0.0 and loss.item() < best_loss:
                    best_loss = float(loss.item())
                    best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
            model.eval()
            with torch.no_grad():
                preds.append(model(test_t[:, 0, :], dt=DT).cpu().numpy())

        ens = np.mean(preds, axis=0)
        Pt = ens[:, 1:, :]
        r_all = float(np.corrcoef(Pt.ravel(), Mt.ravel())[0, 1])
        r2_all = float(1.0 - np.sum((Mt - Pt) ** 2) / np.sum((Mt - Mt.mean()) ** 2))
        r_inoc = float(np.corrcoef(Pt[pres3], Mt[pres3])[0, 1])
        rho_inoc = float(spearmanr(Pt[pres3], Mt[pres3]).statistic)
        rm, rp = rel(Mt), rel(Pt)
        bc_mean = float(np.mean(1.0 - np.minimum(rm, rp).sum(axis=-1)))
        kl_simp = float(np.mean(np.sum(np.where(rm > 1e-8, rm * np.log(np.clip(rm, 1e-8, 1.0) / np.clip(rp, 1e-6, 1.0)), 0.0), axis=-1)))
        rows.append({
            'K': K,
            'n_params': n_params,
            'test_r_all': r_all,
            'test_R2_all': r2_all,
            'test_r_inoc': r_inoc,
            'test_rho_inoc': rho_inoc,
            'test_BC_mean': bc_mean,
            'test_KL_simplex': kl_simp,
        })
        print(f'K={K} ({n_params} params) | r_all={r_all:.4f} | BC={bc_mean:.4f} | KL={kl_simp:.4f}')

    out_csv = os.path.join(DATA_DIR, 'Ophelia_K_Sweep_Test_Accuracy.csv')
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f'Saved {out_csv}')


if __name__ == '__main__':
    main()
