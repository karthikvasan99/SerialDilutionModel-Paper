"""Train the locked 20-seed K=8 Venturelli (Ophelia) ensemble at dt=0.01 and save Data/Ophelia_DualTheta_MultiRun_20Seeds_K8.pt."""
import os
import sys
import numpy as np
import torch
from scipy.io import loadmat

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(REPO_ROOT, 'Data')
sys.path.insert(0, SRC_DIR)

import search_ophelia_heldout_kl as S

SEEDS = [42] + list(range(101, 120))
K, C_W, L2_ALPHA, LR, EPOCHS, DT, DILUTION_FACTOR = 8, 0.80, 0.0, 0.020, 600, 0.01, 20.0


def main():
    dev = S.device
    train_mat = loadmat(os.path.join(DATA_DIR, 'train_data.mat'))['train_data']
    test_mat = loadmat(os.path.join(DATA_DIR, 'test_data.mat'))['test_data']
    train_t = torch.tensor(train_mat, dtype=torch.float32, device=dev)
    test_t = torch.tensor(test_mat, dtype=torch.float32, device=dev)

    seed_losses, seed_states, seed_test_preds = {}, {}, {}
    for s in SEEDS:
        torch.manual_seed(s)
        np.random.seed(s)
        model = S.OpheliaByproductODE(K=K, max_crossfeed=C_W, dilution_factor=DILUTION_FACTOR).to(dev)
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
            pred_test = model(test_t[:, 0, :], dt=DT).cpu()

        seed_losses[s] = best_loss
        seed_states[s] = best_sd
        seed_test_preds[s] = pred_test
        print(f'Seed {s:3d} | min open-loop GKL = {best_loss:.6f}')

    best_seed = min(SEEDS, key=lambda x: seed_losses[x])
    ens_test = torch.stack([seed_test_preds[s] for s in SEEDS], dim=0).mean(dim=0)
    out_path = os.path.join(DATA_DIR, 'Ophelia_DualTheta_MultiRun_20Seeds_K8.pt')
    torch.save({
        'seeds': SEEDS,
        'best_seed': best_seed,
        'K': K,
        'c_w': C_W,
        'l2_alpha': L2_ALPHA,
        'dt': DT,
        'dilution_factor': DILUTION_FACTOR,
        'seed_losses': seed_losses,
        'seed_states': seed_states,
        'seed_test_preds': seed_test_preds,
        'ensemble_test_preds': ens_test,
    }, out_path)
    print(f'Saved {out_path} (best_seed={best_seed})')


if __name__ == '__main__':
    main()
