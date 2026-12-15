"""Train the locked 20-seed K=4 Pollard (Jin et al.) ensemble at dt=0.01 and save Data/Pollard_LOOCV_20Seeds_K4.pt."""
import os
import sys
import numpy as np
import torch

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(REPO_ROOT, 'Data')
sys.path.insert(0, SRC_DIR)

import thorough_loocv_fixed_b0 as M

SEEDS = [42] + list(range(101, 120))
K, C_W, B0_VAL, REG_ALPHA, LR, EPOCHS, DT = 4, 0.85, 2.0, 2e-5, 0.015, 350, 0.01


def _kl(tgt, pred):
    ratio = torch.clamp(tgt, min=1e-12) / torch.clamp(pred, min=1e-9)
    return torch.sum(torch.where(tgt > 0, tgt * torch.log(ratio), torch.zeros_like(tgt)), dim=-1).mean()


def main():
    dev = M.device
    p0 = M.p0.to(dev)
    no_t = M.no_c_tensor.to(dev)
    mc_t = M.mucin_c_tensor.to(dev)
    ms_t = M.mucin_s_tensor.to(dev)

    seed_losses, seed_states = {}, {}
    seed_pc, seed_ps, seed_mc, seed_ms = {}, {}, {}, {}

    for s in SEEDS:
        torch.manual_seed(s)
        np.random.seed(s)
        model = M.ModularCRM(N=50, K=K, c_w=C_W, b0_val=B0_VAL).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        best_loss = float('inf')
        best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        for ep in range(1, EPOCHS + 1):
            model.train()
            opt.zero_grad()
            tf = max(0.0, 1.0 - ep / (EPOCHS * 0.75))
            p_no = model.forward_no_carrier(p0, tf_target=no_t, tf_ratio=tf, dt=DT)
            p_mc, p_ms = model.forward_carrier(p0, is_mucin=True, tf_targets=(mc_t, ms_t), tf_ratio=tf, dt=DT)
            _, _, alpha, _, _, _, _ = model.get_params()
            loss = _kl(no_t, p_no) + _kl(mc_t, p_mc) + _kl(ms_t, p_ms) + REG_ALPHA * torch.sum(alpha ** 2)
            if not torch.isfinite(loss):
                break
            if tf == 0.0 and loss.item() < best_loss:
                best_loss = float(loss.item())
                best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
        model.eval()
        with torch.no_grad():
            pc, ps = model.forward_carrier(p0, is_mucin=False, tf_ratio=0.0, dt=DT)
            mc, ms = model.forward_carrier(p0, is_mucin=True, tf_ratio=0.0, dt=DT)

        seed_losses[s] = best_loss
        seed_states[s] = best_sd
        seed_pc[s], seed_ps[s] = pc.cpu(), ps.cpu()
        seed_mc[s], seed_ms[s] = mc.cpu(), ms.cpu()
        print(f'Seed {s:3d} | min open-loop train KL = {best_loss:.6f}')

    best_seed = min(SEEDS, key=lambda x: seed_losses[x])
    out_path = os.path.join(DATA_DIR, 'Pollard_LOOCV_20Seeds_K4.pt')
    torch.save({
        'seeds': SEEDS,
        'best_seed': best_seed,
        'K': K,
        'c_w': C_W,
        'b0_val': B0_VAL,
        'reg_alpha': REG_ALPHA,
        'dt': DT,
        'seed_losses': seed_losses,
        'seed_states': seed_states,
        'seed_plain_c': seed_pc,
        'seed_plain_s': seed_ps,
        'seed_mucin_c': seed_mc,
        'seed_mucin_s': seed_ms,
        'ensemble_plain_c': torch.stack(list(seed_pc.values())).mean(dim=0),
        'ensemble_plain_s': torch.stack(list(seed_ps.values())).mean(dim=0),
        'ensemble_mucin_c': torch.stack(list(seed_mc.values())).mean(dim=0),
        'ensemble_mucin_s': torch.stack(list(seed_ms.values())).mean(dim=0),
    }, out_path)
    print(f'Saved {out_path} (best_seed={best_seed})')


if __name__ == '__main__':
    main()
