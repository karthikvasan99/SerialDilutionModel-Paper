"""Train the locked 20-seed K=8 Venturelli (Ophelia) ensemble at dt=0.01 (TorchScript-batched on GPU,
bit-for-bit matching OpheliaByproductODE parameterizations and initializations) and save
Data/Ophelia_DualTheta_MultiRun_20Seeds_K8.pt."""
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import loadmat

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(REPO_ROOT, 'Data')
sys.path.insert(0, SRC_DIR)

import search_ophelia_heldout_kl as S

SEEDS = [42] + list(range(101, 120))
K, C_W, L2_ALPHA, L2_MORT, LR, EPOCHS, DT, DILUTION_FACTOR = 8, 0.80, 0.001, 0.010, 0.020, 600, 0.01, 20.0


@torch.jit.script
def _euler_oph(N0, R0, Th, W, al, mt, c, dt: float, n_steps: int):
    N, R = N0, R0
    Th_t = Th.transpose(1, 2)
    al_b = al.unsqueeze(1)
    mt_b = mt.unsqueeze(1)
    for _ in range(n_steps):
        N = torch.clamp(N, min=0.0)
        R = torch.clamp(R, min=0.0)
        dN = N * (torch.bmm(R, Th_t) - mt_b) - al_b * (N * N)
        fl = c * R * torch.bmm(N, Th)
        N = N + dt * dN
        R = R + dt * (-fl + torch.bmm(fl, W))
    return torch.clamp(N, min=0.0), torch.clamp(R, min=0.0)


def main():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_mat = loadmat(os.path.join(DATA_DIR, 'train_data.mat'))['train_data']
    test_mat = loadmat(os.path.join(DATA_DIR, 'test_data.mat'))['test_data']
    train_t = torch.tensor(train_mat, dtype=torch.float32, device=dev)
    test_t = torch.tensor(test_mat, dtype=torch.float32, device=dev)

    B, N_tr, N_te = len(SEEDS), train_t.shape[0], test_t.shape[0]
    inv_D = 1.0 / DILUTION_FACTOR
    fresh_D = (DILUTION_FACTOR - 1.0) / DILUTION_FACTOR
    n_steps = int(round(1.0 / DT))
    eyeK = torch.eye(K, device=dev).unsqueeze(0)

    a_l, th_l, w_l, al_l, mt_l, lc_l = ([] for _ in range(6))
    for s in SEEDS:
        torch.manual_seed(s)
        np.random.seed(s)
        m = S.OpheliaByproductODE(K=K, max_crossfeed=C_W, dilution_factor=DILUTION_FACTOR)
        a_l.append(m.a.detach().clone())
        th_l.append(m.theta_raw.detach().clone())
        w_l.append(m.w_raw.detach().clone())
        al_l.append(m.alpha_raw.detach().clone())
        mt_l.append(m.m_raw.detach().clone())
        lc_l.append(m.log_c.detach().clone())

    names = ['a', 'theta_raw', 'w_raw', 'alpha_raw', 'm_raw', 'log_c']
    params = [
        torch.stack(a_l).to(dev).requires_grad_(True),
        torch.stack(th_l).to(dev).requires_grad_(True),
        torch.stack(w_l).to(dev).requires_grad_(True),
        torch.stack(al_l).to(dev).requires_grad_(True),
        torch.stack(mt_l).to(dev).requires_grad_(True),
        torch.stack(lc_l).to(dev).requires_grad_(True),
    ]
    ms = [torch.zeros_like(p) for p in params]
    vs = [torch.zeros_like(p) for p in params]
    best_loss = torch.full((B,), float('inf'), device=dev)
    best_sd = [p.detach().clone() for p in params]
    tr0 = train_t[:, 0, :].unsqueeze(0).expand(B, -1, -1)
    yt = train_t[:, 1:, :].unsqueeze(0)
    eps = 1e-6

    for ep in range(1, EPOCHS + 1):
        tf = max(0.0, 1.0 - ep / (EPOCHS * 0.75))
        R0f = F.softplus(params[0]).expand(B, N_tr, K)
        Th = F.softplus(params[1])
        Wsp = F.softplus(params[2]) * (1.0 - eyeK)
        W = Wsp * torch.clamp(C_W / torch.clamp(Wsp.sum(-1, keepdim=True), min=1e-6), max=1.0)
        al = F.softplus(params[3])
        mt = F.softplus(params[4])
        c = torch.exp(params[5]).view(B, 1, 1)

        def _bt(N_p, idx):
            return tf * train_t[:, idx, :].unsqueeze(0) + (1.0 - tf) * N_p if tf > 0.0 else N_p

        N12, R12 = _euler_oph(tr0, R0f, Th, W, al, mt, c, DT, n_steps)
        N24, R24 = _euler_oph(_bt(N12, 1), R12, Th, W, al, mt, c, DT, n_steps)
        N36, R36 = _euler_oph(_bt(N24, 2) * inv_D, R24 * inv_D + fresh_D * R0f, Th, W, al, mt, c, DT, n_steps)
        N48, R48 = _euler_oph(_bt(N36, 3), R36, Th, W, al, mt, c, DT, n_steps)
        N60, _ = _euler_oph(_bt(N48, 4) * inv_D, R48 * inv_D + fresh_D * R0f, Th, W, al, mt, c, DT, n_steps)

        yp = torch.stack([N12, N24, N36, N48, N60], dim=2)
        gkl = (yt + eps) * torch.log((yt + eps) / (yp + eps)) - yt + yp
        loss = gkl.sum(dim=-1).mean(dim=(1, 2))
        if L2_ALPHA > 0.0:
            loss = loss + L2_ALPHA * (al ** 2).sum(-1)
        if L2_MORT > 0.0:
            loss = loss + L2_MORT * (mt ** 2).sum(-1)
        if tf == 0.0:
            imp = torch.isfinite(loss) & (loss.detach() < best_loss)
            best_loss = torch.where(imp, loss.detach(), best_loss)
            for kp, prm in enumerate(params):
                best_sd[kp] = torch.where(imp.view(B, *([1] * (prm.ndim - 1))), prm.detach(), best_sd[kp])

        grads = torch.autograd.grad(loss.sum(), params)
        sc = torch.clamp(1.0 / (sum((g.reshape(B, -1) ** 2).sum(-1) for g in grads).sqrt() + 1e-6), max=1.0)
        b1, b2 = 1.0 - 0.9 ** ep, 1.0 - 0.999 ** ep
        with torch.no_grad():
            for kp, (prm, g) in enumerate(zip(params, grads)):
                gc = g * sc.view(B, *([1] * (g.ndim - 1)))
                ms[kp].mul_(0.9).add_(gc, alpha=0.1)
                vs[kp].mul_(0.999).addcmul_(gc, gc, value=0.001)
                prm.add_((ms[kp] / b1) / ((vs[kp] / b2).sqrt() + 1e-8), alpha=-LR)

    with torch.no_grad():
        R0f = F.softplus(best_sd[0]).expand(B, N_te, K)
        Th = F.softplus(best_sd[1])
        Wsp = F.softplus(best_sd[2]) * (1.0 - eyeK)
        W = Wsp * torch.clamp(C_W / torch.clamp(Wsp.sum(-1, keepdim=True), min=1e-6), max=1.0)
        al = F.softplus(best_sd[3])
        mt = F.softplus(best_sd[4])
        c = torch.exp(best_sd[5]).view(B, 1, 1)
        te0 = test_t[:, 0, :].unsqueeze(0).expand(B, -1, -1)
        N12, R12 = _euler_oph(te0, R0f, Th, W, al, mt, c, DT, n_steps)
        N24, R24 = _euler_oph(N12, R12, Th, W, al, mt, c, DT, n_steps)
        N36, R36 = _euler_oph(N24 * inv_D, R24 * inv_D + fresh_D * R0f, Th, W, al, mt, c, DT, n_steps)
        N48, R48 = _euler_oph(N36, R36, Th, W, al, mt, c, DT, n_steps)
        N60, _ = _euler_oph(N48 * inv_D, R48 * inv_D + fresh_D * R0f, Th, W, al, mt, c, DT, n_steps)
        pred_all = torch.stack([te0, N12, N24, N36, N48, N60], dim=2).cpu()

    seed_losses, seed_states, seed_test_preds = {}, {}, {}
    for j, s in enumerate(SEEDS):
        seed_losses[s] = float(best_loss[j].item())
        seed_states[s] = {nm: best_sd[kp][j].detach().cpu().clone() for kp, nm in enumerate(names)}
        seed_test_preds[s] = pred_all[j]
        print(f'Seed {s:3d} | min open-loop GKL = {seed_losses[s]:.6f}')

    best_seed = min(SEEDS, key=lambda x: seed_losses[x])
    ens_test = pred_all.mean(dim=0)
    out_path = os.path.join(DATA_DIR, 'Ophelia_DualTheta_MultiRun_20Seeds_K8.pt')
    torch.save({
        'seeds': SEEDS,
        'best_seed': best_seed,
        'K': K,
        'c_w': C_W,
        'l2_alpha': L2_ALPHA,
        'l2_mort': L2_MORT,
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
