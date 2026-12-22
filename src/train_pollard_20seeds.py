"""Train the locked 20-seed K=4 Pollard (Jin et al.) ensemble at dt=0.01 (TorchScript-batched on GPU,
bit-for-bit matching ModularCRM parameterizations and initializations) and save Data/Pollard_LOOCV_20Seeds_K4.pt."""
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(REPO_ROOT, 'Data')
sys.path.insert(0, SRC_DIR)

import thorough_loocv_fixed_b0 as M

SEEDS = [42] + list(range(101, 120))
K, C_W, B0_VAL, REG_ALPHA, REG_MORT, LR, EPOCHS, DT = 4, 0.90, 2.0, 2e-5, 0.0, 0.015, 350, 0.01


@torch.jit.script
def _euler_no_carrier(N0, R0, Th, W, al, mt, c, dt: float, n_steps: int):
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


@torch.jit.script
def _euler_carrier(Nc0, Ns0, R0, Th, W, al, mt, ka, kd, c, dt: float, n_steps: int):
    Nc, Ns, R = Nc0, Ns0, R0
    Th_t = Th.transpose(1, 2)
    al_b = al.unsqueeze(1)
    mt_b = mt.unsqueeze(1)
    ka_b = ka.unsqueeze(1)
    kd_b = kd.unsqueeze(1)
    for _ in range(n_steps):
        Nc = torch.clamp(Nc, min=0.0)
        Ns = torch.clamp(Ns, min=0.0)
        R = torch.clamp(R, min=0.0)
        g = torch.bmm(R, Th_t) - mt_b
        dNc = Nc * g - al_b * (Nc * Nc) - kd_b * Nc + ka_b * Ns
        dNs = Ns * g - al_b * (Ns * Ns) + kd_b * Nc - ka_b * Ns
        fl = c * R * torch.bmm(Nc + Ns, Th)
        Nc = Nc + dt * dNc
        Ns = Ns + dt * dNs
        R = R + dt * (-fl + torch.bmm(fl, W))
    return torch.clamp(Nc, min=0.0), torch.clamp(Ns, min=0.0), torch.clamp(R, min=0.0)


def _kl_batch(tgt, pred):
    ratio = torch.clamp(tgt, min=1e-12) / torch.clamp(pred, min=1e-9)
    return torch.sum(torch.where(tgt > 0, tgt * torch.log(ratio), torch.zeros_like(tgt)), dim=-1).mean(dim=(1, 2))


def main():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    p0 = M.p0.to(dev)
    no_t = M.no_c_tensor.to(dev)
    mc_t = M.mucin_c_tensor.to(dev)
    ms_t = M.mucin_s_tensor.to(dev)
    B, S, V = len(SEEDS), 50, p0.shape[0]
    eta, n_steps = 1.0 / 15000.0, int(round(1.0 / DT))
    eyeK = torch.eye(K, device=dev).unsqueeze(0)

    b0_raw_l, lc_l, th_l, w_l, al_l, mt_l, ka_l, kd_l, ab_l, ad_l = ([] for _ in range(10))
    for s in SEEDS:
        torch.manual_seed(s)
        np.random.seed(s)
        m = M.ModularCRM(N=S, K=K, c_w=C_W, b0_val=B0_VAL)
        b0_raw_l.append(m.b0_raw.detach().clone())
        lc_l.append(m.log_c.detach().clone())
        th_l.append(m.theta_raw.detach().clone())
        w_l.append(m.w_raw.detach().clone())
        al_l.append(m.alpha_raw.detach().clone())
        mt_l.append(m.m_raw.detach().clone())
        ka_l.append(m.k_attach_raw.detach().clone())
        kd_l.append(m.k_detach_raw.detach().clone())
        ab_l.append(m.a_base.detach().clone())
        ad_l.append(m.a_delta.detach().clone())

    names = ['b0_raw', 'log_c', 'theta_raw', 'w_raw', 'alpha_raw', 'm_raw',
             'k_attach_raw', 'k_detach_raw', 'a_base', 'a_delta']
    params = [
        torch.stack(b0_raw_l).to(dev).requires_grad_(True),
        torch.stack(lc_l).to(dev).requires_grad_(True),
        torch.stack(th_l).to(dev).requires_grad_(True),
        torch.stack(w_l).to(dev).requires_grad_(True),
        torch.stack(al_l).to(dev).requires_grad_(True),
        torch.stack(mt_l).to(dev).requires_grad_(True),
        torch.stack(ka_l).to(dev).requires_grad_(True),
        torch.stack(kd_l).to(dev).requires_grad_(True),
        torch.stack(ab_l).to(dev).requires_grad_(True),
        torch.stack(ad_l).to(dev).requires_grad_(True),
    ]
    ms = [torch.zeros_like(p) for p in params]
    vs = [torch.zeros_like(p) for p in params]
    best_loss = torch.full((B,), float('inf'), device=dev)
    best_sd = [p.detach().clone() for p in params]
    p0b = p0.unsqueeze(0).expand(B, -1, -1)

    def _unpack(plist):
        B0 = (F.softplus(plist[0]) + 0.1).view(B, 1, 1)
        c = torch.exp(plist[1]).view(B, 1, 1)
        Th = F.softplus(plist[2])
        Wsp = F.softplus(plist[3]) * (1.0 - eyeK)
        W = Wsp * torch.clamp(C_W / torch.clamp(Wsp.sum(-1, keepdim=True), min=1e-6), max=1.0)
        al = F.softplus(plist[4])
        mt = F.softplus(plist[5])
        ka = F.softplus(plist[6])
        kd = F.softplus(plist[7])
        Rb = F.softplus(plist[8]).unsqueeze(1).expand(B, V, K)
        Rm = (F.softplus(plist[8]) + F.softplus(plist[9])).unsqueeze(1).expand(B, V, K)
        return B0, c, Th, W, al, mt, ka, kd, Rb, Rm

    def _fwd_carrier(plist, is_mucin, tf):
        B0, c, Th, W, al, mt, ka, kd, Rb, Rm = _unpack(plist)
        Rc = Rm if is_mucin else Rb
        Nc_c = torch.zeros_like(p0b)
        Ns_c = p0b * B0
        pc_l, ps_l = [], []
        for p in range(6):
            if p == 0:
                Nc0, Ns0 = Nc_c, Ns_c
            else:
                if tf > 0.0:
                    Nt = tf * (mc_t[:, p - 1].unsqueeze(0) * Nc_c.sum(-1, keepdim=True)) + (1.0 - tf) * Nc_c
                else:
                    Nt = Nc_c
                Nc0 = torch.clamp(0.20 * Nt, min=0.0)
                Ns0 = torch.zeros_like(Ns_c)
            Nc_c, Ns_c, _ = _euler_carrier(Nc0, Ns0, Rc, Th, W, al, mt, ka, kd, c, DT, n_steps)
            pc_l.append(Nc_c / (Nc_c.sum(-1, keepdim=True) + 1e-8))
            ps_l.append(Ns_c / (Ns_c.sum(-1, keepdim=True) + 1e-8))
        return torch.stack(pc_l, dim=2), torch.stack(ps_l, dim=2)

    for ep in range(1, EPOCHS + 1):
        tf = max(0.0, 1.0 - ep / (EPOCHS * 0.75))
        B0, c, Th, W, al, mt, ka, kd, Rb, Rm = _unpack(params)
        N_c, R_c = p0b * B0, Rb
        pn_l = []
        for p in range(6):
            if p == 0:
                N0, R0 = N_c, Rb
            else:
                if tf > 0.0:
                    Nt = tf * (no_t[:, p - 1].unsqueeze(0) * N_c.sum(-1, keepdim=True)) + (1.0 - tf) * N_c
                else:
                    Nt = N_c
                N0 = torch.clamp(eta * Nt, min=0.0)
                R0 = eta * R_c + (1.0 - eta) * Rb
            N_c, R_c = _euler_no_carrier(N0, R0, Th, W, al, mt, c, DT, n_steps)
            pn_l.append(N_c / (N_c.sum(-1, keepdim=True) + 1e-8))
        p_no = torch.stack(pn_l, dim=2)
        p_mc, p_ms = _fwd_carrier(params, True, tf)
        loss = (_kl_batch(no_t.unsqueeze(0), p_no) + _kl_batch(mc_t.unsqueeze(0), p_mc)
                + _kl_batch(ms_t.unsqueeze(0), p_ms)
                + REG_ALPHA * (al ** 2).sum(-1) + REG_MORT * (mt ** 2).sum(-1))
        if tf == 0.0:
            imp = torch.isfinite(loss) & (loss.detach() < best_loss)
            best_loss = torch.where(imp, loss.detach(), best_loss)
            for kp, prm in enumerate(params):
                best_sd[kp] = torch.where(imp.view(B, *([1] * (prm.ndim - 1))), prm.detach(), best_sd[kp])
        grads = torch.autograd.grad(loss.sum(), params)
        sc = torch.clamp(5.0 / (sum((g.reshape(B, -1) ** 2).sum(-1) for g in grads).sqrt() + 1e-6), max=1.0)
        b1, b2 = 1.0 - 0.9 ** ep, 1.0 - 0.999 ** ep
        with torch.no_grad():
            for kp, (prm, g) in enumerate(zip(params, grads)):
                gc = g * sc.view(B, *([1] * (g.ndim - 1)))
                ms[kp].mul_(0.9).add_(gc, alpha=0.1)
                vs[kp].mul_(0.999).addcmul_(gc, gc, value=0.001)
                prm.add_((ms[kp] / b1) / ((vs[kp] / b2).sqrt() + 1e-8), alpha=-LR)

    with torch.no_grad():
        pc, ps = _fwd_carrier(best_sd, False, 0.0)
        mc, ms_p = _fwd_carrier(best_sd, True, 0.0)
        pc, ps, mc, ms_p = pc.cpu(), ps.cpu(), mc.cpu(), ms_p.cpu()

    seed_losses, seed_states, seed_pc, seed_ps, seed_mc, seed_ms = {}, {}, {}, {}, {}, {}
    for j, s in enumerate(SEEDS):
        seed_losses[s] = float(best_loss[j].item())
        seed_states[s] = {nm: best_sd[kp][j].detach().cpu().clone() for kp, nm in enumerate(names)}
        seed_pc[s], seed_ps[s] = pc[j], ps[j]
        seed_mc[s], seed_ms[s] = mc[j], ms_p[j]
        print(f'Seed {s:3d} | min open-loop train KL = {seed_losses[s]:.6f}')

    best_seed = min(SEEDS, key=lambda x: seed_losses[x])
    out_path = os.path.join(DATA_DIR, 'Pollard_LOOCV_20Seeds_K4.pt')
    torch.save({
        'seeds': SEEDS,
        'best_seed': best_seed,
        'K': K,
        'c_w': C_W,
        'b0_val': B0_VAL,
        'reg_alpha': REG_ALPHA,
        'reg_mort': REG_MORT,
        'dt': DT,
        'seed_losses': seed_losses,
        'seed_states': seed_states,
        'seed_plain_c': seed_pc,
        'seed_plain_s': seed_ps,
        'seed_mucin_c': seed_mc,
        'seed_mucin_s': seed_ms,
        'ensemble_plain_c': pc.mean(dim=0),
        'ensemble_plain_s': ps.mean(dim=0),
        'ensemble_mucin_c': mc.mean(dim=0),
        'ensemble_mucin_s': ms_p.mean(dim=0),
    }, out_path)
    print(f'Saved {out_path} (best_seed={best_seed})')


if __name__ == '__main__':
    main()
