"""Venturelli et al. main figure panels d-g (183 x 56 mm, 1x4 horizontal layout)
using the locked K=8 best seed selected by min open-loop training GKL (Seed 116;
Ophelia_DualTheta_MultiRun_20Seeds_K8.pt, dt=0.01) and 300 batched shuffled models.
Matches niche_model_schematic.03.pdf width (183 mm) and 7 pt typography at 1.0\textwidth.
"""
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.stats import pearsonr, spearmanr, linregress, t as student_t

HERE = os.path.dirname(os.path.abspath(__file__))
PR = os.path.dirname(HERE)
PM03 = os.path.join(PR, 'Paper')
sys.path.insert(0, os.path.join(PR, 'src'))
from search_ophelia_heldout_kl import OpheliaByproductODE


def load_mat(name, key):
    m = loadmat(os.path.join(PR, 'Data', name))[key]
    return np.array([
        np.nan_to_num(m[i], nan=0.0)
        for i in range(m.shape[0])
        if not np.isnan(m[i][0]).any() and np.sum(m[i][0]) > 1e-4
    ])


def fitband(axx, xv, yv):
    sl, ic, _, _, _ = linregress(xv, yv)
    n = len(xv)
    xm = xv.mean()
    ssx = ((xv - xm) ** 2).sum()
    sres = np.sqrt(((yv - (sl * xv + ic)) ** 2).sum() / (n - 2))
    tc = student_t.ppf(0.975, n - 2)
    xl = np.linspace(xv.min(), xv.max(), 100)
    yl_ = sl * xl + ic
    er = tc * sres * np.sqrt(1.0 / n + (xl - xm) ** 2 / ssx)
    axx.fill_between(xl, yl_ - er, yl_ + er, color='#d9d9d9', lw=0, zorder=1)
    axx.plot(xl, yl_, color='#7a7a7a', lw=0.8, ls=(0, (3, 2)), zorder=2)


def rollout_shuffles_batched(X0_bc, Theta_b, W, alpha_b, mort_b, R0, c, dt=0.01, dil=20.0):
    """Batched 60h rollout with 24h 1:20 transfers for M shuffles simultaneously.
    X0_bc: (M, B, 12), Theta_b: (M, 12, K), W: (K, K), alpha_b: (M, 12), mort_b: (M, 12), R0: (K,)
    Returns (M, B, 5, 12) for t in {12, 24, 36, 48, 60} h.
    """
    M, B, _ = X0_bc.shape
    inv_D, fresh = 1.0 / dil, (dil - 1.0) / dil
    n_steps = int(round(1.0 / dt))
    R0_b = R0.reshape(1, 1, -1).expand(M, B, -1)

    def integ12(N_s, R_s):
        N, R = N_s, R_s
        for _ in range(n_steps):
            N = torch.clamp(N, min=0.0)
            R = torch.clamp(R, min=0.0)
            g = torch.einsum('mbk,mnk->mbn', R, Theta_b) - mort_b[:, None, :]
            dN = N * g - alpha_b[:, None, :] * (N * N)
            fl = c * R * torch.einsum('mbn,mnk->mbk', N, Theta_b)
            dR = -fl + torch.matmul(fl, W)
            N = N + dt * dN
            R = R + dt * dR
        return torch.clamp(N, min=0.0), torch.clamp(R, min=0.0)

    N12, R12 = integ12(X0_bc, R0_b)
    N24, R24 = integ12(N12, R12)
    N36, R36 = integ12(N24 * inv_D, R24 * inv_D + fresh * R0_b)
    N48, R48 = integ12(N36, R36)
    N60, _ = integ12(N48 * inv_D, R48 * inv_D + fresh * R0_b)
    return torch.stack([N12, N24, N36, N48, N60], dim=2)


def main():
    test = load_mat('test_data.mat', 'test_data')
    train = load_mat('train_data.mat', 'train_data')
    ck = torch.load(os.path.join(PR, 'Data', 'Ophelia_DualTheta_MultiRun_20Seeds_K8.pt'),
                    map_location='cpu', weights_only=False)
    seeds = ck['seeds']
    pred = ck['ensemble_test_preds'].numpy().astype(float)

    rel = lambda A: A / np.clip(A.sum(-1, keepdims=True), 1e-12, None)
    sim = lambda P, Q: np.minimum(P, Q).sum(-1)
    present = test[:, 0] > 0
    hours = [12, 24, 36, 48, 60]
    Pt, Mt = pred[:, 1:], test[:, 1:]
    pres3 = np.repeat(present[:, None], 5, 1)

    r_all = float(np.corrcoef(Pt.ravel(), Mt.ravel())[0, 1])
    r_pres = float(np.corrcoef(Pt[pres3], Mt[pres3])[0, 1])
    rho_pres = float(spearmanr(Pt[pres3], Mt[pres3])[0])
    print(f'20-seed ensemble mean | r_all={r_all:.4f} | r_pres={r_pres:.4f} | rho_pres={rho_pres:.4f}')

    Sn = sim(rel(Pt), rel(Mt))
    S0 = sim(np.repeat(rel(test[:, :1]), 5, 1), rel(Mt))
    St = sim(rel(rel(train[:, 1:]).mean(0)[None] * present[:, None, :]), rel(Mt))

    # 300 batched shuffles of the 20-seed ensemble (same permutation pi applied to all 20 seeds)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    M_SHUF = 300
    rng = np.random.default_rng(0)
    perms = torch.as_tensor(np.array([rng.permutation(12) for _ in range(M_SHUF)]), device=dev)
    X0_bc = torch.tensor(test[:, 0, :], dtype=torch.float32, device=dev)[None].expand(M_SHUF, -1, -1)

    model = OpheliaByproductODE(K=ck['K'], max_crossfeed=ck['c_w'], dilution_factor=ck['dilution_factor']).to(dev)
    ens_shuf_acc = None
    with torch.no_grad():
        for s in seeds:
            model.load_state_dict({k: v.to(dev) for k, v in ck['seed_states'][s].items()})
            Theta, W, alpha, R0, c = model.get_params()
            mort = model.get_mort()
            out = rollout_shuffles_batched(X0_bc, Theta[perms], W, alpha[perms], mort[perms], R0, c,
                                           dt=ck['dt'], dil=ck['dilution_factor'])
            out_np = out.cpu().numpy().astype(np.float64)
            ens_shuf_acc = out_np if ens_shuf_acc is None else ens_shuf_acc + out_np
    ens_shuf = ens_shuf_acc / len(seeds)
    Dnull = 1.0 - sim(rel(ens_shuf), rel(Mt)[None]).mean(1)

    # ---- Figure styling: 183 x 65 mm (1x4 horizontal row matching schematic width 183 mm and ~9 pt paper_main_02 visual scale)
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 9.0, 'axes.linewidth': 0.7,
        'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
        'xtick.major.size': 2.8, 'ytick.major.size': 2.8,
        'xtick.minor.size': 1.6, 'ytick.minor.size': 1.6,
        'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
    })

    fig = plt.figure(figsize=(183 / 25.4, 65 / 25.4))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 1.22, 1.0, 1.15],
                          wspace=0.52, left=0.088, right=0.945, top=0.84, bottom=0.23)
    ax, bx, cx, dx = (fig.add_subplot(gs[0, i]) for i in range(4))

    # (d) Predicted vs measured OD600
    cols = ['#c6dbef', '#9ecae1', '#6baed6', '#3182bd', '#08519c']
    floor = 1e-3
    n_out = 0
    for j, (h, c_col) in enumerate(zip(hours, cols)):
        p, mm = Pt[:, j][present], Mt[:, j][present]
        ok = (p > floor) & (mm > floor)
        n_out += int((~ok).sum())
        ax.scatter(mm[ok], p[ok], s=5, color=c_col, alpha=0.8, edgecolor='none', label=f'{h} h', zorder=2 + j)
    lo, hi = floor, 2.0
    ax.plot([lo, hi], [lo, hi], ls=(0, (3, 2)), color='#9a9a9a', lw=0.8, zorder=1)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1]); ax.set_yticks([1e-3, 1e-2, 1e-1, 1])
    ax.tick_params(labelsize=8.0)
    ax.set_xlabel('Measured (OD$_{600}$)', fontsize=9.0)
    ax.set_ylabel('Predicted (OD$_{600}$)', fontsize=9.0)
    ax.text(0.04, 0.96, f'r = {r_pres:.2f}, ρ = {rho_pres:.2f}', transform=ax.transAxes, va='top', fontsize=7.6, color='#2b2b2b')
    ax.legend(loc='lower right', fontsize=7.2, frameon=False, handletextpad=0.1, markerscale=1.4, borderaxespad=0.12, labelspacing=0.15)

    # (e) Bray-Curtis dissimilarity over time
    x = np.array(hours)
    Dn, D0, Dt = 1.0 - Sn.mean(0), 1.0 - S0.mean(0), 1.0 - St.mean(0)
    bx.fill_between(x, np.percentile(Dnull, 2.5, 0), np.percentile(Dnull, 97.5, 0), color='#e3e3e3', lw=0, zorder=0)
    bx.plot(x, D0, color='#9a9a9a', lw=1.0, ls=(0, (3, 2)), marker='o', ms=2.5, zorder=2)
    bx.plot(x, Dt, color='#6f6f6f', lw=1.0, ls=(0, (1, 1.2)), marker='s', ms=2.5, zorder=2)
    bx.plot(x, Dn, color='#2f7fb8', lw=1.6, marker='o', ms=3.3, zorder=3)
    bx.text(62.2, Dn[-1], 'NICHE', color='#2f7fb8', fontsize=7.5, va='center')
    bx.text(62.2, Dt[-1] - 0.022, 'train mean', color='#6f6f6f', fontsize=7.5, va='center')
    bx.text(62.2, D0[-1] + 0.022, 'no change', color='#7a7a7a', fontsize=7.5, va='center')
    bx.text(62.2, np.median(Dnull[:, -1]) + 0.035, 'shuffled', color='#9a9a9a', fontsize=7.5, va='center')
    bx.set_xlim(9, 98); bx.set_xticks(hours); bx.set_ylim(0.10, 0.62)
    bx.tick_params(labelsize=8.0)
    bx.set_xlabel('Time (h)', fontsize=9.0)
    bx.set_ylabel('Bray–Curtis dissim.', fontsize=9.0)

    # (f) & (g) Per-community dissimilarity vs Shannon entropy and mean BC to training data
    init = test[:, 0]; ir = init / init.sum(1, keepdims=True)
    shan = -(np.where(ir > 1e-8, ir * np.log(ir + 1e-12), 0)).sum(1)
    richS = (init > 1e-4).sum(1)
    bc = lambda u, v: np.abs(u - v).sum() / (u + v).sum()
    dmean = np.array([np.mean([bc(init[i], train[j, 0]) for j in range(len(train))]) for i in range(len(test))])
    dis = 1.0 - Sn.mean(1)
    print(f'per-community BC: median={np.median(dis):.3f}, range={dis.min():.3f}-{dis.max():.3f}, omitted={n_out}/{int(present.sum())*5}')

    for axx, xv, xlab in ((cx, shan, 'Shannon entropy'), (dx, dmean, 'Mean BC to train')):
        fitband(axx, xv, dis)
        if axx is dx:
            scd = axx.scatter(
                xv, dis, c=richS,
                cmap=matplotlib.colors.ListedColormap(plt.cm.Blues(np.linspace(0.3, 1.0, 256))),
                vmin=2, vmax=12, s=12, edgecolor='#2b2b2b', linewidth=0.25, zorder=3,
            )
        else:
            axx.scatter(xv, dis, s=12, color='#2f7fb8', alpha=0.85, edgecolor='white', linewidth=0.35, zorder=3)
        pr, pp = pearsonr(xv, dis); sr, sp_ = spearmanr(xv, dis)
        axx.text(0.04, 0.96, f'r = {pr:+.2f} (p = {pp:.2f})\nρ = {sr:+.2f} (p = {sp_:.2f})',
                 transform=axx.transAxes, fontsize=7.5, color='#2b2b2b', va='top')
        axx.set_xlabel(xlab, fontsize=9.0)
        axx.tick_params(labelsize=8.0)
        axx.set_ylim(-0.02, 0.72)
    cx.set_ylabel('Mean BC dissim.', fontsize=9.0)
    dx.set_yticklabels([])

    cb = fig.colorbar(scd, ax=dx, fraction=0.06, pad=0.04)
    cb.set_label('Species', fontsize=8.0)
    cb.set_ticks([2, 4, 6, 8, 10, 12])
    cb.ax.tick_params(labelsize=7.5, width=0.6, length=2)
    cb.outline.set_linewidth(0.6)

    fig.canvas.draw()
    for lab, axx, dxl in (('d', ax, 0.058), ('e', bx, 0.055), ('f', cx, 0.055), ('g', dx, 0.028)):
        bb = axx.get_position()
        fig.text(bb.x0 - dxl, bb.y1 + 0.03, lab, fontsize=10.5, fontweight='bold', color='#2b2b2b', va='bottom')

    for ext in ('png', 'pdf'):
        out = os.path.join(PM03, 'figures', f'venturelli_figure.10.{ext}')
        fig.savefig(out, dpi=300)
        print('Saved', out)
    plt.close(fig)


if __name__ == '__main__':
    main()
