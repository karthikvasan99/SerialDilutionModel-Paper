"""
Generate Publication Figure 2 for Venturelli et al. (Ophelia) Dataset with CV-Validated K=8 Architecture
and Explicit 24-Hour 1:20 Serial Dilution Transfers.

(a) Predicted vs. measured abundance (OD600-scaled), log axes, species present at inoculation, colored by time.
(b) Bray-Curtis dissimilarity over time (12-60 h): NICHE (K=8), no change, training mean, and 300 parameter shuffles.
(c) Per-community Bray-Curtis dissimilarity (mean over 12-60 h) vs. Shannon entropy of inoculum.
(d) Per-community Bray-Curtis dissimilarity vs. mean Bray-Curtis distance to training inocula, colored by richness.
Saves Paper/figures/Figure1_Ophelia_ThreePanel_Publication.{png,pdf} at 300 dpi.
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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
PAPER_FIG_DIR = os.path.join(PROJECT_ROOT, 'Paper', 'figures')
os.makedirs(PAPER_FIG_DIR, exist_ok=True)
sys.path.insert(0, SCRIPT_DIR)

from search_ophelia_heldout_kl import OpheliaByproductODE


def load_mat(name, key):
    m = loadmat(os.path.join(PROJECT_ROOT, 'Data', name))[key]
    return np.array([
        np.nan_to_num(m[i], nan=0.0)
        for i in range(m.shape[0])
        if not np.isnan(m[i][0]).any() and np.sum(m[i][0]) > 1e-4
    ])


def fitband(axx, xv, yv):
    sl, ic, rv, pv, _ = linregress(xv, yv)
    n = len(xv)
    xm = xv.mean()
    ssx = ((xv - xm) ** 2).sum()
    sres = np.sqrt(((yv - (sl * xv + ic)) ** 2).sum() / (n - 2))
    tc = student_t.ppf(0.975, n - 2)
    xl = np.linspace(xv.min(), xv.max(), 100)
    yl_ = sl * xl + ic
    er = tc * sres * np.sqrt(1 / n + (xl - xm) ** 2 / ssx)
    axx.fill_between(xl, yl_ - er, yl_ + er, color='#d9d9d9', lw=0, zorder=1)
    axx.plot(xl, yl_, color='#7a7a7a', lw=0.8, ls=(0, (3, 2)), zorder=2)


def main():
    test = load_mat('test_data.mat', 'test_data')
    train = load_mat('train_data.mat', 'train_data')

    ckpt_path = os.path.join(PROJECT_ROOT, 'Data', 'Ophelia_Physical_ODE_Winning_K8.pth')
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model = OpheliaByproductODE(
        K=ck.get('K', 8),
        max_crossfeed=ck.get('c_w', 0.8),
        dilution_factor=ck.get('dilution_factor', 20.0),
    )
    model.load_state_dict(ck['model_state_dict'])
    model.eval()
    dt = ck.get('dt', 0.01)

    X0 = torch.tensor(test[:, 0, :], dtype=torch.float32)
    roll = lambda mm: mm(X0, dt=dt).detach().numpy().astype(float)
    with torch.no_grad():
        pred = roll(model)

    rel = lambda A: A / np.clip(A.sum(-1, keepdims=True), 1e-12, None)
    sim = lambda P, Q: np.minimum(P, Q).sum(-1)
    present = test[:, 0] > 0
    hours = [12, 24, 36, 48, 60]
    Pt, Mt = pred[:, 1:], test[:, 1:]
    pres3 = np.repeat(present[:, None], 5, 1)

    r_all = np.corrcoef(Pt.ravel(), Mt.ravel())[0, 1]
    r_pres = np.corrcoef(Pt[pres3], Mt[pres3])[0, 1]
    rho_pres = spearmanr(Pt[pres3], Mt[pres3])[0]
    print(f"Pearson all 12 species {r_all:.3f}; present at inoculation {r_pres:.3f}; Spearman present {rho_pres:.3f}")

    # (b) Bray-Curtis similarity & 300 shuffled-parameter nulls
    S_n = sim(rel(Pt), rel(Mt))
    S_0 = sim(np.repeat(rel(test[:, :1]), 5, 1), rel(Mt))
    S_t = sim(rel(rel(train[:, 1:]).mean(0)[None] * present[:, None, :]), rel(Mt))

    sd0 = {k: v.clone() for k, v in ck['model_state_dict'].items()}
    rng = np.random.default_rng(0)
    null = []
    with torch.no_grad():
        for _ in range(300):
            perm = torch.as_tensor(rng.permutation(12))
            sd = {k: v.clone() for k, v in sd0.items()}
            sd['theta_raw'] = sd0['theta_raw'][perm]
            sd['alpha_raw'] = sd0['alpha_raw'][perm]
            model.load_state_dict(sd)
            null.append(sim(rel(roll(model)[:, 1:]), rel(Mt)).mean(0))
    model.load_state_dict(sd0)
    null = np.array(null)
    print("similarity means NICHE", S_n.mean(0).round(3), "no change", S_0.mean(0).round(3), "training mean", S_t.mean(0).round(3))

    # ---- Figure styling (120 mm x 112 mm)
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 7,
        'axes.linewidth': 0.6,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.major.size': 2.5,
        'ytick.major.size': 2.5,
        'xtick.minor.size': 1.5,
        'ytick.minor.size': 1.5,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'pdf.fonttype': 42,
    })

    fig, axs = plt.subplots(2, 2, figsize=(120 / 25.4, 112 / 25.4), gridspec_kw=dict(width_ratios=[1, 1.05]))
    (ax, bx), (cx, dx) = axs

    # Panel (a)
    cols = ['#c6dbef', '#9ecae1', '#6baed6', '#3182bd', '#08519c']
    floor = 1e-3
    n_out = 0
    for j, (h, c) in enumerate(zip(hours, cols)):
        p, mm = Pt[:, j][present], Mt[:, j][present]
        ok = (p > floor) & (mm > floor)
        n_out += int((~ok).sum())
        ax.scatter(mm[ok], p[ok], s=5, color=c, alpha=0.8, edgecolor='none', label=f'{h} h', zorder=2 + j)
    lo, hi = floor, 2.0
    ax.plot([lo, hi], [lo, hi], ls=(0, (3, 2)), color='#9a9a9a', lw=0.7, zorder=1)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect('equal')
    ax.set_xlabel('Measured abundance (OD$_{600}$)')
    ax.set_ylabel('Predicted abundance (OD$_{600}$)')
    ax.text(0.03, 0.97, f'r = {r_pres:.2f}, ρ = {rho_pres:.2f}', transform=ax.transAxes, va='top', fontsize=6.5, color='#2b2b2b')
    ax.legend(loc='lower right', fontsize=6, frameon=False, handletextpad=0.2, markerscale=1.6, borderaxespad=0.2, labelspacing=0.25)

    # Panel (b)
    x = np.array(hours)
    Dn, D0, Dt, Dnull = 1 - S_n.mean(0), 1 - S_0.mean(0), 1 - S_t.mean(0), 1 - null
    bx.fill_between(x, np.percentile(Dnull, 2.5, 0), np.percentile(Dnull, 97.5, 0), color='#e3e3e3', lw=0, zorder=0)
    bx.plot(x, D0, color='#9a9a9a', lw=1.0, ls=(0, (3, 2)), marker='o', ms=2.5, zorder=2)
    bx.plot(x, Dt, color='#6f6f6f', lw=1.0, ls=(0, (1, 1.2)), marker='s', ms=2.5, zorder=2)
    bx.plot(x, Dn, color='#2f7fb8', lw=1.6, marker='o', ms=3.5, zorder=3)
    bx.text(61.5, Dn[-1], 'NICHE', color='#2f7fb8', fontsize=6.5, va='center')
    bx.text(61.5, Dt[-1] - 0.012, 'training mean', color='#6f6f6f', fontsize=6.5, va='center')
    bx.text(61.5, D0[-1] + 0.012, 'no change', color='#7a7a7a', fontsize=6.5, va='center')
    bx.text(61.5, np.median(Dnull[:, -1]) + 0.02, 'shuffled\nparameters', color='#9a9a9a', fontsize=6.5, va='center')
    bx.set_xlim(8, 61)
    bx.set_xticks(hours)
    bx.set_ylim(0.1, 0.65)
    bx.set_xlabel('Time (h)')
    bx.set_ylabel('Bray–Curtis dissimilarity')

    # Panels (c) & (d)
    init = test[:, 0]
    ir = init / init.sum(1, keepdims=True)
    shan = -(np.where(ir > 1e-8, ir * np.log(ir + 1e-12), 0)).sum(1)
    richS = (init > 1e-4).sum(1)
    bc = lambda u, v: np.abs(u - v).sum() / (u + v).sum()
    dmean = np.array([np.mean([bc(init[i], train[j, 0]) for j in range(len(train))]) for i in range(len(test))])
    dis = 1 - S_n.mean(1)
    print(f"per-community dissimilarity: median {np.median(dis):.2f}, range {dis.min():.2f}-{dis.max():.2f}")

    for axx, xv, xlab in ((cx, shan, 'Shannon entropy of inoculum'), (dx, dmean, 'Mean Bray–Curtis distance\nto training data')):
        fitband(axx, xv, dis)
        if axx is dx:
            scd = axx.scatter(
                xv, dis, c=richS,
                cmap=matplotlib.colors.ListedColormap(plt.cm.Blues(np.linspace(0.3, 1.0, 256))),
                vmin=2, vmax=12, s=12, edgecolor='#2b2b2b', linewidth=0.3, zorder=3,
            )
        else:
            axx.scatter(xv, dis, s=12, color='#2f7fb8', alpha=0.85, edgecolor='white', linewidth=0.4, zorder=3)
        pr, pp = pearsonr(xv, dis)
        sr, sp_ = spearmanr(xv, dis)
        print(f"dissimilarity vs {xlab.replace(chr(10), ' ')}: Pearson {pr:+.2f} (p {pp:.3f}), Spearman {sr:+.2f} (p {sp_:.3f})")
        axx.text(0.03, 0.97, f'r = {pr:+.2f} (p = {pp:.2f})\nρ = {sr:+.2f} (p = {sp_:.2f})', transform=axx.transAxes, fontsize=6.5, color='#2b2b2b', va='top')
        axx.set_xlabel(xlab)
        axx.set_ylim(-0.02, 0.75)

    cx.set_ylabel('Bray–Curtis dissimilarity\nper community')
    cb = fig.colorbar(scd, ax=dx, fraction=0.05, pad=0.03)
    cb.set_label('Species inoculated', fontsize=6.5)
    cb.set_ticks([2, 4, 6, 8, 10, 12])
    cb.ax.tick_params(labelsize=6, width=0.5, length=2)
    cb.outline.set_linewidth(0.5)

    fig.tight_layout(w_pad=1.5, h_pad=2.0)
    fig.subplots_adjust(top=0.95)
    for lab, axx in (('a', ax), ('b', bx), ('c', cx), ('d', dx)):
        axx.text(-0.28, 1.04, lab, transform=axx.transAxes, fontsize=8, fontweight='bold', color='#2b2b2b', va='bottom')

    out_png = os.path.join(PAPER_FIG_DIR, 'Figure1_Ophelia_ThreePanel_Publication.png')
    out_pdf = os.path.join(PAPER_FIG_DIR, 'Figure1_Ophelia_ThreePanel_Publication.pdf')
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf, dpi=600)
    plt.close(fig)
    print(f"Saved {out_png} (points omitted below 1e-3: {n_out} of {int(present.sum()) * 5})")


if __name__ == '__main__':
    main()
