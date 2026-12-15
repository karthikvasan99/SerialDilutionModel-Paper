"""Supplementary Fig. 1: Venturelli et al. choice of latent dimension K.
(a) 5-fold CV held-out discrete simplex KL divergence (+/- s.e.m.) on the 102 training communities
    across K in {2..8} at the selected (c_w=0.80, l2_alpha=0.0, dt=0.01) settings,
    showing that K=8 was chosen strictly on training folds without touching withheld test data.
(b) Out-of-sample accuracy on the 73 withheld test communities (20-seed ensemble per K):
    mean Bray-Curtis dissimilarity (left axis) and OD600 Pearson r (right axis) across K=2..8.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PR = os.path.dirname(HERE)
PM03 = os.path.join(PR, 'Paper')


def main():
    cv_df = pd.read_csv(os.path.join(PR, 'Data', 'Ophelia_HeldOut_KL_5Fold_Search_Results.csv'))
    test_df = pd.read_csv(os.path.join(PR, 'Data', 'Ophelia_K_Sweep_Test_Accuracy.csv'))

    # Subset CV to c_w=0.80, l2_alpha=0.0 (matching selected hyperparameters)
    cv_sub = cv_df[(np.isclose(cv_df['c_w'], 0.80)) & (np.isclose(cv_df['l2_alpha'], 0.0))].sort_values('K')
    cv_best_per_k = cv_df.groupby('K', as_index=False)['Mean_HeldOut_KL_Simplex'].min().sort_values('K')

    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 9.0, 'axes.linewidth': 0.7,
        'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
        'xtick.major.size': 2.8, 'ytick.major.size': 2.8,
        'axes.spines.top': False, 'pdf.fonttype': 42,
    })

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(183 / 25.4, 72 / 25.4))
    Ks = cv_sub['K'].values

    # Panel a: 5-fold CV on training split
    ax.spines['right'].set_visible(False)
    ax.errorbar(Ks, cv_sub['Mean_HeldOut_KL_Simplex'], yerr=cv_sub['SEM_HeldOut_KL_Simplex'],
                color='#2f7fb8', lw=1.6, marker='o', ms=4.2, capsize=2.8, elinewidth=0.9,
                label='$c_w = 0.80, \\lambda_\\alpha = 0$', zorder=3)
    ax.plot(cv_best_per_k['K'], cv_best_per_k['Mean_HeldOut_KL_Simplex'],
            color='#7a7a7a', lw=1.1, ls=(0, (3, 2)), marker='s', ms=3.0,
            label='best grid config per $K$', zorder=2)
    k8_kl = float(cv_sub.loc[cv_sub['K'] == 8, 'Mean_HeldOut_KL_Simplex'].iloc[0])
    ax.scatter([8], [k8_kl], s=60, facecolor='none', edgecolor='#e67e22', lw=1.4, zorder=4)
    ax.annotate('selected ($K = 8$)', (8, k8_kl), xytext=(5.5, 0.1285),
                fontsize=7.6, color='#b35f12',
                arrowprops=dict(arrowstyle='-', color='#e67e22', lw=0.8, shrinkB=4))
    ax.set_ylim(0.124, 0.182)
    ax.set_xticks(Ks); ax.tick_params(labelsize=8.0)
    ax.set_xlabel('Latent resources ($K$)', fontsize=9.0)
    ax.set_ylabel('5-fold CV held-out KL (nats)', fontsize=9.0)
    ax.set_title('Model selection (training split only)', fontsize=9.0, pad=5)
    ax.legend(frameon=False, fontsize=7.5, loc='upper right')

    # Panel b: Withheld test set evaluation (contextual only)
    bx2 = bx.twinx()
    bx2.spines['top'].set_visible(False)
    bx2.spines['right'].set_linewidth(0.7)
    l1, = bx.plot(test_df['K'], test_df['test_BC_mean'], color='#2f7fb8', lw=1.6, marker='o', ms=4.2,
                  label='Mean BC dissimilarity')
    l2, = bx2.plot(test_df['K'], test_df['test_r_inoc'], color='#2a9d8f', lw=1.4, ls=(0, (3, 2)), marker='s', ms=3.4,
                   label='Pearson $r$ (inoculated taxa)')
    k8_bc = float(test_df.loc[test_df['K'] == 8, 'test_BC_mean'].iloc[0])
    bx.scatter([8], [k8_bc], s=60, facecolor='none', edgecolor='#e67e22', lw=1.4, zorder=5)
    bx.set_xticks(test_df['K'].values)
    bx.set_xlabel('Latent resources ($K$)', fontsize=9.0)
    bx.set_ylabel('Withheld mean BC dissim.', color='#2f7fb8', fontsize=9.0)
    bx2.set_ylabel('Inoculated OD$_{600}$ Pearson $r$', color='#2a9d8f', fontsize=9.0)
    bx.tick_params(axis='both', labelsize=8.0)
    bx.tick_params(axis='y', labelcolor='#2f7fb8')
    bx2.tick_params(axis='y', labelsize=8.0, labelcolor='#2a9d8f')
    bx.set_ylim(0.16, 0.24)
    bx2.set_ylim(0.81, 0.86)
    bx.set_title('Withheld test communities (context only)', fontsize=9.0, pad=5)
    bx.legend([l1, l2], [l1.get_label(), l2.get_label()], frameon=False, fontsize=7.2, loc='center right')

    fig.tight_layout(w_pad=2.2)
    fig.subplots_adjust(left=0.10, right=0.90, top=0.86, bottom=0.20)
    for lab, a_ in (('a', ax), ('b', bx)):
        bb = a_.get_position()
        fig.text(bb.x0 - 0.072, bb.y1 + 0.03, lab, fontsize=10.5, fontweight='bold', color='#2b2b2b')

    for ext in ('png', 'pdf'):
        out = os.path.join(PM03, 'figures', f'supp_venturelli_K.{ext}')
        fig.savefig(out, dpi=300)
        print('Saved', out)
    plt.close(fig)


if __name__ == '__main__':
    main()
