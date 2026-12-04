"""
Generate Supplementary Figure S1: Resource Allocation Along 5-Bar Contrast Vectors
Styled consistently with the main manuscript figures (115 mm x 78 mm, DejaVu Sans 7 pt, open spines).
Saves Paper/figures/German_Appendix_Resource_Allocation_Contrast_Vectors.{png,pdf}.
"""

import os
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
PAPER_FIG_DIR = os.path.join(PROJECT_ROOT, 'Paper', 'figures')
os.makedirs(PAPER_FIG_DIR, exist_ok=True)


def main():
    params = torch.load(os.path.join(PROJECT_ROOT, 'Data', 'German_champion_model_params.pt'), map_location='cpu', weights_only=False)
    R0_table = params['R0_table'].numpy()

    r_basal = R0_table[0]
    r_meoh = R0_table[2]
    r_tma = R0_table[4]

    delta_meoh = r_meoh - r_basal
    delta_tma = r_tma - r_basal
    norm_meoh = np.linalg.norm(delta_meoh)
    norm_tma = np.linalg.norm(delta_tma)

    u_syn = r_basal / np.linalg.norm(r_basal)
    v_meoh = delta_meoh / norm_meoh
    v_tma = delta_tma / norm_tma

    angle_meoh_tma = np.degrees(np.arccos(np.clip(np.dot(v_meoh, v_tma), -1, 1)))
    angle_syn_meoh = np.degrees(np.arccos(np.clip(np.dot(u_syn, v_meoh), -1, 1)))
    angle_syn_tma = np.degrees(np.arccos(np.clip(np.dot(u_syn, v_tma), -1, 1)))

    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 7,
        'axes.linewidth': 0.6,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.major.size': 2.5,
        'ytick.major.size': 2.5,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'pdf.fonttype': 42,
    })

    fig, ax = plt.subplots(figsize=(115 / 25.4, 78 / 25.4))

    conditions_5b = ['Basal H$_2$:CO$_2$', '+Methanol', '+TMA']
    cond_indices = [0, 2, 4]
    x_bars = np.arange(len(conditions_5b))
    width = 0.24

    proj_r_syn = [float(np.dot(R0_table[c], u_syn)) for c in cond_indices]
    proj_r_meoh = [float(np.dot(R0_table[c], v_meoh)) for c in cond_indices]
    proj_r_tma = [float(np.dot(R0_table[c], v_tma)) for c in cond_indices]

    ax.bar(x_bars - width, proj_r_syn, width, label=r'Basal axis ($\mathbf{u}_{\mathrm{Syngas}}$)', color='#2f7fb8', edgecolor='white', lw=0.4, zorder=3)
    ax.bar(x_bars, proj_r_meoh, width, label=r'Methanol contrast ($\mathbf{v}_{\mathrm{MeOH}}$)', color='#e67e22', edgecolor='white', lw=0.4, zorder=3)
    ax.bar(x_bars + width, proj_r_tma, width, label=r'TMA contrast ($\mathbf{v}_{\mathrm{TMA}}$)', color='#4d4d4d', edgecolor='white', lw=0.4, zorder=3)

    ax.axhline(0, color='#9a9a9a', lw=0.6, ls=(0, (3, 2)), zorder=1)

    for i in range(len(conditions_5b)):
        for offset, val, col in (
            (-width, proj_r_syn[i], '#2f7fb8'),
            (0.0, proj_r_meoh[i], '#b35f12'),
            (width, proj_r_tma[i], '#4d4d4d'),
        ):
            y_pos = val + (0.12 if val >= 0 else -0.25)
            ax.text(x_bars[i] + offset, y_pos, f"{val:+.2f}", ha='center', va='bottom' if val >= 0 else 'top', fontsize=5.8, color=col)

    ax.set_xticks(x_bars)
    ax.set_xticklabels(conditions_5b, fontsize=7)
    ax.set_ylabel(r'Initial resource projection ($\mathbf{R}_0^\top \mathbf{v}$)')
    ax.legend(frameon=False, fontsize=6.0, loc='upper left', handlelength=1.2, handletextpad=0.4, labelspacing=0.25)

    all_vals = proj_r_syn + proj_r_meoh + proj_r_tma
    ax.set_ylim(min(0.0, min(all_vals) - 0.5), max(all_vals) + 2.2)

    ax.text(
        0.98, 0.97,
        r"$\|\Delta \mathbf{R}_{\mathrm{MeOH}}^{(5\mathrm{b})}\|_2 = " + f"{norm_meoh:.3f}$\n"
        r"$\|\Delta \mathbf{R}_{\mathrm{TMA}}^{(5\mathrm{b})}\|_2 = " + f"{norm_tma:.3f}$\n"
        rf"$\theta(\mathbf{{v}}_{{\mathrm{{MeOH}}}}, \mathbf{{v}}_{{\mathrm{{TMA}}}}) = {angle_meoh_tma:.1f}^\circ$" + "\n"
        rf"$\theta(\mathbf{{u}}_{{\mathrm{{Syngas}}}}, \mathbf{{v}}_{{\mathrm{{MeOH}}}}) = {angle_syn_meoh:.1f}^\circ$" + "\n"
        rf"$\theta(\mathbf{{u}}_{{\mathrm{{Syngas}}}}, \mathbf{{v}}_{{\mathrm{{TMA}}}}) = {angle_syn_tma:.1f}^\circ$",
        transform=ax.transAxes, ha='right', va='top', fontsize=5.8, color='#2b2b2b',
    )

    fig.tight_layout()
    out_png = os.path.join(PAPER_FIG_DIR, 'German_Appendix_Resource_Allocation_Contrast_Vectors.png')
    out_pdf = os.path.join(PAPER_FIG_DIR, 'German_Appendix_Resource_Allocation_Contrast_Vectors.pdf')
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf, dpi=600)
    plt.close(fig)
    print(f"Saved {out_png} (angle MeOH-TMA = {angle_meoh_tma:.2f} deg)")


if __name__ == '__main__':
    main()
