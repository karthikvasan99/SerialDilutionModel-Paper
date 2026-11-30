"""
Modular Carrier Metacommunity Schematic for Jin et al. (Pollard) Experiment:
  - draw_combined_schematic(ax): Renders both the decluttered serial-passage bead-picking /
    liquid-carryover vessels (top) and the compact attachment/detachment & sequencing
    reaction panel (bottom) with large, standardized publication fonts.

Standalone execution renders:
  - Paper/figures/Pollard_Metacommunity_Schematic_Mockup.png (300 dpi)
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
FIG_DIR = os.path.join(PROJECT_ROOT, "Paper", "figures")
ARTIFACT_DIR = "/home/karthik/.gemini/antigravity-cli/brain/d9158df9-e2d4-40ea-b5ee-83194049b143"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(ARTIFACT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "axes.edgecolor": "none",
})

C_TEXT = "#182230"
C_SUB = "#334155"
C_TUBE = "#334155"
C_LIQUID = "#CCFBF1"         # Soft teal supernatant
C_LIQUID_TOP = "#99F6E4"
C_BEAD_COL = "#FCE5D2"
C_BEAD_EDGE = "#D35400"      # Burnt orange: Carrier Beads / Biofilm N^(c)
C_BEAD_FRESH = "#F1F5F9"
C_BEAD_FRESH_EC = "#94A3B8"
C_TEAL = "#0F766E"           # Teal: Liquid Supernatant & Liquid carryover
C_BLUE = "#1F618D"           # Cobalt Blue: Attachment k_attach
C_PURPLE = "#7E22CE"         # Purple: Detachment / Shedding k_shed
C_GOLD = "#C06C16"
C_RED = "#C0392B"            # Crimson: Picked 1-of-5 bead transfer

CELL_COLS = ["#2980B9", "#27AE60", "#8E44AD", "#D35400", "#16A085"]


def draw_test_tube(ax, cx, yb, w, h, lh, zorder_base=2):
    r = w / 2.0
    xl, xr = cx - r, cx + r
    y_arc = yb + r
    yt = yb + h
    yl = yb + lh

    th = np.linspace(np.pi, 2 * np.pi, 70)
    ax_x = cx + r * np.cos(th)
    ax_y = y_arc + r * np.sin(th)

    verts = [(xl, yl), (xl, y_arc)] + list(zip(ax_x, ax_y)) + [(xr, yl), (xl, yl)]
    ax.add_patch(Polygon(verts, closed=True, facecolor=C_LIQUID, edgecolor="none", alpha=0.85, zorder=zorder_base))

    mt = np.linspace(0, 2 * np.pi, 60)
    ax.fill(cx + (r - 0.02) * np.cos(mt), yl + 0.075 * np.sin(mt),
            facecolor=C_LIQUID_TOP, edgecolor=C_TEAL, lw=1.0, alpha=0.88, zorder=zorder_base + 0.2)

    gx = [xl, xl] + list(ax_x) + [xr, xr]
    gy = [yt, y_arc] + list(ax_y) + [y_arc, yt]
    ax.plot(gx, gy, color=C_TUBE, lw=2.4, solid_capstyle="round", zorder=zorder_base + 5)

    ax.plot([xl - 0.11, xl], [yt + 0.05, yt], color=C_TUBE, lw=2.4, zorder=zorder_base + 5)
    ax.plot([xr, xr + 0.11], [yt, yt + 0.05], color=C_TUBE, lw=2.4, zorder=zorder_base + 5)
    ax.plot([xl - 0.11, xr + 0.11], [yt + 0.05, yt + 0.05], color=C_TUBE, lw=1.5, alpha=0.65, zorder=zorder_base + 5)
    ax.plot([xl + 0.14, xl + 0.14], [y_arc + 0.14, yt - 0.18], color="#FFFFFF", lw=2.4, alpha=0.55, zorder=zorder_base + 0.4)


def _rot_trans(pts, x, y, angle_deg):
    th = np.deg2rad(angle_deg)
    c, s = np.cos(th), np.sin(th)
    return [(x + c * px - s * py, y + s * px + c * py) for px, py in pts]


def _capsule_pts(half_len, radius, n_arc=16):
    t1 = np.linspace(-np.pi / 2, np.pi / 2, n_arc)
    t2 = np.linspace(np.pi / 2, 3 * np.pi / 2, n_arc)
    pts = [(half_len + radius * np.cos(t), radius * np.sin(t)) for t in t1]
    pts += [(-half_len + radius * np.cos(t), radius * np.sin(t)) for t in t2]
    return pts


def _curved_rod_pts(arc_r=0.125, span_deg=38.0, tube_r=0.026, n_arc=16, n_cap=12):
    ang = np.linspace(-np.deg2rad(span_deg), np.deg2rad(span_deg), n_arc)
    yc = -arc_r + 0.012
    outer = [((arc_r + tube_r) * np.sin(a), yc + (arc_r + tube_r) * np.cos(a)) for a in ang]
    a_end = ang[-1]
    cx_e, cy_e = arc_r * np.sin(a_end), yc + arc_r * np.cos(a_end)
    t_end = np.linspace(a_end, a_end + np.pi, n_cap)
    cap_end = [(cx_e + tube_r * np.sin(t), cy_e + tube_r * np.cos(t)) for t in t_end]
    inner = [((arc_r - tube_r) * np.sin(a), yc + (arc_r - tube_r) * np.cos(a)) for a in reversed(ang)]
    a_start = ang[0]
    cx_s, cy_s = arc_r * np.sin(a_start), yc + arc_r * np.cos(a_start)
    t_start = np.linspace(a_start + np.pi, a_start + 2 * np.pi, n_cap)
    cap_start = [(cx_s + tube_r * np.sin(t), cy_s + tube_r * np.cos(t)) for t in t_start]
    return outer + cap_end + inner + cap_start


def _spirillum_pts(half_len=0.078, amp=0.026, tube_r=0.019, n_pts=24, n_cap=10):
    """Build a smooth wavy S-shaped spirillum polygon centered at (0, 0)."""
    xs = np.linspace(-half_len, half_len, n_pts)
    k = np.pi / half_len
    yc = amp * np.sin(k * xs)
    dy = amp * k * np.cos(k * xs)
    norm = np.sqrt(1.0 + dy ** 2)
    nx, ny = -dy / norm, 1.0 / norm

    top = list(zip(xs + tube_r * nx, yc + tube_r * ny))
    theta_r0 = np.arctan2(ny[-1], nx[-1])
    ang_r = np.linspace(theta_r0, theta_r0 - np.pi, n_cap)
    cap_r = [(xs[-1] + tube_r * np.cos(a), yc[-1] + tube_r * np.sin(a)) for a in ang_r]
    bot = list(zip(reversed(xs - tube_r * nx), reversed(yc - tube_r * ny)))
    theta_l0 = np.arctan2(-ny[0], -nx[0])
    ang_l = np.linspace(theta_l0, theta_l0 - np.pi, n_cap)
    cap_l = [(xs[0] + tube_r * np.cos(a), yc[0] + tube_r * np.sin(a)) for a in ang_l]
    return top + cap_r + bot + cap_l


def _fusiform_pts(half_len=0.088, half_w=0.030, n_pts=20):
    xs = np.linspace(-half_len, half_len, n_pts)
    ys_top = half_w * np.sqrt(np.maximum(0.0, 1.0 - (xs / half_len) ** 2)) * (1.0 - 0.15 * (xs / half_len) ** 2)
    top = list(zip(xs, ys_top))
    bot = list(zip(reversed(xs), reversed(-ys_top)))
    return top + bot


def draw_bacterium(ax, x, y, species_idx, angle_deg=0.0, scale=1.0, zorder=4):
    """Draw a distinct bacteria morphotype per species (bacillus, spirillum, diplococcus, vibrio, fusiform)."""
    idx = species_idx % len(CELL_COLS)
    col = CELL_COLS[idx]
    kw = dict(facecolor=col, edgecolor="#FFFFFF", lw=0.6, alpha=0.95, zorder=zorder)

    if idx == 0:
        pts = _capsule_pts(0.052 * scale, 0.027 * scale)
        ax.add_patch(Polygon(_rot_trans(pts, x, y, angle_deg), closed=True, **kw))
    elif idx == 1:
        pts = _spirillum_pts(half_len=0.078 * scale, amp=0.025 * scale, tube_r=0.020 * scale)
        ax.add_patch(Polygon(_rot_trans(pts, x, y, angle_deg), closed=True, **kw))
    elif idx == 2:
        d = 0.028 * scale
        r = 0.032 * scale
        for (px, py) in _rot_trans([(-d, 0.0), (d, 0.0)], x, y, angle_deg):
            ax.add_patch(Circle((px, py), r, **kw))
    elif idx == 3:
        pts = _curved_rod_pts(arc_r=0.125 * scale, span_deg=38.0, tube_r=0.026 * scale)
        ax.add_patch(Polygon(_rot_trans(pts, x, y, angle_deg), closed=True, **kw))
    else:
        pts = _fusiform_pts(half_len=0.082 * scale, half_w=0.031 * scale)
        ax.add_patch(Polygon(_rot_trans(pts, x, y, angle_deg), closed=True, **kw))


def scatter_cells(ax, pts, cols=None, radius=0.058, scale=None, angles=None, zorder=4, rng_local=None):
    if scale is None:
        scale = radius / 0.056
    if rng_local is None:
        rng_local = np.random.default_rng(13)
    for i, (x, y) in enumerate(pts):
        ang = angles[i] if angles is not None else float(rng_local.uniform(0, 180))
        draw_bacterium(ax, x, y, i, angle_deg=ang, scale=scale, zorder=zorder)


def draw_bead(ax, cx, cy, r=0.28, colonized=True, picked=False, n_cells=7, cell_radius=0.044, zorder=3.6, rng_local=None):
    if rng_local is None:
        rng_local = np.random.default_rng(7)
    fc = C_BEAD_COL if colonized else C_BEAD_FRESH
    ec = C_RED if picked else (C_BEAD_EDGE if colonized else C_BEAD_FRESH_EC)
    lw = 2.4 if picked else 1.8
    ax.add_patch(Circle((cx, cy), r, facecolor=fc, edgecolor=ec, lw=lw, alpha=0.96, zorder=zorder))
    ax.add_patch(Circle((cx - r * 0.28, cy + r * 0.28), r * 0.22, facecolor="#FFFFFF", edgecolor="none", alpha=0.45, zorder=zorder + 0.1))

    if colonized:
        ang = np.linspace(0, 2 * np.pi, n_cells - 1, endpoint=False) + rng_local.uniform(-0.18, 0.18, n_cells - 1)
        rad = rng_local.uniform(r * 0.34, r * 0.56, n_cells - 1)
        pts = [(cx + d * np.cos(a), cy + d * np.sin(a)) for d, a in zip(rad, ang)] + [(cx, cy)]
        scatter_cells(ax, pts, radius=cell_radius, zorder=zorder + 0.3, rng_local=rng_local)


def draw_dashed_arrow(ax, p1, p2, color, lw=2.2, rad=0.0, head_length=0.55, head_width=0.36, mutation_scale=11, zorder=6.0):
    x0, y0 = p1
    x1, y1 = p2
    dx, dy = x1 - x0, y1 - y0
    cx = 0.5 * (x0 + x1) + rad * dy
    cy = 0.5 * (y0 + y1) - rad * dx
    ts = np.linspace(0.0, 0.90, 60)
    bx = (1 - ts) ** 2 * x0 + 2 * (1 - ts) * ts * cx + ts ** 2 * x1
    by = (1 - ts) ** 2 * y0 + 2 * (1 - ts) * ts * cy + ts ** 2 * y1
    ax.plot(bx, by, color=color, lw=lw, ls="--", solid_capstyle="butt", zorder=zorder)
    t_tip = 0.86
    tx = (1 - t_tip) ** 2 * x0 + 2 * (1 - t_tip) * t_tip * cx + t_tip ** 2 * x1
    ty = (1 - t_tip) ** 2 * y0 + 2 * (1 - t_tip) * t_tip * cy + t_tip ** 2 * y1
    ax.add_patch(FancyArrowPatch(
        (tx, ty), (x1, y1),
        arrowstyle=f"-|>,head_length={head_length},head_width={head_width}",
        color=color, lw=lw, ls="-", mutation_scale=mutation_scale,
        shrinkA=0, shrinkB=0, zorder=zorder + 0.1
    ))


def draw_barplot_icon(ax, cx, cy, bar_colors, zorder=6):
    """Draw a 4-bar relative abundance sequencing readout icon."""
    heights = [0.28, 0.43, 0.18, 0.34]
    w = 0.115
    gap = 0.040
    x0 = cx - (len(heights) * w + (len(heights) - 1) * gap) / 2.0
    for i, (h, col) in enumerate(zip(heights, bar_colors)):
        bx = x0 + i * (w + gap)
        ax.add_patch(Polygon(
            [(bx, cy), (bx + w, cy), (bx + w, cy + h), (bx, cy + h)],
            closed=True, facecolor=col, edgecolor="none", alpha=0.92, zorder=zorder
        ))
    ax.plot([x0 - 0.045, x0 + len(heights) * w + (len(heights) - 1) * gap + 0.045], [cy, cy],
            color=C_SUB, lw=1.4, zorder=zorder + 0.1)


def draw_combined_schematic(ax):
    """Render both the passage-transfer vessels (top) and reaction/sequencing card (bottom) on one square-like canvas."""
    rng_t = np.random.default_rng(7)
    rng_r = np.random.default_rng(19)

    ax.set_facecolor("white")
    ax.set_xlim(1.70, 12.35)
    ax.set_ylim(-0.96, 9.25)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    # =========================================================================
    # TOP: Serial-Passage Vessels & Bead/Liquid Carryover
    # =========================================================================
    t1_x, t2_x = 3.42, 10.58
    yb, w, h, lh = 3.85, 2.72, 4.30, 2.95  # y_top = 8.15, y_liq = 6.80; inner gap = 4.44
    r_bead = 0.31

    # LEFT VESSEL: End of Passage m
    draw_test_tube(ax, t1_x, yb, w, h, lh)
    ax.text(t1_x, 8.76, "End of Passage $m$", ha="center", va="center", fontsize=16.0, fontweight="bold", color=C_TEXT)

    sup1_pts = [
        (t1_x - 0.80, 6.56), (t1_x - 0.10, 6.44), (t1_x + 0.68, 6.52), (t1_x + 0.92, 6.16),
        (t1_x - 0.60, 6.06), (t1_x + 0.24, 5.98), (t1_x - 0.86, 5.64), (t1_x + 0.82, 5.60),
        (t1_x,        5.50)
    ]
    scatter_cells(ax, sup1_pts, radius=0.056, zorder=3.4)

    res1_pts = [(t1_x - 0.48, 6.32), (t1_x + 0.62, 5.90), (t1_x - 0.30, 5.68)]
    for rx, ry in res1_pts:
        ax.scatter([rx], [ry], marker="D", s=46, facecolor="#F5B041", edgecolor=C_GOLD, lw=0.9, alpha=0.92, zorder=3.2)

    beads1 = [
        (t1_x - 0.66, yb + 0.72),
        (t1_x,        yb + 0.52),
        (t1_x + 0.66, yb + 0.72),
        (t1_x - 0.35, yb + 1.28),
        (t1_x + 0.35, yb + 1.28),  # picked bead
    ]
    for i, (bx, by) in enumerate(beads1):
        draw_bead(ax, bx, by, r=r_bead, colonized=True, picked=(i == 4), cell_radius=0.045, zorder=3.6, rng_local=rng_t)

    # CENTER TRANSFER
    mid_x = 7.00
    mid_bx, mid_by = mid_x, 6.72
    draw_bead(ax, mid_bx, mid_by, r=r_bead, colonized=True, picked=True, cell_radius=0.045, zorder=6, rng_local=rng_t)

    ax.plot([mid_bx - 0.36, mid_bx - 0.13, mid_bx], [mid_by + 0.10, 7.20, 7.45], color=C_TUBE, lw=2.6, solid_capstyle="round", zorder=7)
    ax.plot([mid_bx + 0.36, mid_bx + 0.13, mid_bx], [mid_by + 0.10, 7.20, 7.45], color=C_TUBE, lw=2.6, solid_capstyle="round", zorder=7)
    ax.text(mid_x, 7.90, "Transfer 1 of 5\nbeads", ha="center", va="center", fontsize=13.8, fontweight="bold", color=C_RED, linespacing=1.12, zorder=7)

    draw_dashed_arrow(
        ax, (beads1[4][0] + 0.15, beads1[4][1] + 0.27), (mid_bx - 0.34, mid_by - 0.03),
        color=C_RED, lw=2.3, rad=-0.20, head_length=0.58, head_width=0.38, mutation_scale=12, zorder=5.5
    )
    draw_dashed_arrow(
        ax, (mid_bx + 0.34, mid_by - 0.03), (t2_x - 0.35, yb + 1.62),
        color=C_RED, lw=2.3, rad=-0.20, head_length=0.58, head_width=0.38, mutation_scale=12, zorder=5.5
    )

    ax.text(mid_x, 5.44, "Biofilm carryover (20%)", ha="center", va="center", fontsize=13.2, fontweight="bold", color=C_BEAD_EDGE, zorder=6)
    ax.annotate("", xy=(9.00, 5.04), xytext=(5.00, 5.04),
                arrowprops=dict(arrowstyle="-|>,head_width=0.36,head_length=0.54", color=C_TEAL, lw=2.4), zorder=5)
    ax.text(mid_x, 4.62, "Liquid carryover ($1:30$)", ha="center", va="center", fontsize=13.2, fontweight="bold", color=C_TEAL, zorder=6)

    # RIGHT VESSEL: Start of Passage m+1
    draw_test_tube(ax, t2_x, yb, w, h, lh)
    ax.text(t2_x, 8.76, "Start of Passage $m+1$", ha="center", va="center", fontsize=16.0, fontweight="bold", color=C_TEXT)

    res2_pts = [
        (t2_x - 0.90, 6.54), (t2_x - 0.22, 6.60), (t2_x + 0.48, 6.50), (t2_x + 0.92, 6.24),
        (t2_x - 0.66, 6.10), (t2_x + 0.08, 6.14), (t2_x + 0.72, 5.90),
        (t2_x - 0.88, 5.60), (t2_x - 0.14, 5.68), (t2_x + 0.56, 5.52),
    ]
    for rx, ry in res2_pts:
        ax.scatter([rx], [ry], marker="D", s=46, facecolor="#F5B041", edgecolor=C_GOLD, lw=0.9, alpha=0.95, zorder=3.2)

    beads2 = [
        (t2_x - 0.66, yb + 0.72),
        (t2_x,        yb + 0.52),
        (t2_x + 0.66, yb + 0.72),
        (t2_x - 0.35, yb + 1.28),
        (t2_x + 0.35, yb + 1.28),
    ]
    for i, (bx, by) in enumerate(beads2):
        is_tr = (i == 3)
        draw_bead(ax, bx, by, r=r_bead, colonized=is_tr, picked=is_tr, cell_radius=0.045, zorder=3.6, rng_local=rng_t)

    ax.text(
        t2_x, 7.46,
        "Fresh Broth $R_0$\n+ 4 Fresh Beads",
        ha="center", va="center", fontsize=12.0, fontweight="bold", color=C_SUB,
        linespacing=1.25, zorder=6
    )

    # =========================================================================
    # BOTTOM: Compact Compartment Exchange & Sequencing Reaction Panel
    # =========================================================================
    ax.add_patch(FancyBboxPatch(
        (1.94, -0.82), 10.12, 4.18,
        boxstyle="round,pad=0.06,rounding_size=0.16",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.2, zorder=0.5
    ))

    cx_sup = 4.44
    cx_bead = 9.76
    y_obj = 1.44

    # Left: Liquid Supernatant Box
    ax.text(cx_sup, 3.02, "Liquid Supernatant", ha="center", va="center", fontsize=14.8, fontweight="bold", color=C_TEAL, zorder=7)
    ax.text(cx_sup, 2.48, "Bacteria $N_i^{(s)}$\nResources $R_k$", ha="center", va="center", fontsize=13.0, fontweight="normal", color=C_TEAL, linespacing=1.18, zorder=7)

    box_w, box_h = 2.02, 1.02
    ax.add_patch(FancyBboxPatch(
        (cx_sup - box_w / 2.0, y_obj - box_h / 2.0), box_w, box_h,
        boxstyle="round,pad=0.02,rounding_size=0.13",
        facecolor=C_LIQUID, edgecolor=C_TEAL, lw=2.2, alpha=0.92, zorder=3
    ))

    box_cells = [
        (cx_sup - 0.64, y_obj + 0.22), (cx_sup - 0.14, y_obj + 0.26), (cx_sup + 0.44, y_obj + 0.25),
        (cx_sup + 0.68, y_obj - 0.10), (cx_sup + 0.10, y_obj - 0.06), (cx_sup - 0.46, y_obj - 0.20),
        (cx_sup - 0.68, y_obj - 0.04), (cx_sup + 0.46, y_obj - 0.28),
    ]
    scatter_cells(ax, box_cells, CELL_COLS, radius=0.054, zorder=4)

    box_res = [(cx_sup - 0.32, y_obj + 0.03), (cx_sup + 0.20, y_obj + 0.12), (cx_sup + 0.02, y_obj - 0.30)]
    for rx, ry in box_res:
        ax.scatter([rx], [ry], marker="D", s=42, facecolor="#F5B041", edgecolor=C_GOLD, lw=0.9, alpha=0.92, zorder=3.8)

    # Right: Single Carrier Bead
    ax.text(cx_bead, 3.02, "Carrier Bead", ha="center", va="center", fontsize=14.8, fontweight="bold", color=C_BEAD_EDGE, zorder=7)
    ax.text(cx_bead, 2.62, "Bacteria $N_i^{(c)}$", ha="center", va="center", fontsize=13.0, fontweight="normal", color=C_BEAD_EDGE, zorder=7)
    draw_bead(ax, cx_bead, y_obj, r=0.54, colonized=True, picked=False, n_cells=10, cell_radius=0.052, zorder=3.6, rng_local=rng_r)

    # Center: Compact Reversible Reaction Arrows
    x_left_arr = 5.95
    x_right_arr = 8.45
    cx_mid = 0.5 * (x_left_arr + x_right_arr)  # 7.20

    y_att = 1.62
    ax.annotate("", xy=(x_right_arr, y_att), xytext=(x_left_arr, y_att),
                arrowprops=dict(arrowstyle="-|>,head_width=0.34,head_length=0.50", color=C_BLUE, lw=2.4), zorder=6)
    ax.text(cx_mid, 2.30, "Attachment", ha="center", va="center", fontsize=14.5, fontweight="bold", color=C_BLUE, zorder=7)
    ax.text(cx_mid, 1.94, "$k_{\\mathrm{attach}, i}\\, N_i^{(s)}$", ha="center", va="center", fontsize=13.5, fontweight="normal", color=C_BLUE, zorder=7)

    y_det = 1.24
    ax.annotate("", xy=(x_left_arr, y_det), xytext=(x_right_arr, y_det),
                arrowprops=dict(arrowstyle="-|>,head_width=0.34,head_length=0.50", color=C_PURPLE, lw=2.4), zorder=6)
    ax.text(cx_mid, 0.90, "Detachment", ha="center", va="center", fontsize=14.5, fontweight="bold", color=C_PURPLE, zorder=7)
    ax.text(cx_mid, 0.54, "$k_{\\mathrm{shed}, i}\\, N_i^{(c)}$", ha="center", va="center", fontsize=13.5, fontweight="normal", color=C_PURPLE, zorder=7)

    # Bottom sequencing arrows & icons
    ax.annotate("", xy=(cx_sup, 0.36), xytext=(cx_sup, 0.86),
                arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.46", color=C_TEAL, lw=2.2), zorder=6)
    draw_barplot_icon(ax, cx_sup, -0.10, [C_TEAL, "#14B8A6", "#2DD4BF", C_TEAL], zorder=6)
    ax.text(cx_sup, -0.46, "Sequence\nSupernatant", ha="center", va="center", fontsize=13.8, fontweight="bold", color=C_TEAL, linespacing=1.12, zorder=7)

    ax.annotate("", xy=(cx_bead, 0.36), xytext=(cx_bead, 0.86),
                arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.46", color=C_BEAD_EDGE, lw=2.2), zorder=6)
    draw_barplot_icon(ax, cx_bead, -0.10, [C_BEAD_EDGE, "#E67E22", "#F39C12", C_BEAD_EDGE], zorder=6)
    ax.text(cx_bead, -0.46, "Sequence\nBeads", ha="center", va="center", fontsize=13.8, fontweight="bold", color=C_BEAD_EDGE, linespacing=1.12, zorder=7)


def main():
    fig, ax = plt.subplots(figsize=(7.9, 6.6), dpi=300)
    fig.patch.set_facecolor("white")
    draw_combined_schematic(ax)

    out_paper = os.path.join(FIG_DIR, "Pollard_Metacommunity_Schematic_Mockup.png")
    out_art = os.path.join(ARTIFACT_DIR, "Pollard_Metacommunity_Schematic_Mockup.png")
    plt.savefig(out_paper, dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.savefig(out_art, dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close()
    print(f"Saved standardized schematic mockup to:\n  - {out_paper}\n  - {out_art}")


if __name__ == "__main__":
    main()
