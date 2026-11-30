"""
Generate Publication Architecture Schematic for the Physical Consumer-Resource Neural ODE.

Style & Layout:
  Two-tier horizontal layout matching the visual structure of Schematic guide.png:
    - Top banner title
    - Panel (a): Mechanistic ODE vector field computation graph f_phi(N, R) = (dN/dt, dR/dt)
                 on the left + CRM vector field & physical constraints cards on the right
    - Panel (b): Autoregressive multi-passage rollout showing serial dilution, fresh medium
                 resource reset R_0^(e), shared parameters (Theta, W, alpha), and readout loss.

Outputs:
  - Paper/figures/CRM_Neural_ODE_Schematic.png (600 dpi)
  - Paper/figures/CRM_Neural_ODE_Schematic.svg
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
FIG_DIR = os.path.join(PROJECT_ROOT, "Paper", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "axes.edgecolor": "none",
})

# Palette matched to Schematic guide.png
C_TEXT = "#182230"
C_SUB = "#475569"
C_PANEL_BG = "#FFFFFF"
C_PANEL_EC = "#94A3B8"
C_INNER_BG = "#F8FAFC"
C_INNER_EC = "#94A3B8"

C_N_FILL = "#E8F1FA"
C_N_EDGE = "#2B5B84"
C_R_FILL = "#FDF3E7"
C_R_EDGE = "#C06C16"
C_AL_FILL = "#FCEAEA"
C_AL_EDGE = "#B83B30"
C_TH_FILL = "#E6F4F1"
C_TH_EDGE = "#1E7E6C"
C_W_FILL = "#F1ECFA"
C_W_EDGE = "#5B3E96"
C_SOLVE_FILL = "#EBF2F8"
C_SOLVE_EDGE = "#335C81"
C_READ_FILL = "#EAF5EA"
C_READ_EDGE = "#2E7D32"
C_CARD_BG = "#F8FAFC"
C_CARD_EC = "#CBD5E1"
C_WIRE = "#334155"


def draw_box(
    ax, cx, cy, w, h, title=None, subtitle=None,
    fc="#FFFFFF", ec="#334155", lw=1.35, rounding=0.12,
    title_size=9.5, sub_size=7.6, bold=True,
    title_offset=0.19, sub_offset=-0.20,
    title_color=C_TEXT, sub_color=C_SUB, zorder=3,
    linestyle="-", alpha=1.0, linespacing=1.25
):
    x0, y0 = cx - w / 2.0, cy - h / 2.0
    box = FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle=f"round,pad=0,rounding_size={rounding}",
        facecolor=fc, edgecolor=ec, linewidth=lw,
        linestyle=linestyle, alpha=alpha, zorder=zorder
    )
    ax.add_patch(box)
    weight = "bold" if bold else "normal"
    if title and subtitle:
        ax.text(
            cx, cy + h * title_offset, title,
            ha="center", va="center", fontsize=title_size,
            fontweight=weight, color=title_color, zorder=zorder + 1
        )
        ax.text(
            cx, cy + h * sub_offset, subtitle,
            ha="center", va="center", fontsize=sub_size,
            color=sub_color, zorder=zorder + 1, linespacing=linespacing
        )
    elif title:
        ax.text(
            cx, cy, title,
            ha="center", va="center", fontsize=title_size,
            fontweight=weight, color=title_color, zorder=zorder + 1, linespacing=linespacing
        )
    return box


def draw_circle_op(ax, cx, cy, r, symbol, fc="#FFFFFF", ec=C_WIRE, lw=1.45, fontsize=11, zorder=5):
    circ = Circle((cx, cy), r, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
    ax.add_patch(circ)
    ax.text(
        cx, cy - 0.005, symbol,
        ha="center", va="center", fontsize=fontsize,
        fontweight="bold", color=C_TEXT, zorder=zorder + 1
    )
    return circ


def draw_poly_arrow(
    ax, pts, color=C_WIRE, lw=1.35, ls="-",
    arrow=True, head_length=0.55, head_width=0.36,
    mutation_scale=10.0, zorder=2.8, halo=False
):
    # Note: in FancyArrowPatch, head_length and head_width scale with mutation_scale (~5.5pt x 3.6pt here)
    if halo and len(pts) >= 2:
        xs_all = [p[0] for p in pts]
        ys_all = [p[1] for p in pts]
        ax.plot(xs_all, ys_all, color=C_INNER_BG, linewidth=lw + 3.4, solid_capstyle="round", zorder=zorder - 0.2)
    if len(pts) > 2:
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, solid_capstyle="round", zorder=zorder)
    p_start, p_end = pts[-2], pts[-1]
    if arrow:
        arr = FancyArrowPatch(
            p_start, p_end,
            arrowstyle=f"-|>,head_length={head_length},head_width={head_width}",
            color=color, linewidth=lw, linestyle=ls,
            mutation_scale=mutation_scale, shrinkA=0, shrinkB=0, zorder=zorder + 0.1
        )
        ax.add_patch(arr)
    else:
        ax.plot(
            [p_start[0], p_end[0]], [p_start[1], p_end[1]],
            color=color, linewidth=lw, linestyle=ls, solid_capstyle="round", zorder=zorder
        )


def draw_double_arrow(ax, p1, p2, color=C_TH_EDGE, lw=1.25, ls="--", head_length=0.42, head_width=0.28, mutation_scale=10.0, zorder=5):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle=f"<|-|>,head_length={head_length},head_width={head_width}",
        color=color, linewidth=lw, linestyle=ls,
        mutation_scale=mutation_scale, shrinkA=0, shrinkB=0, zorder=zorder
    )
    ax.add_patch(arr)


# ==============================================================================
# Unified Canvas (16.0 x 7.55) matching wide two-tier publication proportions
# ==============================================================================
fig, ax = plt.subplots(figsize=(15.8, 7.45), dpi=300)
ax.set_xlim(0.0, 16.0)
ax.set_ylim(0.0, 7.55)
ax.axis("off")

# Top Figure Title
ax.text(
    8.0, 7.32,
    "Physical Consumer–Resource Neural ODE for Microbial Assembly",
    ha="center", va="center", fontsize=15.2, fontweight="bold", color=C_TEXT
)

# ==============================================================================
# PANEL (a): Instantaneous Mechanistic ODE Vector Field + Governing Equations
# ==============================================================================
# Outer Frame (a)
draw_box(
    ax, 8.0, 4.96, 15.62, 4.18,
    fc=C_PANEL_BG, ec=C_PANEL_EC, lw=1.25, rounding=0.18, zorder=0
)
ax.text(0.42, 6.80, "a", fontsize=13.5, fontweight="bold", ha="left", va="center", color=C_TEXT, zorder=4)
ax.text(
    0.78, 6.80,
    "Mechanistic ODE cell (vector field)   $f_{\\phi}(N, R) = (\\dot{N},\\, \\dot{R})$",
    fontsize=10.8, fontweight="bold", ha="left", va="center", color=C_TEXT, zorder=4
)

# Dashed Vector-Field Container
draw_box(
    ax, 6.70, 4.68, 9.04, 3.44,
    fc=C_INNER_BG, ec=C_INNER_EC, lw=1.15, rounding=0.16,
    linestyle="--", zorder=1
)

# Left State Input Nodes
draw_box(
    ax, 1.25, 5.48, 1.72, 0.84,
    "Species  $N(t)$", "$N \\in \\mathbb{R}_{\\geq 0}^{S}$",
    fc=C_N_FILL, ec=C_N_EDGE, lw=1.45, rounding=0.12,
    title_size=9.5, sub_size=8.0, title_offset=0.20, sub_offset=-0.21, zorder=4
)
draw_box(
    ax, 1.25, 3.66, 1.72, 0.84,
    "Resources  $R(t)$", "$R \\in \\mathbb{R}_{\\geq 0}^{K}\\ (K \\ll S)$",
    fc=C_R_FILL, ec=C_R_EDGE, lw=1.45, rounding=0.12,
    title_size=9.5, sub_size=7.6, title_offset=0.20, sub_offset=-0.21, zorder=4
)

# Operators inside Dashed Vector-Field Container
# 1. Self-limitation -diag(alpha)
draw_box(
    ax, 3.92, 5.56, 1.60, 0.60,
    "$-\\mathrm{diag}(\\alpha)$", "Self-limitation",
    fc=C_AL_FILL, ec=C_AL_EDGE, lw=1.35, rounding=0.11,
    title_size=9.2, sub_size=7.2, title_offset=0.19, sub_offset=-0.22, zorder=4
)

# 2. Tied Bipartite Weight Matrices: Theta (Growth map) & Theta^T (Uptake map)
draw_box(
    ax, 3.92, 4.78, 1.44, 0.54,
    "$\\mathbf{\\Theta}$", "Growth map",
    fc=C_TH_FILL, ec=C_TH_EDGE, lw=1.35, rounding=0.11,
    title_size=9.8, sub_size=7.1, title_offset=0.18, sub_offset=-0.23, zorder=4
)
draw_box(
    ax, 3.92, 3.66, 1.44, 0.54,
    "$\\mathbf{\\Theta}^{\\top}$", "Uptake map",
    fc=C_TH_FILL, ec=C_TH_EDGE, lw=1.35, rounding=0.11,
    title_size=9.8, sub_size=7.1, title_offset=0.18, sub_offset=-0.23, zorder=4
)

# Tied-weights indicator neatly in the vertical clear gap between y=3.93 and y=4.51
draw_double_arrow(ax, (3.44, 4.49), (3.44, 3.95), color=C_TH_EDGE, lw=1.25)
ax.text(
    3.58, 4.22,
    "Tied weights ($\\mathbf{\\Theta} \\in \\mathbb{R}_{\\geq 0}^{S \\times K}$)",
    ha="left", va="center", fontsize=6.9, style="italic", color=C_TH_EDGE, zorder=5
)

# 3. Algebraic Nodes (+, top odot, bottom odot)
draw_circle_op(ax, 5.65, 5.56, 0.21, "$+$", fc="#FFFFFF", ec=C_WIRE, fontsize=11)
draw_circle_op(ax, 6.72, 5.56, 0.21, "$\\odot$", fc="#FFFFFF", ec=C_N_EDGE, fontsize=11)
draw_circle_op(ax, 5.20, 3.66, 0.21, "$\\odot$", fc="#FFFFFF", ec=C_R_EDGE, fontsize=11)

# 4. Output Derivative & Flux Pills (right edges strictly aligned at x=10.94)
draw_box(
    ax, 9.22, 5.56, 3.44, 0.72,
    "$\\dot{N} = N \\odot (\\mathbf{\\Theta} R - \\alpha \\odot N)$",
    None,
    fc=C_N_FILL, ec=C_N_EDGE, lw=1.45, rounding=0.13,
    title_size=9.4, bold=True, zorder=4
)

draw_box(
    ax, 6.60, 3.66, 1.84, 0.50,
    "$J = R \\odot (\\mathbf{\\Theta}^{\\top} N)$",
    None,
    fc=C_W_FILL, ec=C_W_EDGE, lw=1.25, rounding=0.10,
    title_size=8.1, bold=False, zorder=4
)

draw_box(
    ax, 8.36, 3.66, 1.14, 0.56,
    "$W^{\\top} - I_K$", "Conversion",
    fc=C_W_FILL, ec=C_W_EDGE, lw=1.35, rounding=0.11,
    title_size=8.6, sub_size=6.8, title_offset=0.19, sub_offset=-0.22, zorder=4
)

draw_box(
    ax, 10.08, 3.66, 1.72, 0.58,
    "$\\dot{R} = (W^{\\top} - I_K) J$",
    None,
    fc=C_R_FILL, ec=C_R_EDGE, lw=1.45, rounding=0.12,
    title_size=8.7, bold=True, zorder=4
)

# --- Panel (a) Wiring ---
# 1. N(t) top bypass -> top odot (mass-action scaling N)
draw_poly_arrow(ax, [(1.25, 5.90), (1.25, 6.12), (6.72, 6.12), (6.72, 5.79)], color=C_N_EDGE, zorder=3)
ax.text(4.20, 6.24, "Mass-action scaling  $N$", fontsize=7.2, color=C_N_EDGE, ha="center", va="center")

# 2. N(t) -> -diag(alpha) -> (+) -> top odot -> dN/dt
draw_poly_arrow(ax, [(2.11, 5.56), (3.10, 5.56)], color=C_WIRE, zorder=3)
draw_poly_arrow(ax, [(4.72, 5.56), (5.42, 5.56)], color=C_WIRE, zorder=3)
draw_poly_arrow(ax, [(5.86, 5.56), (6.49, 5.56)], color=C_WIRE, zorder=3)
draw_poly_arrow(ax, [(6.93, 5.56), (7.48, 5.56)], color=C_N_EDGE, zorder=3)

# 3. N(t) -> Theta^T (clean vertical drop at x=2.66 down to y=3.66)
draw_poly_arrow(ax, [(2.11, 5.24), (2.66, 5.24), (2.66, 3.66), (3.18, 3.66)], color=C_WIRE, zorder=2.5)

# 4. R(t) -> Theta (horizontal bridge over x=2.66 using white halo)
draw_poly_arrow(ax, [(2.11, 3.84), (2.36, 3.84), (2.36, 4.78), (3.18, 4.78)], color=C_WIRE, zorder=3.2, halo=True)

# 5. Theta -> (+)
draw_poly_arrow(ax, [(4.64, 4.78), (5.65, 4.78), (5.65, 5.33)], color=C_TH_EDGE, zorder=3)

# 6. Theta^T -> bottom odot
draw_poly_arrow(ax, [(4.64, 3.66), (4.97, 3.66)], color=C_TH_EDGE, zorder=3)

# 7. R(t) bottom rail bypass -> bottom odot
draw_poly_arrow(ax, [(1.25, 3.24), (1.25, 3.08), (5.20, 3.08), (5.20, 3.43)], color=C_R_EDGE, zorder=3)
ax.text(3.38, 3.20, "Resource abundance  $R$", fontsize=7.2, color=C_R_EDGE, ha="center", va="center")

# 8. bottom odot -> J -> W^T - I_K -> dR/dt
draw_poly_arrow(ax, [(5.41, 3.66), (5.66, 3.66)], color=C_WIRE, zorder=3)
draw_poly_arrow(ax, [(7.52, 3.66), (7.77, 3.66)], color=C_W_EDGE, zorder=3)
draw_poly_arrow(ax, [(8.93, 3.66), (9.20, 3.66)], color=C_R_EDGE, zorder=3)

# --- Right Summary Cards inside Panel (a) ---
draw_box(
    ax, 13.52, 4.96, 4.18, 3.88,
    fc=C_CARD_BG, ec=C_CARD_EC, lw=1.2, rounding=0.14, zorder=1
)

# Section 1: Governing Equations
ax.text(11.64, 6.66, "CRM vector field", fontsize=9.8, fontweight="bold", color=C_TEXT, ha="left", va="center", zorder=4)

draw_box(
    ax, 13.52, 6.04, 3.86, 0.84,
    "$\\dfrac{dN_i}{dt} = N_i \\left(\\sum_{k=1}^{K} \\Theta_{ik} R_k - \\alpha_i N_i\\right)$",
    None,
    fc=C_N_FILL, ec="#CBD5E1", lw=0.8, rounding=0.10,
    title_size=9.0, bold=False, zorder=3
)
draw_box(
    ax, 13.52, 5.06, 3.86, 0.96,
    "$\\dfrac{dR_k}{dt} = -J_k + \\sum_{l=1}^{K} W_{lk}\\, J_l$\n$J_k = R_k \\sum_{i=1}^{S} \\Theta_{ik} N_i$",
    None,
    fc=C_R_FILL, ec="#CBD5E1", lw=0.8, rounding=0.10,
    title_size=8.4, bold=False, linespacing=1.35, zorder=3
)

# Horizontal divider
ax.plot([11.62, 15.42], [4.47, 4.47], color="#CBD5E1", lw=1.0, zorder=2)

# Section 2: Physical Constraints & Parameterization
ax.text(11.64, 4.24, "Physical constraints & scaling", fontsize=9.6, fontweight="bold", color=C_TEXT, ha="left", va="center", zorder=4)

draw_box(
    ax, 13.52, 3.58, 3.86, 1.00,
    "$\\mathbf{\\Theta} \\geq 0,\\; \\alpha > 0,\\; R_0^{(e)} > 0$\n"
    "$W_{ll} = 0,\\; W_{lk} \\geq 0,\\; \\sum_{k} W_{lk} \\leq c_w < 1$\n"
    "$O(SK)$ parameters vs. $O(S^2)$ pairwise gLV",
    None,
    fc=C_W_FILL, ec="#CBD5E1", lw=0.8, rounding=0.10,
    title_size=7.9, bold=False, linespacing=1.38, zorder=3
)


# ==============================================================================
# PANEL (b): Autoregressive Multi-Passage Serial Dilution Rollout
# ==============================================================================
# Outer Frame (b)
draw_box(
    ax, 8.0, 1.44, 15.62, 2.58,
    fc=C_PANEL_BG, ec=C_PANEL_EC, lw=1.25, rounding=0.18, zorder=0
)
ax.text(0.42, 2.49, "b", fontsize=13.5, fontweight="bold", ha="left", va="center", color=C_TEXT, zorder=4)
ax.text(
    0.78, 2.49,
    "Autoregressive multi-passage rollout: Serial dilution & compositional observation",
    fontsize=10.8, fontweight="bold", ha="left", va="center", color=C_TEXT, zorder=4
)

# Initial State Pills (Passage 1 Start)
draw_box(
    ax, 1.05, 1.71, 1.24, 0.42,
    "$N^{(1)}(0)$", None,
    fc=C_N_FILL, ec=C_N_EDGE, lw=1.35, rounding=0.10, title_size=8.8, zorder=4
)
draw_box(
    ax, 1.05, 1.15, 1.24, 0.42,
    "$R^{(1)}(0) = R_0^{(e)}$", None,
    fc=C_R_FILL, ec=C_R_EDGE, lw=1.35, rounding=0.10, title_size=8.0, zorder=4
)

def draw_passage_block(cx, label):
    draw_box(
        ax, cx, 2.06, 1.40, 0.33,
        label, None,
        fc=C_W_FILL, ec="#C4B5FD", lw=1.0, rounding=0.08, title_size=7.6, zorder=4
    )
    draw_box(
        ax, cx, 1.43, 1.40, 0.80,
        "ODE solver", "$\\mathrm{ODESolve}(f_{\\phi}, [0, \\tau])$",
        fc=C_SOLVE_FILL, ec=C_SOLVE_EDGE, lw=1.45, rounding=0.12,
        title_size=8.8, sub_size=6.8, title_offset=0.20, sub_offset=-0.20, zorder=4
    )

# Passage 1
draw_passage_block(2.68, "Passage $m=1$")
draw_poly_arrow(ax, [(1.67, 1.69), (1.96, 1.69)], color=C_WIRE, zorder=3)
draw_poly_arrow(ax, [(1.67, 1.17), (1.96, 1.17)], color=C_WIRE, zorder=3)

# State (1)(tau)
draw_box(
    ax, 4.18, 1.71, 1.04, 0.40,
    "$N^{(1)}(\\tau)$", None,
    fc=C_N_FILL, ec=C_N_EDGE, lw=1.3, rounding=0.10, title_size=8.5, zorder=4
)
draw_box(
    ax, 4.18, 1.15, 1.04, 0.40,
    "$R^{(1)}(\\tau)$", None,
    fc=C_R_FILL, ec=C_R_EDGE, lw=1.3, rounding=0.10, title_size=8.5, zorder=4
)
draw_poly_arrow(ax, [(3.38, 1.69), (3.64, 1.69)], color=C_WIRE, zorder=3)
draw_poly_arrow(ax, [(3.38, 1.17), (3.64, 1.17)], color=C_WIRE, zorder=3)

# Dilution & Media Reset Box
draw_box(
    ax, 5.98, 1.43, 2.04, 0.98,
    "Dilution & reset",
    "$N^{(m+1)}(0) = \\eta N^{(m)}(\\tau)$\n$R^{(m+1)}(0) = \\eta R^{(m)}(\\tau) + (1{-}\\eta) R_0^{(e)}$",
    fc=C_READ_FILL, ec=C_READ_EDGE, lw=1.45, rounding=0.12,
    title_size=8.6, sub_size=6.3, title_offset=0.31, sub_offset=-0.16, linespacing=1.32, zorder=4
)
draw_poly_arrow(ax, [(4.70, 1.69), (4.95, 1.69)], color=C_WIRE, zorder=3)
draw_poly_arrow(ax, [(4.70, 1.17), (4.95, 1.17)], color=C_WIRE, zorder=3)

# Passage 2
draw_passage_block(7.92, "Passage $m=2$")
draw_poly_arrow(ax, [(6.99, 1.69), (7.20, 1.69)], color=C_WIRE, zorder=3)
draw_poly_arrow(ax, [(6.99, 1.17), (7.20, 1.17)], color=C_WIRE, zorder=3)

# State (2)(tau)
draw_box(
    ax, 9.38, 1.71, 1.00, 0.40,
    "$N^{(2)}(\\tau)$", None,
    fc=C_N_FILL, ec=C_N_EDGE, lw=1.3, rounding=0.10, title_size=8.4, zorder=4
)
draw_box(
    ax, 9.38, 1.15, 1.00, 0.40,
    "$R^{(2)}(\\tau)$", None,
    fc=C_R_FILL, ec=C_R_EDGE, lw=1.3, rounding=0.10, title_size=8.4, zorder=4
)
draw_poly_arrow(ax, [(8.62, 1.69), (8.86, 1.69)], color=C_WIRE, zorder=3)
draw_poly_arrow(ax, [(8.62, 1.17), (8.86, 1.17)], color=C_WIRE, zorder=3)

# Ellipsis between Passage 2 and Passage M (two clean channels matching state pairs)
draw_poly_arrow(ax, [(9.88, 1.69), (10.08, 1.69)], color=C_WIRE, arrow=False, zorder=3)
draw_poly_arrow(ax, [(9.88, 1.17), (10.08, 1.17)], color=C_WIRE, arrow=False, zorder=3)
ax.text(10.30, 1.43, "$\\cdots$", fontsize=16.0, fontweight="bold", ha="center", va="center", color=C_TEXT)
draw_poly_arrow(ax, [(10.52, 1.69), (10.74, 1.69)], color=C_WIRE, zorder=3)
draw_poly_arrow(ax, [(10.52, 1.17), (10.74, 1.17)], color=C_WIRE, zorder=3)

# Passage M
draw_passage_block(11.46, "Passage $m=M$")

# State (M)(tau)
draw_box(
    ax, 12.90, 1.71, 1.04, 0.40,
    "$N^{(M)}(\\tau)$", None,
    fc=C_N_FILL, ec=C_N_EDGE, lw=1.3, rounding=0.10, title_size=8.3, zorder=4
)
draw_box(
    ax, 12.90, 1.15, 1.04, 0.40,
    "$R^{(M)}(\\tau)$", None,
    fc=C_R_FILL, ec=C_R_EDGE, lw=1.3, rounding=0.10, title_size=8.3, zorder=4
)
draw_poly_arrow(ax, [(12.16, 1.69), (12.36, 1.69)], color=C_WIRE, zorder=3)
draw_poly_arrow(ax, [(12.16, 1.17), (12.36, 1.17)], color=C_WIRE, zorder=3)

# Compositional Readout & Simplex KL Loss Box (far right)
draw_box(
    ax, 14.62, 1.43, 2.04, 1.38,
    "Readout & Loss",
    "$\\hat{y}_i^{(m)} = \\dfrac{N_i^{(m)}(\\tau)}{\\sum_j N_j^{(m)}(\\tau)}$\n"
    "$\\mathcal{L}_{\\mathrm{KL}}$ / $\\mathcal{L}_{\\mathrm{GKL}}(y, \\hat{y})$",
    fc=C_READ_FILL, ec=C_READ_EDGE, lw=1.45, rounding=0.12,
    title_size=8.6, sub_size=6.9, title_offset=0.35, sub_offset=-0.12, linespacing=1.42, zorder=4
)
draw_poly_arrow(ax, [(13.42, 1.71), (13.58, 1.71)], color=C_WIRE, zorder=3)

# Bottom Serial-Passaging Recurrence Feedback Bar (single clean loop with double arrowheads)
draw_poly_arrow(
    ax,
    [(12.90, 0.93), (12.90, 0.56), (5.98, 0.56), (5.98, 0.92)],
    color=C_W_EDGE, lw=1.45, arrow=True, head_length=0.55, head_width=0.36, zorder=3
)
draw_poly_arrow(
    ax,
    [(12.90, 0.72), (12.90, 0.93)],
    color=C_W_EDGE, lw=1.45, arrow=True, head_length=0.55, head_width=0.36, zorder=3
)
draw_box(
    ax, 9.44, 0.56, 4.90, 0.36,
    "Serial dilution recurrence  (shared $\\mathbf{\\Theta},\\, W,\\, \\alpha$ across passages)",
    None,
    fc=C_W_FILL, ec=C_W_EDGE, lw=1.2, rounding=0.16,
    title_size=7.8, title_color=C_W_EDGE, zorder=5
)

out_png = os.path.join(FIG_DIR, "CRM_Neural_ODE_Schematic.png")
out_svg = os.path.join(FIG_DIR, "CRM_Neural_ODE_Schematic.svg")
plt.savefig(out_png, dpi=600, bbox_inches="tight", pad_inches=0.08)
plt.savefig(out_svg, bbox_inches="tight", pad_inches=0.08)
print(f"Saved:\n  - {out_png}\n  - {out_svg}")
