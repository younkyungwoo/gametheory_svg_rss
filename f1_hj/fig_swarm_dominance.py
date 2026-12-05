"""Intro figure: Guard dominance regions with 2 Strikers vs 5 Guards (rho = 5/6, d_c = 0.25 m).

Two panels, same scene. Panel (a) is drawn for Striker 1, panel (b) for Striker 2 (the regions depend on
which Striker they are computed against):
  blue  = union over Guards i of Omega_G(p_S, p_Gi) = {p : |p - p_Gi| - d_c <= rho |p - p_S|}
  orange wedge = straight segments from p_S to the target that avoid every Omega_G (Prop. 1: a clear path)
Guards massed against Striker 2 leave a gap that Striker 1 can fly through.

    python fig_swarm_dominance.py            # -> out/fig_swarm_dominance.{pdf,png}
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
RHO, DC, RP, HALF = 5 / 6, 0.25, 1.0, 5.0

# scene (found by search: Striker 2 fully blocked, Striker 1 has a clear wedge)
GUARDS = np.array([[-0.35, 3.12], [2.21, -1.90], [0.81, 2.60], [2.59, 1.50], [2.75, -0.51]])
STRIKERS = np.array([[-2.5, 2.3], [3.9, -1.0]])

BG, ARENA, GRID = "#0b1530", "#0f1f3b", "#1a2d4f"
C_TXT, C_PORT = "#d7deea", "#f2c14e"
C_S, C_G = "#ff8a50", "#5ec8ff"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "pdf.fonttype": 42})


def omega_union(P, pS):
    """P (...,2) -> bool, inside some Guard's Omega_G w.r.t. Striker at pS."""
    dS = np.linalg.norm(P - pS, axis=-1)
    return np.any([np.linalg.norm(P - g, axis=-1) - DC <= RHO * dS for g in GUARDS], axis=0)


def clear_targets(pS, n_t=1440, n_s=600):
    th = np.linspace(0, 2 * np.pi, n_t, endpoint=False)
    T = RP * np.c_[np.cos(th), np.sin(th)]
    s = np.linspace(0, 1, n_s)
    seg = pS + s[None, :, None] * (T[:, None, :] - pS)
    ok = ~np.any(omega_union(seg, pS), axis=1)
    return T, ok


def runs(ok):
    """Contiguous True runs on a circular boolean array -> list of index arrays."""
    n = len(ok)
    if ok.all():
        return [np.arange(n)]
    start = int(np.argmin(ok))                 # rotate so we start on a False
    idx = (np.arange(n) + start) % n
    out, cur = [], []
    for i in idx:
        if ok[i]:
            cur.append(i)
        elif cur:
            out.append(np.array(cur)); cur = []
    if cur:
        out.append(np.array(cur))
    return out


def quad(ax, p, color, size=0.32, alpha=1.0, z=8):
    for r, a in [(0.75, 0.06), (0.55, 0.10), (0.4, 0.14)]:
        ax.add_patch(Circle(p, r, fc=color, ec="none", alpha=a * alpha, zorder=z))
    d = size * 0.62
    for sx in (-1, 1):
        for sy in (-1, 1):
            c = (p[0] + sx * d, p[1] + sy * d)
            ax.plot([p[0], c[0]], [p[1], c[1]], color=color, lw=0.9, alpha=alpha, zorder=z + 1)
            ax.add_patch(Circle(c, size * 0.42, fill=False, ec=color, lw=0.9, alpha=alpha, zorder=z + 1))
    ax.add_patch(Circle(p, size * 0.18, fc=BG, ec=color, lw=0.9, alpha=alpha, zorder=z + 2))


def pill(ax, xy, text, color):
    ax.text(*xy, text, color=color, fontsize=7.5, ha="left", va="center", zorder=12,
            bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.8", fc=BG, ec=color, lw=0.8, alpha=0.9))


def panel(ax, k, title, note, lab_S, lab_G):
    ax.set_facecolor(BG)
    arena = FancyBboxPatch((-HALF, -HALF), 2 * HALF, 2 * HALF, boxstyle="round,pad=0,rounding_size=0.35",
                           fc=ARENA, ec="#2a3d63", lw=0.8, zorder=0)
    ax.add_patch(arena)
    for v in np.arange(-4, 5):
        ax.plot([v, v], [-HALF, HALF], color=GRID, lw=0.4, zorder=1)
        ax.plot([-HALF, HALF], [v, v], color=GRID, lw=0.4, zorder=1)
    pS = STRIKERS[k]
    # Guard dominance regions w.r.t. this Striker
    xs = np.linspace(-HALF, HALF, 801)
    X, Y = np.meshgrid(xs, xs)
    U = omega_union(np.stack([X, Y], -1), pS).astype(float)
    cf = ax.contourf(X, Y, U, levels=[0.5, 1.5], colors=[C_G], alpha=0.16, zorder=2)
    cl = ax.contour(X, Y, U, levels=[0.5], colors=[C_G], linewidths=1.0, alpha=0.9, zorder=3)
    for c in (cf, cl):
        c.set_clip_path(arena)
    # clear straight paths to the target
    T, ok = clear_targets(pS)
    for r in runs(ok):
        poly = np.vstack([pS, T[r]])
        ax.add_patch(Polygon(poly, closed=True, fc=C_S, ec="none", alpha=0.35, zorder=4))
        for e in (r[0], r[-1]):
            ax.plot([pS[0], T[e, 0]], [pS[1], T[e, 1]], color=C_S, lw=1.2, zorder=5)
    # target
    for rr, a in [(RP * 1.25, 0.05), (RP * 1.1, 0.08)]:
        ax.add_patch(Circle((0, 0), rr, fc=C_PORT, ec="none", alpha=a, zorder=5))
    ax.add_patch(Circle((0, 0), RP, fc=C_PORT, alpha=0.10, ec="none", zorder=5))
    ax.add_patch(Circle((0, 0), RP, fill=False, ec=C_PORT, lw=1.1, ls=(0, (4, 3)), zorder=6))
    ax.text(0, 0, r"$\mathcal{T}$", color=C_PORT, ha="center", va="center", fontsize=10, zorder=6)
    # agents
    for g in GUARDS:
        quad(ax, g, C_G)
    for j, s in enumerate(STRIKERS):
        quad(ax, s, C_S, alpha=1.0 if j == k else 0.35)
        ax.text(s[0], s[1] - 0.62, f"$S_{j + 1}$", color=C_S, alpha=1.0 if j == k else 0.45,
                ha="center", va="top", fontsize=8, zorder=9)
    pill(ax, (-4.7, -4.45), note, C_S if ok.any() else C_G)
    ax.text(*lab_S, r"$\Omega_S$", color=C_S, fontsize=10, ha="center", va="center", zorder=7)
    ax.text(*lab_G, r"$\bigcup_i\,\Omega_G(p_S, p_{G_i})$", color=C_G, fontsize=8.5, ha="center", va="center", zorder=7)
    ax.set_xlim(-HALF - 0.1, HALF + 0.1); ax.set_ylim(-HALF - 0.1, HALF + 0.1)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, color=C_TXT, fontsize=8.5, pad=3)
    return ok.mean()


def main():
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.55), facecolor=BG)
    f1 = panel(axs[0], 0, r"(a) $\Omega_G$ w.r.t. Striker $S_1$", "gap: a clear straight path to $\\mathcal{T}$",
               lab_S=(-3.6, -0.6), lab_G=(1.9, -3.9))
    f2 = panel(axs[1], 1, r"(b) $\Omega_G$ w.r.t. Striker $S_2$", "Guards cover every entry",
               lab_S=(4.45, -2.6), lab_G=(-1.0, -2.6))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.01, wspace=0.04)
    for ext, kw in (("pdf", dict(dpi=600)), ("png", dict(dpi=300))):
        fig.savefig(os.path.join(OUT, f"fig_swarm_dominance.{ext}"), facecolor=BG, **kw)
    print(f"clear fraction of the target boundary: S1 {f1:.3f}, S2 {f2:.3f}")


if __name__ == "__main__":
    main()
