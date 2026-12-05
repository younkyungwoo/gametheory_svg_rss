"""Fig. 1 (teaser): 2 fast Strikers vs 5 slow Guards, dominance regions, coalition blocking, 1-for-1 attrition.

Exact T0 geometry at an illustrative rho = 0.5 (d_c = 0.25 m, target radius 1 m); at rho = 5/6 the regions
cover most of the arena and the picture is unreadable. Each Guard's dominance region
    Omega_G(p_S, p_G) = {p : |p - p_G| - d_c <= rho |p - p_S|}
is drawn with respect to the Striker the Guard is assigned to (dotted lines). The red wedge is the set of
straight paths from S1 to the target that avoid every Guard's region (computed against all five Guards):
by Prop. 1, S1 wins by flying any of them. S2 has no such path: each of G1, G2 alone leaves part of the target
open, but their union covers it (a coalition).

    python fig_swarm_dominance.py    # -> out/fig_swarm_dominance{,_DI}.{pdf,png} (Strikers/Guards, intruders/defenders)
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
RHO, DC, RP, HALF = 0.5, 0.25, 1.0, 5.0

# scene found by search: G1 or G2 alone leaves 38 % of the target boundary open to S2, together 0 %;
# S1 has a clear wedge (24 % of the boundary) against all five Guards
S = {"S1": np.array([-3.56, 1.38]), "S2": np.array([4.32, -0.25])}
G = {"G1": np.array([2.90, 0.81]), "G2": np.array([3.06, -1.05]),
     "G3": np.array([-2.07, 2.00]), "G4": np.array([-3.22, -0.40]), "G5": np.array([0.68, -2.45])}
ASSIGN = {"G1": "S2", "G2": "S2", "G3": "S1", "G4": "S1"}            # G5: unassigned reserve
# two namings: the Extended Abstract (Strikers/Guards) and the Redraft (intruders/defenders)
NAMES = {"SG": dict(S="S", G="G", Om=r"\Omega_G", att="Striker", att_pl="Strikers", dfn="Guard", dfn_pl="Guards",
                    capture="collision"),
         "DI": dict(S="I", G="D", Om=r"\Omega_D", att="intruder", att_pl="Intruders", dfn="defender", dfn_pl="Defenders",
                    capture="capture")}

C_S, C_G, C_PORT, C_PORT_EDGE = "#d1495b", "#1f4e9c", "#ffd166", "#b8860b"
C_TXT = "#222222"
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8, "pdf.fonttype": 42})


def omega(P, pS, pG):
    return np.linalg.norm(P - pG, axis=-1) - DC <= RHO * np.linalg.norm(P - pS, axis=-1)


def clear_targets(pS, n_t=1440, n_s=600):
    th = np.linspace(0, 2 * np.pi, n_t, endpoint=False)
    T = RP * np.c_[np.cos(th), np.sin(th)]
    s = np.linspace(0, 1, n_s)
    seg = pS + s[None, :, None] * (T[:, None, :] - pS)
    blocked = np.zeros(seg.shape[:2], bool)
    for g in G.values():
        blocked |= omega(seg, pS, g)
    return T, ~blocked.any(axis=1)


def runs(ok):
    n = len(ok)
    if ok.all():
        return [np.arange(n)]
    idx = (np.arange(n) + int(np.argmin(ok))) % n
    out, cur = [], []
    for i in idx:
        if ok[i]:
            cur.append(i)
        elif cur:
            out.append(np.array(cur)); cur = []
    if cur:
        out.append(np.array(cur))
    return out


def quad(ax, p, color, size=0.30, z=8):
    d = size * 0.62
    ax.add_patch(Circle(p, size * 1.25, fc="white", ec="none", zorder=z))      # knock out what is underneath
    for sx in (-1, 1):
        for sy in (-1, 1):
            c = (p[0] + sx * d, p[1] + sy * d)
            ax.plot([p[0], c[0]], [p[1], c[1]], color=color, lw=0.9, zorder=z + 1)
            ax.add_patch(Circle(c, size * 0.42, fill=False, ec=color, lw=0.9, zorder=z + 1))
    ax.add_patch(Circle(p, size * 0.18, fc="white", ec=color, lw=0.9, zorder=z + 2))


def arrow(ax, p, q, color, lw=1.3, z=7):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=color, lw=lw, zorder=z,
                                 shrinkA=0, shrinkB=0))


def callout(ax, xy_text, xy_point, text, color):
    ax.annotate(text, xy=xy_point, xytext=xy_text, ha="left", va="center", fontsize=7.6, color=C_TXT, zorder=12,
                annotation_clip=False,
                bbox=dict(boxstyle="round,pad=0.4,rounding_size=0.6", fc="white", ec=color, lw=0.9),
                arrowprops=dict(arrowstyle="-", color=color, lw=0.8, shrinkA=0, shrinkB=2))


def main(naming="SG"):
    n = NAMES[naming]
    fig, ax = plt.subplots(figsize=(7.0, 3.55))
    arena = FancyBboxPatch((-HALF, -HALF), 2 * HALF, 2 * HALF, boxstyle="round,pad=0,rounding_size=0.3",
                           fc="white", ec="black", lw=0.8, zorder=0)
    ax.add_patch(arena)
    for v in np.arange(-4, 5):
        for xy in (([v, v], [-HALF, HALF]), ([-HALF, HALF], [v, v])):
            ax.plot(*xy, color="#ececec", lw=0.4, zorder=1)[0].set_clip_path(arena)

    # Guard dominance regions, each w.r.t. its assigned Striker
    xs = np.linspace(-HALF, HALF, 801)
    X, Y = np.meshgrid(xs, xs)
    P = np.stack([X, Y], -1)
    for gk, sk in ASSIGN.items():
        M = omega(P, S[sk], G[gk]).astype(float)
        cf = ax.contourf(X, Y, M, levels=[0.5, 1.5], colors=[C_G], alpha=0.13, zorder=2)
        cl = ax.contour(X, Y, M, levels=[0.5], colors=[C_G], linewidths=0.8, zorder=3)
        for c in (cf, cl):
            c.set_clip_path(arena)
        ax.plot(*np.c_[G[gk], S[sk]], color=C_G, lw=0.7, ls=(0, (1, 2)), zorder=3)   # assignment

    # S1: clear straight paths to the target (Prop. 1)
    T, ok = clear_targets(S["S1"])
    rr = runs(ok)
    for r in rr:
        ax.add_patch(Polygon(np.vstack([S["S1"], T[r]]), closed=True, fc=C_S, ec="none", alpha=0.25, zorder=4))
        for e in (r[0], r[-1]):
            ax.plot(*np.c_[S["S1"], T[e]], color=C_S, lw=0.9, zorder=5)
    mid = T[rr[0][len(rr[0]) // 2]]
    u = (mid - S["S1"]) / np.linalg.norm(mid - S["S1"])
    arrow(ax, S["S1"] + 0.45 * u, S["S1"] + 1.45 * u, C_S, lw=1.6)              # arrow length ~ speed

    # S2 heads in and is intercepted by G1: both are removed (1-for-1)
    u2 = -S["S2"] / np.linalg.norm(S["S2"])
    arrow(ax, S["S2"] + 0.45 * u2, S["S2"] + 1.45 * u2, C_S, lw=1.6)
    hit = S["S2"] + 1.75 * u2
    ug = (hit - G["G1"]) / np.linalg.norm(hit - G["G1"])
    arrow(ax, G["G1"] + 0.42 * ug, G["G1"] + 0.92 * ug, C_G, lw=1.2)             # half the length: rho = 0.5
    ax.plot(*hit, marker="X", ms=7.5, mfc="white", mec="black", mew=0.9, zorder=9)

    # target and drones
    ax.add_patch(Circle((0, 0), RP, fc=C_PORT, ec=C_PORT_EDGE, lw=0.8, zorder=6))
    ax.text(0, 0, r"$\mathcal{T}$", color="black", ha="center", va="center", fontsize=10, zorder=6)
    for p in G.values():
        quad(ax, p, C_G)
    for p in S.values():
        quad(ax, p, C_S)
    lab = {"S1": (0, 0.55), "S2": (0.05, -0.6), "G1": (0, 0.55), "G2": (0, -0.6),
           "G3": (0, 0.55), "G4": (0, -0.6), "G5": (0, -0.6)}
    for k, p in {**S, **G}.items():
        dx, dy = lab[k]
        ax.text(p[0] + dx, p[1] + dy, f"${n[k[0]]}_{k[1]}$", ha="center", va="center", fontsize=8,
                color=C_S if k[0] == "S" else C_G, zorder=9)

    # callouts (plain language)
    S1, S2, G1, G2 = (f"${n['S']}_1$", f"${n['S']}_2$", f"${n['G']}_1$", f"${n['G']}_2$")
    callout(ax, (-10.2, 3.6), S["S1"] + np.array([-0.4, 0.15]),
            f"{n['att_pl']}: fast and few.\n{S1} finds a gap: a straight path\nthat no {n['dfn']} reaches first.", C_S)
    callout(ax, (-10.2, -2.9), (-3.9, -1.3),
            f"Shaded: dominance region ${n['Om']}$,\nthe points a {n['dfn']} reaches before\nits assigned {n['att']} (dotted line).", C_G)
    callout(ax, (5.45, 3.4), (3.35, 1.55),
            f"{n['dfn_pl']}: slow but many.\nNeither {G1} nor {G2} can block {S2} alone;\ntogether they cover every path.", C_G)
    callout(ax, (5.45, -3.1), hit + np.array([0.1, -0.12]),
            f"A {n['capture']} removes both drones:\nstopping {S2} costs one {n['dfn']}.", "black")

    ax.set_xlim(-10.3, 12.2); ax.set_ylim(-HALF - 0.15, HALF + 0.15)
    ax.set_aspect("equal"); ax.axis("off")
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    for ext, kw in (("pdf", dict(dpi=600)), ("png", dict(dpi=300))):
        name = "fig_swarm_dominance" if naming == "SG" else "fig_swarm_dominance_DI"
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02, **kw)
    plt.close(fig)
    print(f"{naming}: clear fraction of the target boundary for S1: {ok.mean():.3f}")


if __name__ == "__main__":
    main("SG")
    main("DI")
