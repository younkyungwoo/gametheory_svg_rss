"""Fig. 1 (teaser) from the actual HJ values: 2 fast Strikers vs 5 slower Guards at the paper's setting
(rho = 5/6, d_c = 0.25 m, target radius 1 m).

A joint 2-vs-5 HJ value is 14-D and not computable, so each Striker is evaluated against the Guards assigned
to it (the coalition assignment of the paper), using the solved values out/V_1v1.npz (4-D, N = 151) and
out/V_2v1_fp16.npy (6-D, N = 41). Every region below is a slice: the Guards are fixed where drawn and the
Striker's start position varies over the plane.
  red fill    : {p : V_2v1(p; G3, G4) <= 0}, S1's winning region against G3 and G4. S1 is inside: it wins.
  blue dashed : V_1v1(p; G1) = 0 and V_1v1(p; G2) = 0. S2 is inside both: either Guard alone loses.
  blue solid  : V_2v1(p; G1, G2) = 0. S2 is outside: the pair stops it.
  blue fill   : starts that each Guard alone loses but the pair wins (coalition-only).
The scene was chosen by search with |V| >= 0.3 at every drone shown (about twice the 6-D grid error).

    python fig_teaser_hj.py          # -> out/fig_teaser_hj{,_DI}.{pdf,png}
"""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
sys.path.insert(0, HERE)
RP, HALF, VS, VG = 1.0, 5.0, 6.0, 5.0

S = {"S1": np.array([-2.62, 0.77]), "S2": np.array([3.86, 0.33])}
G = {"G1": np.array([3.20, 1.62]), "G2": np.array([3.56, -0.90]),
     "G3": np.array([0.47, 2.31]), "G4": np.array([-1.22, -2.24]), "G5": np.array([1.20, -3.40])}

C_S, C_G, C_PORT, C_PORT_EDGE, C_TXT = "#d1495b", "#1f4e9c", "#ffd166", "#b8860b", "#222222"
NAMES = {"SG": dict(S="S", G="G", att_pl="Strikers", dfn="Guard", dfn_pl="Guards", capture="collision"),
         "DI": dict(S="I", G="D", att_pl="Intruders", dfn="defender", dfn_pl="Defenders", capture="capture")}
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8, "pdf.fonttype": 42})


def slices(n=401):
    from hj_value import HJValue
    xs = np.linspace(-HALF, HALF, n)
    X, Y = np.meshgrid(xs, xs)
    P = np.c_[X.ravel(), Y.ravel()].astype(np.float32)

    def tile(*g):
        return np.c_[P, np.broadcast_to(np.concatenate(g).astype(np.float32), (len(P), 2 * len(g)))]
    h1 = HJValue.load(os.path.join(OUT, "V_1v1.npz"))
    A = np.asarray(h1.value(tile(G["G1"]))).reshape(n, n)
    B = np.asarray(h1.value(tile(G["G2"]))).reshape(n, n)
    del h1
    h2 = HJValue.load(os.path.join(OUT, "V_2v1_fp16.npy"), dtype="float16")
    C = np.asarray(h2.value(tile(G["G1"], G["G2"]))).reshape(n, n)
    R = np.asarray(h2.value(tile(G["G3"], G["G4"]))).reshape(n, n)
    at = lambda h, s, *g: float(np.asarray(h.value(np.concatenate([s, *g])[None].astype(np.float32)))[0])
    check = dict(S1_vs_G3G4=at(h2, S["S1"], G["G3"], G["G4"]), S2_vs_G1G2=at(h2, S["S2"], G["G1"], G["G2"]))
    del h2
    from hj_value import HJValue as H
    h1 = H.load(os.path.join(OUT, "V_1v1.npz"))
    check.update(S2_vs_G1=at(h1, S["S2"], G["G1"]), S2_vs_G2=at(h1, S["S2"], G["G2"]))
    return X, Y, A, B, C, R, check


def quad(ax, p, color, size=0.30, z=8, alpha=1.0):
    d = size * 0.62
    ax.add_patch(Circle(p, size * 1.25, fc="white", ec="none", alpha=alpha, zorder=z))
    for sx in (-1, 1):
        for sy in (-1, 1):
            c = (p[0] + sx * d, p[1] + sy * d)
            ax.plot([p[0], c[0]], [p[1], c[1]], color=color, lw=0.9, alpha=alpha, zorder=z + 1)
            ax.add_patch(Circle(c, size * 0.42, fill=False, ec=color, lw=0.9, alpha=alpha, zorder=z + 1))
    ax.add_patch(Circle(p, size * 0.18, fc="white", ec=color, lw=0.9, alpha=alpha, zorder=z + 2))


def arrow(ax, p, q, color, lw=1.3, z=7):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=color, lw=lw, zorder=z,
                                 shrinkA=0, shrinkB=0))


def callout(ax, xy_text, xy_point, text, color):
    ax.annotate(text, xy=xy_point, xytext=xy_text, ha="left", va="center", fontsize=7.6, color=C_TXT, zorder=12,
                annotation_clip=False,
                bbox=dict(boxstyle="round,pad=0.4,rounding_size=0.6", fc="white", ec=color, lw=0.9),
                arrowprops=dict(arrowstyle="-", color=color, lw=0.8, shrinkA=0, shrinkB=2))


def base(ax, n, active):
    """Arena, target and all drones; drones not involved in this panel are faded."""
    arena = FancyBboxPatch((-HALF, -HALF), 2 * HALF, 2 * HALF, boxstyle="round,pad=0,rounding_size=0.3",
                           fc="white", ec="black", lw=0.8, zorder=0)
    ax.add_patch(arena)
    for v in np.arange(-4, 5):
        for xy in (([v, v], [-HALF, HALF]), ([-HALF, HALF], [v, v])):
            ax.plot(*xy, color="#ececec", lw=0.4, zorder=1)[0].set_clip_path(arena)
    ax.add_patch(Circle((0, 0), RP, fc=C_PORT, ec=C_PORT_EDGE, lw=0.8, zorder=6))
    ax.text(0, 0, r"$\mathcal{T}$", color="black", ha="center", va="center", fontsize=10, zorder=6)
    lab = {"S1": (0, 0.58), "S2": (0.05, -0.62), "G1": (0, 0.58), "G2": (0.15, -0.62),
           "G3": (0, 0.58), "G4": (0, -0.62), "G5": (0, -0.62)}
    for k, p in {**G, **S}.items():
        col = C_S if k[0] == "S" else C_G
        a = 1.0 if k in active else 0.25
        quad(ax, p, col, alpha=a)
        ax.text(p[0] + lab[k][0], p[1] + lab[k][1], f"${n[k[0]]}_{k[1]}$", ha="center", va="center", fontsize=8.5,
                color=col, alpha=a, zorder=9)
    ax.set_xlim(-HALF - 0.1, HALF + 0.1); ax.set_ylim(-HALF - 0.1, HALF + 0.1)
    ax.set_aspect("equal"); ax.axis("off")
    return arena


def draw(data, naming):
    X, Y, A, B, C, R, _ = data
    n = NAMES[naming]
    S1, S2, G1, G2, G3, G4 = (f"${n['S']}_1$", f"${n['S']}_2$", f"${n['G']}_1$", f"${n['G']}_2$",
                              f"${n['G']}_3$", f"${n['G']}_4$")
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 4.25))

    # (a) S1 against its pair G3, G4
    ax = axs[0]
    arena = base(ax, n, {"S1", "G3", "G4"})
    arts = [ax.contourf(X, Y, R, levels=[-1e3, 0.0], colors=[C_S], alpha=0.18, zorder=2),
            ax.contour(X, Y, R, levels=[0.0], colors=[C_S], linewidths=1.1, zorder=3)]
    for a in arts:
        a.set_clip_path(arena)
    u1 = -S["S1"] / np.linalg.norm(S["S1"])
    arrow(ax, S["S1"] + 0.45 * u1, S["S1"] + 1.40 * u1, C_S, lw=1.6)
    ax.set_title(f"(a) {S1} against {G3} and {G4}", fontsize=8.5, pad=3)
    ax.text(0, -5.55, f"Red: every start from which {S1} reaches $\\mathcal{{T}}$\n"
                      f"despite {G3} and {G4} (HJ). {S1} is inside: it wins.",
            ha="center", va="top", fontsize=7.8, color=C_TXT)

    # (b) S2 against G1 alone, G2 alone, and the pair
    ax = axs[1]
    arena = base(ax, n, {"S2", "G1", "G2"})
    arts = [ax.contourf(X, Y, C, levels=[-1e3, 0.0], colors=[C_S], alpha=0.18, zorder=2),
            ax.contour(X, Y, C, levels=[0.0], colors=[C_S], linewidths=1.1, zorder=3),
            ax.contourf(X, Y, np.minimum(np.minimum(-A, -B), C), levels=[0.0, 1e3], colors=[C_G], alpha=0.20, zorder=2)]
    for F in (A, B):
        arts.append(ax.contour(X, Y, F, levels=[0.0], colors=[C_S], linewidths=0.9, linestyles=[(0, (3, 2))], zorder=3))
    for a in arts:
        a.set_clip_path(arena)
    u2 = -S["S2"] / np.linalg.norm(S["S2"])
    hit = S["S2"] + 1.05 * u2 + np.array([0.0, 0.3])
    v = hit - S["S2"]; v /= np.linalg.norm(v)
    arrow(ax, S["S2"] + 0.42 * v, S["S2"] + 0.42 * v + 0.75 * v, C_S, lw=1.6)
    ug = (hit - G["G1"]) / np.linalg.norm(hit - G["G1"])
    arrow(ax, G["G1"] + 0.42 * ug, G["G1"] + (0.42 + 0.75 * VG / VS) * ug, C_G, lw=1.2)
    ax.plot(*hit, marker="X", ms=7.5, mfc="white", mec="black", mew=0.9, zorder=9)
    ax.set_title(f"(b) {S2} against {G1} and {G2}", fontsize=8.5, pad=3)
    ax.text(0, -5.55, f"Dashed: where {S2} would beat {G1} alone or {G2} alone.\n"
                      f"Red: where it beats both together. {S2} is in the blue\n"
                      f"band: only the pair stops it, and the {n['capture']} costs one {n['dfn']}.",
            ha="center", va="top", fontsize=7.8, color=C_TXT)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.95, bottom=0.17, wspace=0.05)
    name = "fig_teaser_hj" if naming == "SG" else "fig_teaser_hj_DI"
    for ext, kw in (("pdf", dict(dpi=600)), ("png", dict(dpi=300))):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02, **kw)
    plt.close(fig)


if __name__ == "__main__":
    data = slices()
    print("V at the drawn drones:", {k: round(v, 3) for k, v in data[-1].items()})
    draw(data, "SG")
    draw(data, "DI")
