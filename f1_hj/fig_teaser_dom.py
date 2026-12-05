"""Fig. 1 (teaser): 2 fast Strikers vs 5 slower Guards, all seven in play, drawn with the dominance regions of the
current positions (rho = 5/6, d_c = 0.25 m, target radius 1 m):

    Omega_G(p_S, p_G) = {p : |p - p_G| - d_c <= rho |p - p_S|}     (the Guard gets to p first)
    Omega_S(p_S, p_G) = its complement                              (the Striker gets to p first)

Red: the points some Striker reaches before every Guard (the union over Strikers of the intersection over Guards of
Omega_S). Blue: the rest, where a Guard gets first. Dashed blue: Omega_G(p_S2, p_G1) and Omega_G(p_S2, p_G2) alone.

The scene was found by search so that (Prop. 1 on 720 target points x 400 segment samples):
  S1 has a straight path to the target inside its Omega_S against all five Guards (Prop. 1: S1 wins);
  S2 has such a path against every Guard alone (so no single Guard stops it, by Prop. 1), but not against the
  pair G1 + G2: the union of their Omega_G covers every straight path. The HJ pair value V_2v1(S2; G1, G2) > 0
  confirms that the pair stops S2 (Prop. 1 is only sufficient for the Striker).

    python fig_teaser_dom.py          # -> out/fig_teaser_dom{,_DI}.{pdf,png} (two-column) and out/fig_teaser_dom_col{,_DI} (one-column)
"""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
sys.path.insert(0, HERE)
from fig_teaser_hj import arrow, bf, callout, it, quad   # noqa: E402  (also sets the Computer Modern rcParams)

RHO, DC, RP, HALF = 5 / 6, 0.25, 1.0, 5.0
S = {"S1": np.array([-2.15, -1.88]), "S2": np.array([3.71, 0.97])}
G = {"G1": np.array([2.85, 1.98]), "G2": np.array([3.07, -1.14]), "G3": np.array([-0.82, 3.41]),
     "G4": np.array([-1.43, 2.15]), "G5": np.array([1.98, -2.94])}
C_S, C_G, C_PORT, C_PORT_EDGE = "#d1495b", "#1f4e9c", "#ffd166", "#b8860b"
NAMES = {"SG": dict(S="S", G="G", OmS=r"\Omega_S", OmG=r"\Omega_G", att="Striker", att_pl="Strikers", a_att="a",
                    dfn="Guard", dfn_pl="Guards", capture="collision"),
         "DI": dict(S="I", G="D", OmS=r"\Omega_I", OmG=r"\Omega_D", att="intruder", att_pl="Intruders", a_att="an",
                    dfn="defender", dfn_pl="Defenders", capture="capture")}


def margin(P, pS, pG):
    """> 0 where the Striker at pS reaches P before the Guard at pG (P in Omega_S), <= 0 in Omega_G."""
    return np.linalg.norm(P - pG, axis=-1) - DC - RHO * np.linalg.norm(P - pS, axis=-1)


def clear(pS, guards, n_t=720, n_s=400):
    """Target points whose straight segment from pS avoids Omega_G of every guard in `guards`."""
    th = np.linspace(0, 2 * np.pi, n_t, endpoint=False)
    T = RP * np.c_[np.cos(th), np.sin(th)]
    s = np.linspace(0, 1, n_s)
    seg = pS + s[None, :, None] * (T[:, None, :] - pS)
    ok = np.ones(n_t, bool)
    for g in guards:
        ok &= (margin(seg, pS, g) > 0).all(1)
    return T, ok


def check():
    out = {}
    for k in S:
        out[k] = {"all five": clear(S[k], G.values())[1].mean()}
    for g in G:
        out["S2"][g + " alone"] = clear(S["S2"], [G[g]])[1].mean()
    out["S2"]["G1 + G2"] = clear(S["S2"], [G["G1"], G["G2"]])[1].mean()
    return out


def hj_check():
    from hj_value import HJValue
    f = lambda *a: np.concatenate(a)[None].astype(np.float32)
    h1 = HJValue.load(os.path.join(OUT, "V_1v1.npz"))
    v = {f"V_1v1(S2; {g})": float(np.asarray(h1.value(f(S["S2"], G[g])))[0]) for g in ("G1", "G2")}
    del h1
    h2 = HJValue.load(os.path.join(OUT, "V_2v1_fp16.npy"), dtype="float16")
    v["V_2v1(S2; G1, G2)"] = float(np.asarray(h2.value(f(S["S2"], G["G1"], G["G2"])))[0])
    return v


def draw(naming, compact=False):
    """compact: one-column version (arena only, short labels; the caption carries the explanation)."""
    n = NAMES[naming]
    fig, ax = plt.subplots(figsize=(3.45, 3.45) if compact else (7.0, 3.55))
    arena = FancyBboxPatch((-HALF, -HALF), 2 * HALF, 2 * HALF, boxstyle="round,pad=0,rounding_size=0.3",
                           fc="white", ec="black", lw=0.8, zorder=0)
    ax.add_patch(arena)
    xs = np.linspace(-HALF, HALF, 1001)
    X, Y = np.meshgrid(xs, xs)
    P = np.stack([X, Y], -1)
    # team dominance: F > 0 where some Striker beats every Guard to the point
    f = {k: np.min([margin(P, S[k], g) for g in G.values()], axis=0) for k in S}
    F = np.maximum(f["S1"], f["S2"])
    arts = [ax.contourf(X, Y, F, levels=[-1e3, 0], colors=[C_G], alpha=0.10, zorder=1),
            ax.contourf(X, Y, F, levels=[0, 1e3], colors=[C_S], alpha=0.16, zorder=1)]
    for k in S:
        arts.append(ax.contour(X, Y, f[k], levels=[0], colors=[C_S], linewidths=1.0, zorder=3))
    for a in arts:
        a.set_clip_path(arena)
    for v in np.arange(-4, 5):
        for xy in (([v, v], [-HALF, HALF]), ([-HALF, HALF], [v, v])):
            ax.plot(*xy, color="#000000", alpha=0.06, lw=0.4, zorder=2)[0].set_clip_path(arena)

    # S1: its clear straight paths (Prop. 1) against all five
    T, ok = clear(S["S1"], G.values())
    idx = np.where(ok)[0]
    start = int(np.argmin(ok)); order = [(start + i) % len(ok) for i in range(len(ok)) if ok[(start + i) % len(ok)]]
    W = T[order]
    ax.add_patch(Polygon(np.vstack([S["S1"], W]), closed=True, fc=C_S, ec="none", alpha=0.30, zorder=4))
    for e in (W[0], W[-1]):
        ax.plot(*np.c_[S["S1"], e], color=C_S, lw=0.8, zorder=5)
    mid = W[len(W) // 2]; u1 = (mid - S["S1"]) / np.linalg.norm(mid - S["S1"])
    arrow(ax, S["S1"] + 0.45 * u1, S["S1"] + 1.30 * u1, C_S, lw=1.6)
    # S2 heads in; D1 and D2 close in together; one of them takes it out (schematic)
    v = -S["S2"] / np.linalg.norm(S["S2"])
    hit = S["S2"] + 1.25 * v
    arrow(ax, S["S2"] + 0.42 * v, S["S2"] + 1.02 * v, C_S, lw=1.6)
    for g in ("G1", "G2"):
        ug = (hit - G[g]) / np.linalg.norm(hit - G[g])
        arrow(ax, G[g] + 0.42 * ug, G[g] + (0.42 + 0.6 * RHO) * ug, C_G, lw=1.2)
    ax.plot(*hit, marker="X", ms=7.5, mfc="white", mec="black", mew=0.9, zorder=9)

    ax.add_patch(Circle((0, 0), RP, fc=C_PORT, ec=C_PORT_EDGE, lw=0.8, zorder=6))
    ax.text(0, 0, r"$\mathcal{T}$", color="black", ha="center", va="center", fontsize=10, zorder=6)
    for p in G.values():
        quad(ax, p, C_G)
    for p in S.values():
        quad(ax, p, C_S)
    lab = {"S1": (0, -0.62), "S2": (0.62, 0.0), "G1": (0, 0.58), "G2": (0.62, 0.0),
           "G3": (0, 0.58), "G4": (-0.62, 0.0), "G5": (0, -0.62)}
    for k, p in {**S, **G}.items():
        ax.text(p[0] + lab[k][0], p[1] + lab[k][1], f"${n[k[0]]}_{k[1]}$", ha="center", va="center", fontsize=8.5,
                color=C_S if k[0] == "S" else C_G, zorder=9)

    if compact:
        from matplotlib.patches import Patch
        ax.text(*(S["S1"] + np.array([-0.75, 0.0])), it(n['S'] + "_1 wins"), ha="right", va="center", fontsize=8, color=C_S, zorder=9)
        ax.text(*(S["S2"] + np.array([0.75, 2.65])), it(n['S'] + "_2 cut off"), ha="right", va="center", fontsize=8, color=C_S, zorder=9)
        ax.text(*(hit + np.array([0.0, 0.5])), n["capture"], ha="center", va="center", fontsize=7.5, color="black", zorder=9)
        ax.legend(handles=[Patch(fc=C_S, alpha=0.35, ec=C_S, lw=0.8, label=f"${n['OmS']}$: {n['a_att']} {n['att']} arrives first"),
                           Patch(fc=C_G, alpha=0.20, ec="none", label=f"${n['OmG']}$: a {n['dfn']} arrives first")],
                  loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=1, fontsize=7.5, frameon=False, handlelength=1.4,
                  borderaxespad=0.2)
        ax.set_xlim(-HALF - 0.1, HALF + 0.1); ax.set_ylim(-HALF - 0.1, HALF + 0.1)
    else:
        att, dfn, dfns = n["att"], n["dfn"], n["dfn"] + "s"      # bold only the team names before the colons
        S1, S2, G1, G2 = (f"${n['S']}_1$", f"${n['S']}_2$", f"${n['G']}_1$", f"${n['G']}_2$")
        callout(ax, (-10.2, 3.5), (-4.2, -0.4),
                f"{bf(n['att_pl'])}: fast and few. Red ${n['OmS']}$: the\npoints {n['a_att']} {att} reaches before every\n"
                f"{dfn}. Blue ${n['OmG']}$: the points a {dfn}\nreaches first.", C_S)
        callout(ax, (-10.2, -2.7), S["S1"] + np.array([-0.4, 0.05]),
                f"{it(n['S'] + '_1 wins')}: a straight path to $\\mathcal{{T}}$\n(wedge) that stays in its ${n['OmS']}$.", C_S)
        callout(ax, (5.45, 3.5), (1.78, 0.42),
                f"{bf(n['dfn_pl'])}: slow but many. {it(n['S'] + '_2 is cut off')}:\nits ${n['OmS']}$ stops short of $\\mathcal{{T}}$. {G1} and {G2}\n"
                f"together block every straight path,\nthough either alone would leave one open.", C_G,
                conn="angle,angleA=0,angleB=90,rad=0")
        callout(ax, (5.45, -3.1), hit + np.array([0.0, -0.2]),
                f"A {n['capture']} removes both drones:\nstopping {S2} costs one {dfn}.", "black",
                conn="angle,angleA=0,angleB=90,rad=0")
        ax.set_xlim(-10.3, 12.2); ax.set_ylim(-HALF - 0.15, HALF + 0.15)
    ax.set_aspect("equal"); ax.axis("off")
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    name = ("fig_teaser_dom" if naming == "SG" else "fig_teaser_dom_DI").replace("dom", "dom_col" if compact else "dom")
    for ext, kw in (("pdf", dict(dpi=600)), ("png", dict(dpi=300))):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02, **kw)
    plt.close(fig)


if __name__ == "__main__":
    print("clear fraction of the target (Prop. 1):", {k: {a: round(float(b), 3) for a, b in d.items()} for k, d in check().items()})
    if "--hj" in sys.argv:
        print("HJ:", hj_check())
    for compact in (False, True):
        draw("SG", compact)
        draw("DI", compact)
