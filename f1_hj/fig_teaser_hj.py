"""Fig. 1 (teaser): 2 fast Strikers vs 5 slower Guards, all seven in play, from the HJ values
(rho = 5/6, d_c = 0.25 m, target radius 1 m).

The region drawn is W5 = the set of start positions from which ONE Striker reaches the target against ALL FIVE
Guards (Guards fixed where drawn). It does not depend on which Striker, so one map serves both. A joint value is
not computable (a 2-vs-5 HJ value is 14-D, even 1-vs-5 is 12-D), so W5 is bracketed:
  upper bound (HJ):   a Striker that some Guard or some pair of Guards already stops is stopped by all five
                      (extra Guards never hurt the Guards), so  W5 is inside  {p : max over the 5 singles
                      V_1v1(p; G_k) and the 10 pairs V_2v1(p; G_a, G_b) <= 0}   (red fill, solid edge);
  lower bound (Prop. 1): a straight path to the target outside every Guard's Omega_G wins against all five
                      (dashed edge).
In theory lower <= W5 <= upper. Numerically the coarse 6-D grid (cell 0.25 m = d_c) makes each pairwise value
pessimistic for the Striker, so the HJ edge lies inside the dashed one: for this scene the HJ region (27.5 m^2) is
entirely inside the Prop. 1 region (36.0 m^2), and the Prop. 1 edge is a median 0.36 m (95 %: 0.63 m) outside it.
Since Prop. 1 is a proof, that band is HJ grid error.
The other Striker does not change W5's meaning: with M = 1 one arrival wins, and a Striker can always keep away
from its teammate.

    python fig_teaser_hj.py          # -> out/fig_teaser_hj{,_DI}.{pdf,png}
"""
from __future__ import annotations

import itertools
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
sys.path.insert(0, HERE)
RHO, DC, RP, HALF, VS, VG = 5 / 6, 0.25, 1.0, 5.0, 6.0, 5.0

# S2/G1/G2 found by search: V_1v1(S2; G1) = -0.41, V_1v1(S2; G2) = -0.44 (neither stops S2 alone),
# V_2v1(S2; G1, G2) = +0.40 (together they do), Prop. 1 margin at S2 against all five = -0.51 m (no clear path)
S = {"S1": np.array([-2.62, 0.77]), "S2": np.array([4.06, 1.39])}
G = {"G1": np.array([3.19, 2.48]), "G2": np.array([4.02, -0.15]),
     "G3": np.array([0.47, 2.31]), "G4": np.array([-1.22, -2.24]), "G5": np.array([1.20, -3.40])}

C_S, C_G, C_PORT, C_PORT_EDGE, C_TXT = "#d1495b", "#1f4e9c", "#ffd166", "#b8860b", "#222222"
NAMES = {"SG": dict(S="S", G="G", att_pl="Strikers", att="Striker", a_att="a Striker", dfn="Guard", dfn_pl="Guards", capture="collision"),
         "DI": dict(S="I", G="D", att_pl="Intruders", att="intruder", a_att="an intruder", dfn="defender", dfn_pl="Defenders", capture="capture")}
# Computer Modern for text and math (matches the paper), so bold/italic words (\mathbf, \mathit) match the text
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "font.size": 8.6,
                     "axes.unicode_minus": False, "axes.formatter.use_mathtext": True, "pdf.fonttype": 42})


def bf(t):
    return r"$\mathbf{" + t.replace(" ", r"\ ") + "}$"


def it(t):
    return r"$\mathit{" + t.replace(" ", r"\ ") + "}$"


def compute(n=401):
    import jax.numpy as jnp
    from hj_value import HJValue
    from figures import make_margin
    Gs = np.array(list(G.values()), np.float32)
    xs = np.linspace(-HALF, HALF, n)
    X, Y = np.meshgrid(xs, xs)
    P = np.c_[X.ravel(), Y.ravel()].astype(np.float32)
    Q = np.vstack([P, np.array(list(S.values()), np.float32)])           # grid + the two Strikers

    def tile(*g):
        return np.c_[Q, np.broadcast_to(np.concatenate(g), (len(Q), 2 * len(g)))]
    vals = {}
    h1 = HJValue.load(os.path.join(OUT, "V_1v1.npz"))
    for k in range(5):
        vals[(k,)] = np.asarray(h1.value(tile(Gs[k])))
    del h1
    h2 = HJValue.load(os.path.join(OUT, "V_2v1_fp16.npy"), dtype="float16")
    for a, b in itertools.combinations(range(5), 2):
        vals[(a, b)] = np.asarray(h2.value(tile(Gs[a], Gs[b])))
    del h2
    upper = np.max(np.stack(list(vals.values())), axis=0)                 # <= 0: no single Guard or pair stops it
    mfn = make_margin(rho=RHO, dc=DC)
    lower = np.concatenate([np.asarray(mfn(jnp.asarray(Q[i:i + 2000]), jnp.asarray(Gs))) for i in range(0, len(Q), 2000)])
    at_S = {k: dict(hj_upper=float(upper[len(P) + i]), prop1_margin=float(lower[len(P) + i]),
                    worst=min(vals, key=lambda c: -vals[c][len(P) + i]))
            for i, k in enumerate(S)}
    at_S["S2"]["V_G1"] = float(vals[(0,)][len(P) + 1]); at_S["S2"]["V_G2"] = float(vals[(1,)][len(P) + 1])
    at_S["S2"]["V_G1G2"] = float(vals[(0, 1)][len(P) + 1])
    return X, Y, upper[:len(P)].reshape(n, n), lower[:len(P)].reshape(n, n), at_S


def clear_wedge(pS, n_t=1440, n_s=600):
    """Straight segments from pS to the target that avoid every Guard's Omega_G (Prop. 1, all five Guards)."""
    th = np.linspace(0, 2 * np.pi, n_t, endpoint=False)
    T = RP * np.c_[np.cos(th), np.sin(th)]
    s = np.linspace(0, 1, n_s)
    seg = pS + s[None, :, None] * (T[:, None, :] - pS)
    dS = np.linalg.norm(seg - pS, axis=-1)
    blocked = np.zeros(seg.shape[:2], bool)
    for g in G.values():
        blocked |= np.linalg.norm(seg - g, axis=-1) - DC <= RHO * dS
    ok = ~blocked.any(axis=1)
    idx = np.where(ok)[0]
    if len(idx) == 0:
        return None
    # one contiguous run is expected here; order it around the circle
    start = int(np.argmin(ok)); order = [(start + i) % n_t for i in range(n_t) if ok[(start + i) % n_t]]
    return T[order]


def quad(ax, p, color, size=0.30, z=8):
    d = size * 0.62
    ax.add_patch(Circle(p, size * 1.25, fc="white", ec="none", zorder=z))
    for sx in (-1, 1):
        for sy in (-1, 1):
            c = (p[0] + sx * d, p[1] + sy * d)
            ax.plot([p[0], c[0]], [p[1], c[1]], color=color, lw=0.9, zorder=z + 1)
            ax.add_patch(Circle(c, size * 0.42, fill=False, ec=color, lw=0.9, zorder=z + 1))
    ax.add_patch(Circle(p, size * 0.18, fc="white", ec=color, lw=0.9, zorder=z + 2))


def arrow(ax, p, q, color, lw=1.3, z=7):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=color, lw=lw, zorder=z,
                                 shrinkA=0, shrinkB=0))


def callout(ax, xy_text, xy_point, text, color, conn="arc3"):
    ax.annotate(text, xy=xy_point, xytext=xy_text, ha="left", va="center", fontsize=7.6, color=C_TXT, zorder=12, linespacing=1.3,
                annotation_clip=False,
                bbox=dict(boxstyle="round,pad=0.4,rounding_size=0.6", fc="white", ec=color, lw=0.9),
                arrowprops=dict(arrowstyle="-", color=color, lw=0.8, shrinkA=0, shrinkB=2, connectionstyle=conn))


def draw(data, naming):
    X, Y, upper, lower, _ = data
    n = NAMES[naming]
    fig, ax = plt.subplots(figsize=(7.0, 3.55))
    arena = FancyBboxPatch((-HALF, -HALF), 2 * HALF, 2 * HALF, boxstyle="round,pad=0,rounding_size=0.3",
                           fc="white", ec="black", lw=0.8, zorder=0)
    ax.add_patch(arena)
    for v in np.arange(-4, 5):
        for xy in (([v, v], [-HALF, HALF]), ([-HALF, HALF], [v, v])):
            ax.plot(*xy, color="#ececec", lw=0.4, zorder=1)[0].set_clip_path(arena)
    arts = [ax.contourf(X, Y, upper, levels=[-1e3, 0.0], colors=[C_S], alpha=0.17, zorder=2),
            ax.contour(X, Y, upper, levels=[0.0], colors=[C_S], linewidths=1.1, zorder=3),
            ax.contour(X, Y, lower, levels=[0.0], colors=[C_S], linewidths=0.8, linestyles=[(0, (3, 2))], zorder=3)]
    for a in arts:
        a.set_clip_path(arena)

    # S1: its clear straight paths against all five Guards
    T = clear_wedge(S["S1"])
    ax.add_patch(Polygon(np.vstack([S["S1"], T]), closed=True, fc=C_S, ec="none", alpha=0.28, zorder=4))
    for e in (T[0], T[-1]):
        ax.plot(*np.c_[S["S1"], e], color=C_S, lw=0.8, zorder=5)
    mid = T[len(T) // 2]; u1 = (mid - S["S1"]) / np.linalg.norm(mid - S["S1"])
    arrow(ax, S["S1"] + 0.45 * u1, S["S1"] + 1.30 * u1, C_S, lw=1.6)            # arrow length ~ speed
    # S2 flies at the target; D1 and D2 close in from both sides and one of them takes it out (schematic)
    v = -S["S2"] / np.linalg.norm(S["S2"])
    hit = S["S2"] + 1.25 * v
    arrow(ax, S["S2"] + 0.42 * v, S["S2"] + 1.02 * v, C_S, lw=1.6)
    for k in ("G1", "G2"):
        ug = (hit - G[k]) / np.linalg.norm(hit - G[k])
        arrow(ax, G[k] + 0.42 * ug, G[k] + (0.42 + 0.6 * VG / VS) * ug, C_G, lw=1.2)
    ax.plot(*hit, marker="X", ms=7.5, mfc="white", mec="black", mew=0.9, zorder=9)

    ax.add_patch(Circle((0, 0), RP, fc=C_PORT, ec=C_PORT_EDGE, lw=0.8, zorder=6))
    ax.text(0, 0, r"$\mathcal{T}$", color="black", ha="center", va="center", fontsize=10, zorder=6)
    for p in G.values():
        quad(ax, p, C_G)
    for p in S.values():
        quad(ax, p, C_S)
    lab = {"S1": (0, 0.58), "S2": (0.62, 0.0), "G1": (0, 0.58), "G2": (0.62, 0.0),
           "G3": (0, 0.58), "G4": (0, -0.62), "G5": (0, -0.62)}
    for k, p in {**S, **G}.items():
        ax.text(p[0] + lab[k][0], p[1] + lab[k][1], f"${n[k[0]]}_{k[1]}$", ha="center", va="center", fontsize=8.5,
                color=C_S if k[0] == "S" else C_G, zorder=9)

    S1, S2, G1, G2 = (f"${n['S']}_1$", f"${n['S']}_2$", f"${n['G']}_1$", f"${n['G']}_2$")
    att, dfn, dfns = bf(n["att"]), bf(n["dfn"]), bf(n["dfn"] + "s")
    a_att = n["a_att"].split()[0] + " " + att
    callout(ax, (-10.2, 3.45), (-3.4, 2.4),
            f"{bf(n['att_pl'])}: fast and few. Red: every start\nfrom which {a_att} reaches $\\mathcal{{T}}$\n"
            f"against all five {dfns} (HJ).\n{it('Dashed')}: Prop. 1 straight-path test. The\nband between is coarse HJ-grid error.", C_S)
    callout(ax, (-10.2, -2.6), S["S1"] + np.array([-0.35, -0.3]),
            f"{it(n['S'] + '_1 is inside')}: a straight path to $\\mathcal{{T}}$\n(wedge) that no {dfn} reaches first.", C_S)
    callout(ax, (5.45, 3.6), (4.15, 2.15),
            f"{bf(n['dfn_pl'])}: slow but many.\n{S2} is outside: {G1} and {G2} together\nstop it, though neither could alone.", C_G)
    callout(ax, (5.45, -3.1), hit + np.array([0.0, -0.2]),
            f"A {n['capture']} removes both drones:\nstopping {S2} costs one {dfn}.", "black",
            conn="angle,angleA=0,angleB=90,rad=0")
    ax.set_xlim(-10.3, 12.2); ax.set_ylim(-HALF - 0.15, HALF + 0.15)
    ax.set_aspect("equal"); ax.axis("off")
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    name = "fig_teaser_hj" if naming == "SG" else "fig_teaser_hj_DI"
    for ext, kw in (("pdf", dict(dpi=600)), ("png", dict(dpi=300))):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02, **kw)
    plt.close(fig)


if __name__ == "__main__":
    import pickle
    cache = os.path.join(OUT, "fig_teaser_hj_cache.pkl")        # HJ evaluation is slow; keyed to the scene
    key = (tuple(np.r_[tuple(S.values())].ravel()), tuple(np.r_[tuple(G.values())].ravel()))
    data = None
    if os.path.exists(cache):
        k0, d0 = pickle.load(open(cache, "rb"))
        data = d0 if k0 == key else None
    if data is None:
        data = compute()
        pickle.dump((key, data), open(cache, "wb"))
    print("at the Strikers:", data[-1])
    draw(data, "SG")
    draw(data, "DI")
