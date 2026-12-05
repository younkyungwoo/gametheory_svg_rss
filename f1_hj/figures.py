"""F1 paper figures.

    python figures.py slices        # (a) BRT slices vs dominance geometry, 1v1 and 2v1
    python figures.py misclass      # (b) misclassification vs |V(x0)|
    python figures.py traj          # (c) example rollout trajectories
    python figures.py all
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, Patch
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
sys.path.insert(0, HERE)

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42})

C_AF = "#bfe3c0"       # arrives-first (Prop. 1) region  (subset of BRT)
C_DET = "#5aa469"      # detour wins: V<=0 but no clear straight path
C_G = "#ffffff"        # Guard wins
C_BAD = "#d62728"      # containment violation: arrives-first but V>0 (beyond one grid cell)
C_BAD1 = "#f4a582"     # containment violation within one grid cell (Striker moved dx toward port -> V<=0)
C_GUARD = "#1f4e9c"
C_STRIKER = "#d1495b"
RHO, DC, RP, HALF = 5 / 6, 0.25, 1.0, 5.0

SLICES = {
    "1v1": [("Guard near port", [[2.0, 0.0]]),
            ("Guard at port centre", [[0.0, 0.0]]),
            ("Guard off-axis", [[2.6, 1.8]])],
    "2v1": [("Guards side by side", [[2.0, 0.7], [2.0, -0.7]]),
            ("Guards on opposite sides", [[1.7, 1.7], [-1.7, -1.7]]),
            ("Guards on two axes", [[0.0, 2.3], [2.3, 0.0]])],
}
# example Striker position per slice (Omega_G drawn for it); chosen behind the first Guard
EXAMPLE_S = {"1v1": [[4.0, 0.3], [3.5, -2.0], [4.3, 3.2]],
             "2v1": [[4.2, 0.0], [3.6, 3.0], [3.4, 3.4]]}


def _save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), dpi=600, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_margin(rho=RHO, dc=DC, r_port=RP, n_targets=360, n_seg=300):
    """Continuous version of the Prop. 1 certificate, for smooth contours.
    m(p_S) = max over port-boundary points q of  min over the segment [p_S, q] and over Guards of
             (||p - p_G|| - d_c - rho ||p - p_S||).
    m > 0  <=>  some straight segment to the port avoids every Omega_G  (= geometry.arrives_first)."""
    import jax
    import jax.numpy as jnp
    th = jnp.linspace(0, 2 * jnp.pi, n_targets, endpoint=False)
    T = r_port * jnp.stack([jnp.cos(th), jnp.sin(th)], -1)
    s = jnp.linspace(0.0, 1.0, n_seg)

    @jax.jit
    def margin(pS, pG):                       # pS (B,2), pG (k,2) -> (B,)
        seg = pS[:, None, None, :] + s[None, None, :, None] * (T[None, :, None, :] - pS[:, None, None, :])
        dS = jnp.linalg.norm(seg - pS[:, None, None, :], axis=-1)
        val = jnp.full(dS.shape, jnp.inf)
        for i in range(pG.shape[0]):
            val = jnp.minimum(val, jnp.linalg.norm(seg - pG[i], axis=-1) - dc - rho * dS)
        return jnp.max(jnp.min(val, axis=-1), axis=-1)
    return margin


def slice_data(hv, guards, n=721, geo=None):
    import jax.numpy as jnp
    xs = np.linspace(-HALF, HALF, n)
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    P = np.stack([X.ravel(), Y.ravel()], -1).astype(np.float32)
    G = np.asarray(guards, np.float32).reshape(-1)
    x = np.concatenate([P, np.broadcast_to(G, (len(P), len(G)))], -1)
    V = np.asarray(hv.value(x)).reshape(n, n)
    # Striker moved one grid cell (dx) toward the port: used to flag violations that are within one cell
    xsh = x.copy()
    rr = np.linalg.norm(P, axis=-1, keepdims=True) + 1e-9
    xsh[:, 0:2] = P - hv.dx * P / rr
    Vsh = np.asarray(hv.value(xsh)).reshape(n, n)
    AF = np.zeros(len(P), bool)
    TF = np.zeros(len(P), bool)
    k = len(guards)
    for i in range(0, len(P), 400):
        g = geo(jnp.asarray(P[i:i + 400]), jnp.asarray(np.broadcast_to(np.asarray(guards, np.float32), (len(P[i:i + 400]), k, 2))))
        AF[i:i + 400] = np.asarray(g["arrives_first"])
        TF[i:i + 400] = np.asarray(g["target_free"])
    AF, TF = AF.reshape(n, n), TF.reshape(n, n)
    mfn = make_margin()
    Gj = jnp.asarray(np.asarray(guards, np.float32))
    M = np.concatenate([np.asarray(mfn(jnp.asarray(P[i:i + 400]), Gj)) for i in range(0, len(P), 400)]).reshape(n, n)
    AF = M > 0                                 # same test as geometry.arrives_first, from the continuous margin
    # invalid Striker positions: inside port or within dc of a Guard
    inval = np.hypot(X, Y) <= RP
    for gp in guards:
        inval |= np.hypot(X - gp[0], Y - gp[1]) <= DC
    return xs, X, Y, V, AF, TF, inval, Vsh, M


def draw_slice(ax, xs, X, Y, V, AF, TF, inval, guards, s_ex, title, Vsh=None, M=None):
    """Regions are filled contours of two continuous fields (vector edges, smooth at any zoom):
    V (HJ value) and M (Prop. 1 clearance margin, M > 0 <=> certified).
    dark green: V <= 0;  orange: M > 0;  light green on top: V <= 0 and M > 0.
    Net effect: light green = certified & V <= 0, dark green = V <= 0 only (detour),
    orange = certified & V > 0 (disagreement), white = neither (Guard wins)."""
    big = 1e3
    Vm = np.where(inval, np.nan, V)
    Mm = np.where(inval, np.nan, M)
    ax.contourf(X, Y, Vm, levels=[-big, 0.0], colors=[C_DET], antialiased=True)
    ax.contourf(X, Y, Mm, levels=[0.0, big], colors=[C_BAD1], antialiased=True)
    ax.contourf(X, Y, np.minimum(-Vm, Mm), levels=[0.0, big], colors=[C_AF], antialiased=True)
    ax.contour(X, Y, np.ma.masked_where(inval, V), levels=[0.0], colors="k", linewidths=0.9)
    ax.add_patch(Circle((0, 0), RP, fc="#ffd166", ec="#b8860b", lw=0.8, zorder=3))
    ax.text(0, 0, r"$\mathcal{T}$", ha="center", va="center", fontsize=8, zorder=4)
    for gp in guards:
        ax.add_patch(Circle(gp, DC, fc=C_GUARD, ec="none", zorder=5))
    ax.set_xlim(-HALF, HALF); ax.set_ylim(-HALF, HALF)
    ax.set_aspect("equal"); ax.set_title(title)
    ax.set_xticks([-5, 0, 5]); ax.set_yticks([-5, 0, 5])


def fig_slices():
    from hj_value import HJValue
    from geometry import make_geometry
    geo = make_geometry(r_port=RP, rho=RHO, dc=DC, n_targets=360, n_seg=300)
    stats = {}
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.9))
    for row, tag in enumerate(["1v1", "2v1"]):
        path = os.path.join(OUT, "V_1v1.npz" if tag == "1v1" else "V_2v1_fp16.npy")
        if tag not in os.environ.get("FIG_TAGS", "1v1,2v1").split(","):
            continue
        hv = HJValue.load(path) if tag == "1v1" else HJValue.load(path, dtype="float16")
        for col, (title, guards) in enumerate(SLICES[tag]):
            xs, X, Y, V, AF, TF, inval, Vsh, M = slice_data(hv, guards, geo=geo)
            ok = ~inval
            stats[f"{tag}:{title}"] = dict(
                frac_BRT=float((V[ok] <= 0).mean()), frac_AF=float(AF[ok].mean()),
                containment_violation=float(((V > 0) & AF)[ok].sum() / max(AF[ok].sum(), 1)),
                containment_violation_beyond_1cell=float(((V > 0) & AF & (Vsh > 0))[ok].sum() / max(AF[ok].sum(), 1)),
                detour_frac_of_BRT=float(((V <= 0) & ~AF)[ok].sum() / max((V[ok] <= 0).sum(), 1)),
                blocked_free_frac=float((TF & ~AF)[ok].mean()),
                blocked_free_guard_win=float(((TF & ~AF) & (V > 0))[ok].sum() / max((TF & ~AF)[ok].sum(), 1)))
            ax = axes[row, col]
            letter = "abcdef"[3 * row + col]
            draw_slice(ax, xs, X, Y, V, AF, TF, inval, guards, EXAMPLE_S[tag][col], f"({letter}) {title}", Vsh, M)
            if col == 0:
                ax.set_ylabel(("1 Striker vs 1 Guard" if tag == "1v1" else "1 Striker vs 2 Guards") + "\n$y_S$ [m]")
            if row == 1:
                ax.set_xlabel("$x_S$ [m]")
            # per-panel single figures too
            f1, a1 = plt.subplots(figsize=(3.2, 3.2))
            lbl = "1S vs 1G" if tag == "1v1" else "1S vs 2G"
            draw_slice(a1, xs, X, Y, V, AF, TF, inval, guards, EXAMPLE_S[tag][col], f"{lbl}: {title}", Vsh, M)
            _save(f1, f"slice_{tag}_{col}")
        del hv
    handles = [Patch(fc=C_AF, ec="k", lw=0.3, label="Striker wins: clear straight path (Prop. 1)"),
               Patch(fc=C_DET, ec="k", lw=0.3, label="Striker wins: detour only"),
               Patch(fc=C_G, ec="k", lw=0.3, label="Guard wins ($V>0$)"),
               Patch(fc=C_BAD1, ec="k", lw=0.3, label="Prop. 1 and HJ disagree"),
               Line2D([], [], color="k", lw=0.9, label="$V=0$ (HJ boundary)"),
               Line2D([], [], color=C_GUARD, marker="o", ls="none", ms=4, label="Guard")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(fig, "fig_brt_slices")
    with open(os.path.join(OUT, "slice_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=1))


def fig_misclass():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
    for ax, tag in zip(axes, ["1v1", "2v1"]):
        p = os.path.join(OUT, f"results_{tag}.json")
        if not os.path.exists(p):
            continue
        res = json.load(open(p))
        width = 0.38
        for j, (pol, col) in enumerate([("lookahead", "#1f77b4"), ("grad", "#aaaaaa")]):
            if pol not in res["rollouts"]:
                continue
            rows = [dict(r) for r in res["rollouts"][pol]["binned"]]
            while len(rows) > 1 and rows[-1]["n"] < 20:        # merge sparse tail bins
                a_, b_ = rows[-2], rows.pop()
                n_ = a_["n"] + b_["n"]
                a_["mis"] = ((a_["mis"] or 0) * a_["n"] + (b_["mis"] or 0) * b_["n"]) / max(n_, 1)
                a_["n"], a_["hi"] = n_, b_["hi"]
            lab = [f"[{r['lo']:g},{r['hi']:g})" if r["hi"] < 50 else f"$\\geq${r['lo']:g}" for r in rows]
            vals = [r["mis"] if r["mis"] is not None else 0 for r in rows]
            xs = np.arange(len(rows)) + (j - 0.5) * width
            name = "minimax lookahead on $V$" if pol == "lookahead" else "gradient feedback $\\pm v\\nabla V/|\\nabla V|$"
            ax.bar(xs, 100 * np.array(vals), width, color=col, label=f"{name}: {100*res['rollouts'][pol]['misclassification']:.1f}% overall")
        ns = [r["n"] for r in rows]
        for i, n in enumerate(ns):
            ax.text(i, 63, f"n={n}", ha="center", va="bottom", fontsize=6, color="0.3")
        ax.set_xticks(np.arange(len(lab))); ax.set_xticklabels(lab, rotation=30, fontsize=6.5)
        ax.set_xlabel("$|V(x_0)|$"); ax.set_ylabel("misclassified [%]")
        ax.set_title(("(a) 1 Striker vs 1 Guard" if tag == "1v1" else "(b) 1 Striker vs 2 Guards") + f"  ({res['n']} initial states)")
        ax.legend(frameon=False, loc="upper right")
        ax.set_ylim(0, 100)
        ax.axhline(50, color="0.6", lw=0.5, ls=":")
    fig.tight_layout()
    _save(fig, "fig_misclassification")


def fig_traj():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4))
    for ax, tag in zip(axes, ["1v1", "2v1"]):
        p = os.path.join(OUT, f"samples_{tag}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        pol = "lookahead"
        out, tend = z[f"outcome_{pol}"], z[f"tend_{pol}"]
        S, G, AG = z[f"trajS_{pol}"], z[f"trajG_{pol}"], z[f"trajAG_{pol}"]
        nk = S.shape[1]
        v0, af = z["v0"][:nk], z["arrives_first"][:nk]
        o, te = out[:nk], tend[:nk]
        picks = []
        cands = [("straight win", (o == 1) & af & (v0 <= 0)), ("detour win", (o == 1) & ~af & (v0 <= 0)),
                 ("interdiction", (o == -1) & (te < 19.9)), ("blocked to $T_{max}$", (o == -1) & (te >= 19.9))]
        cols = ["#2ca02c", "#17becf", "#d62728", "#9467bd"]
        for (name, m), c in zip(cands, cols):
            idx = np.nonzero(m)[0]
            if len(idx):
                # prefer a not-too-short episode
                if name == "straight win":
                    i = idx[np.argmax(np.minimum(te[idx], 0.8))]
                elif name.startswith("interdiction"):
                    i = idx[np.argmin(np.abs(te[idx] - 2.0))]
                else:
                    i = idx[np.argmax(np.minimum(te[idx], 3.0))]
                picks.append((name, i, c))
        ax.add_patch(Circle((0, 0), RP, fc="#ffd166", ec="#b8860b", lw=0.8))
        for name, i, c in picks:
            T = int(min(len(S), np.ceil(min(te[i], 4.0) / 0.05) + 1))   # blocked episodes: first 4 s
            ax.plot(S[:T, i, 0], S[:T, i, 1], color=c, lw=1.3, label=f"{name} ($V_0$={v0[i]:+.2f})")
            ax.plot(*S[0, i], "o", color=c, ms=4, mec="k", mew=0.4)
            for g in range(G.shape[2]):
                ax.plot(G[:T, i, g, 0], G[:T, i, g, 1], color=c, lw=0.9, ls="--")
                ax.plot(*G[0, i, g], "s", color=c, ms=3.5, mec="k", mew=0.4)
            ax.plot(*S[T - 1, i], "x", color="k", ms=4)
        ax.set_xlim(-HALF, HALF); ax.set_ylim(-HALF, HALF); ax.set_aspect("equal")
        ax.set_title("(a) 1 Striker vs 1 Guard" if tag == "1v1" else "(b) 1 Striker vs 2 Guards")
        ax.legend(frameon=False, fontsize=6.5, loc="lower left")
    fig.suptitle("HJ-optimal play (minimax lookahead on $V$): solid = Striker, dashed = Guards, "
                 "$\\bullet$/$\\blacksquare$ start, $\\times$ end (blocked: first 4 s shown)", fontsize=7.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, "fig_rollouts")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("slices", "all"):
        fig_slices()
    if what in ("misclass", "all"):
        fig_misclass()
    if what in ("traj", "all"):
        fig_traj()
