"""Figure and table for the rho x N_G/N_S sweep (out/sweep.json from f2_psro/sweep.py).

    python -m f2_psro.sweep_figs      # -> out/fig_sweep.{pdf,png}, out/table_sweep.tex
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})


def main():
    r = json.load(open(os.path.join(OUT, "sweep.json")))
    cells = r["cells"]
    rhos = sorted({c["rho"] for c in cells})
    ngs = sorted({c["n_g"] for c in cells})
    get = {(c["rho"], c["n_g"]): c for c in cells}

    def grid(f):
        return np.array([[f(get[(rh, ng)]) for rh in rhos] for ng in ngs])

    panels = [
        ("(a) scripted seeds: game value", grid(lambda c: (c["seed_value"] + 1) / 2)),
        ("(b) seeds + equilibrium support", grid(lambda c: (c["pool_value"] + 1) / 2)),
        (r"(c) $\sigma_S^\star$ vs $\sigma_G^\star$, quadrotor", grid(lambda c: c["quad"]["striker_win"])),
    ]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.05), sharey=True, constrained_layout=True)
    cmap = plt.get_cmap("RdBu_r")
    for ax, (title, Z) in zip(axs, panels):
        im = ax.imshow(Z, cmap=cmap, vmin=0, vmax=1, origin="lower", aspect="auto")
        for i in range(Z.shape[0]):
            for j in range(Z.shape[1]):
                z = Z[i, j]
                ax.text(j, i, f"{z:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(z - 0.5) > 0.3 else "#1a1a1a")
        # the setting PSRO was trained at
        j0 = int(np.argmin(np.abs(np.array(rhos) - 5 / 6))); i0 = ngs.index(5)
        ax.add_patch(Rectangle((j0 - 0.5, i0 - 0.5), 1, 1, fill=False, ec="black", lw=1.4))
        ax.set_xticks(range(len(rhos)), [f"{x:.2f}" if abs(x - 5 / 6) < 1e-6 else f"{x:.1f}" for x in rhos])
        ax.set_yticks(range(len(ngs)), [f"{cells[0]['n_s']} v {n}" for n in ngs])
        ax.set_xlabel(r"$\rho = v_G / v_S$")
        ax.set_title(title)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    axs[0].set_ylabel(r"$N_S$ vs $N_G$")
    cb = fig.colorbar(im, ax=axs, shrink=0.9, pad=0.01)
    cb.set_label("Striker win rate")
    cb.outline.set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_sweep.{ext}"), dpi=200)
    print("wrote fig_sweep")

    # table: one row per cell
    lines = [r"\begin{tabular}{ccccccc}", r"\toprule",
             r"$\rho$ & $N_G$ & seed game & pool game & $\sigma^\star$ (kin) & $\sigma^\star$ (quad) & quad bound./match \\",
             r"\midrule"]
    for ng in ngs:
        for rh in rhos:
            c = get[(rh, ng)]
            lines.append(f"{rh:.2f} & {ng} & {(c['seed_value']+1)/2:.2f} & {(c['pool_value']+1)/2:.2f} & "
                         f"{(c['sigma_J']+1)/2:.2f} & {c['quad']['striker_win']:.2f} & {c['quad']['boundary']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "table_sweep.tex"), "w").write("\n".join(lines) + "\n")
    print("wrote table_sweep.tex")


if __name__ == "__main__":
    main()
