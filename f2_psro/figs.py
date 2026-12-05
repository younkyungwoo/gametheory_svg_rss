"""Paper figures and tables for F2 (PSRO vs MAPPO, 3 Strikers vs 5 Guards).

Reads out/psro_state.json, out/final_eval.json, out/mappo_log.txt and writes
out/fig_exploitability.{pdf,png}, out/fig_meta_matrix.{pdf,png},
out/fig_quad_vs_kin.{pdf,png}, out/fig_mappo_training.{pdf,png},
out/table_validation.tex, out/table_behavior.tex, out/results.json.
Run:  python -m f2_psro.figs
"""
from __future__ import annotations

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .psro import solve_zero_sum

OUT = os.environ.get("F2_OUT", os.path.join(os.path.dirname(__file__), "out"))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "serif", "figure.dpi": 150, "savefig.bbox": "tight"})


def tex_name(n):
    """Pairing name -> LaTeX/mathtext label."""
    n = n.replace("MAPPO_Gbr", "MAPPO-G(BR)").replace("MAPPO_S", "MAPPO-S").replace("MAPPO_G", "MAPPO-G")
    n = n.replace("_", " ")
    return n.replace("sigmaS*", r"$\sigma_S^\star$").replace("sigmaG*", r"$\sigma_G^\star$")


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)


def main():
    st = json.load(open(os.path.join(OUT, "psro_state.json")))
    fe_path = os.path.join(OUT, "final_eval.json")
    fe = json.load(open(fe_path)) if os.path.exists(fe_path) else {}
    hist = st["hist"]
    it = np.array([h["iter"] for h in hist])
    expl = np.array([h["expl"] for h in hist])
    gS = np.array([h["gap_S"] for h in hist]); gG = np.array([h["gap_G"] for h in hist])
    v = np.array([h["v"] for h in hist])
    results = dict(psro_iterations=hist)

    # ---------------- exploitability curve
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    ax[0].plot(it, expl, "o-", color="k", ms=3, label=r"$\widehat{\mathrm{Expl}}_k$ (PSRO, CEM oracle)")
    ax[0].plot(it, gS, "^--", color="#d62728", ms=3, lw=1, label=r"Striker BR gain $J(\beta_S,\sigma_G)-v_k$")
    ax[0].plot(it, gG, "v--", color="#1f77b4", ms=3, lw=1, label=r"Guard BR gain $v_k-J(\sigma_S,\beta_G)$")
    ex = fe.get("exploit", {})
    if "psro" in ex:
        ax[0].scatter([it[-1] + 0.6], [ex["psro"]["expl"]], marker="*", s=80, color="k", zorder=5,
                      label="PSRO final, indep. exploiters")
    if "mappo" in ex:
        ax[0].axhline(ex["mappo"]["expl"], color="#9467bd", ls=":", lw=1.5,
                      label=f"MAPPO self-play, indep. exploiters ({ex['mappo']['expl']:.2f})")
    ax[0].axhline(0, color="0.7", lw=0.6)
    k_or = next((h["iter"] for h in hist if h.get("J_brG_restarts") and len(h["J_brG_restarts"]) > 1), None)
    if k_or:                 # Guard oracle strengthened mid-run (2 restarts x 12 CEM iters); none if it was used from k = 0
        ax[0].axvline(k_or - 0.5, color="0.6", ls="--", lw=0.8)
        ax[0].text(k_or - 0.65, 0.8 * ax[0].get_ylim()[1], "stronger Guard\noracle from here",
                   fontsize=6, va="top", ha="right", color="0.4")
    ax[0].set_xlabel("PSRO iteration $k$"); ax[0].set_ylabel("exploitability (payoff units, $J\\in[-1,1]$)")
    top = max([np.max(expl), np.max(gS), np.max(gG)] + [ex[k]["expl"] for k in ("psro", "mappo") if k in ex])
    ax[0].set_ylim(min(-0.05, np.min(np.r_[gS, gG]) - 0.05), 1.1 * top + 0.05)
    ax[0].legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.28), ncol=2)
    ax[1].plot(it, 0.5 * (v + 1), "o-", color="k", ms=3)
    ax[1].set_xlabel("PSRO iteration $k$"); ax[1].set_ylabel("meta-game Striker win prob.")
    ax[1].set_ylim(0, 1)
    save(fig, "fig_exploitability")

    # ---------------- meta matrix heatmap
    M = np.array(st["M"])
    sS, sG, vv = solve_zero_sum(M)
    nS, nG = M.shape
    fig = plt.figure(figsize=(0.35 * nG + 2.2, 0.32 * nS + 1.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[nG, 1.4], height_ratios=[1.4, nS], wspace=0.05, hspace=0.05)
    axm = fig.add_subplot(gs[1, 0])
    im = axm.imshow(0.5 * (M + 1), cmap="RdBu_r", vmin=0, vmax=1, aspect="auto")
    axm.set_xticks(range(nG)); axm.set_xticklabels(st["namesG"][:nG], rotation=70, fontsize=6)
    axm.set_yticks(range(nS)); axm.set_yticklabels(st["namesS"][:nS], fontsize=6)
    axm.set_xlabel("Guard population"); axm.set_ylabel("Striker population")
    axt = fig.add_subplot(gs[0, 0], sharex=axm); axt.bar(range(nG), sG, color="#1f77b4"); axt.set_ylim(0, 1)
    axt.set_ylabel(r"$\sigma_G^\star$", fontsize=7); plt.setp(axt.get_xticklabels(), visible=False)
    axr = fig.add_subplot(gs[1, 1], sharey=axm); axr.barh(range(nS), sS, color="#d62728"); axr.set_xlim(0, 1)
    axr.set_xlabel(r"$\sigma_S^\star$", fontsize=7); plt.setp(axr.get_yticklabels(), visible=False)
    cb = fig.colorbar(im, ax=[axm, axr], fraction=0.04, pad=0.02); cb.set_label("Striker win prob.", fontsize=7)
    save(fig, "fig_meta_matrix")
    results["final_meta"] = dict(v=vv, striker_win=0.5 * (vv + 1),
                                 sigmaS={st["namesS"][i]: float(sS[i]) for i in np.nonzero(sS > 1e-3)[0]},
                                 sigmaG={st["namesG"][j]: float(sG[j]) for j in np.nonzero(sG > 1e-3)[0]})

    # ---------------- MAPPO training curve
    fig, ax = plt.subplots(figsize=(3.6, 2.3)); any_curve = False
    for fn, col, ls, lab in [("mappo_log.txt", "#9467bd", "-", "MAPPO self-play"),
                             ("mappo_gbr_v1_log.txt", "#ff7f0e", ":", "MAPPO-G vs PSRO Strikers, DAgger(6)+PPO"),
                             ("mappo_gbr_log.txt", "#ff7f0e", "-", "MAPPO-G vs PSRO Strikers, DAgger(14)+PPO+BC reg.")]:
        mlog = os.path.join(OUT, fn)
        if not os.path.exists(mlog):
            continue
        rows = [json.loads(l) for l in open(mlog) if l.strip()]
        rows = [r for r in rows if "it" in r]
        if rows:
            x = [r["min"] for r in rows]; y = [r["selfplay_striker_win"] for r in rows]
            ax.plot(x, y, color=col, lw=1, ls=ls, label=lab); any_curve = True
    if any_curve:
        ax.set_xlabel("wall-clock training time (min)"); ax.set_ylabel("Striker win rate (training rollouts)"); ax.set_ylim(0, 1.02)
        ax.legend(fontsize=6.5, frameon=False, loc="lower right")
        save(fig, "fig_mappo_training")
    else:
        plt.close(fig)
    # ---------------- PSRO vs MAPPO table
    ex = fe.get("exploit", {})
    if ex:
        T = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Policy pair & $J$ (self) & $J(\beta_S,\cdot)$ & $J(\cdot,\beta_G)$ & $\widehat{\mathrm{Expl}}$ \\", r"\midrule"]
        if "psro" in ex:
            e = ex["psro"]; T.append(f"PSRO $(\\sigma_S^\\star,\\sigma_G^\\star)$ & {e['J_self']:+.2f} & {e['J_brS']:+.2f} & {e['J_brG']:+.2f} & {e['expl']:.2f} \\\\")
        if "mappo" in ex:
            e = ex["mappo"]; T.append(f"MAPPO self-play & {e['J_self']:+.2f} & {e['J_brS']:+.2f} & {e['J_brG']:+.2f} & {e['expl']:.2f} \\\\")
        if "mappo_gbr" in ex:
            e = ex["mappo_gbr"]; T.append(f"$\\sigma_S^\\star$ vs MAPPO-G (BR to PSRO Strikers) & {e['J_vs_sigmaS']:+.2f} & {e['J_brS']:+.2f} & -- & -- \\\\")
        T += [r"\bottomrule", r"\end{tabular}"]
        open(os.path.join(OUT, "table_psro_vs_mappo.tex"), "w").write("\n".join(T))

    # ---------------- validation (quad vs kin) + behavior
    val = fe.get("validation", {})
    if val:
        names = list(val)
        q = [val[n]["quad"]["striker_win"] for n in names]
        k = [val[n]["kin"]["striker_win"] for n in names]
        nq = [val[n]["quad"]["n"] for n in names]
        fig, ax = plt.subplots(figsize=(7.0, 2.4))
        x = np.arange(len(names))
        eq = [1.96 * np.sqrt(p * (1 - p) / max(n, 1)) for p, n in zip(q, nq)]
        ek = [1.96 * np.sqrt(p * (1 - p) / max(val[n]["kin"]["n"], 1)) for p, n in zip(k, names)]
        ax.bar(x - 0.2, k, 0.4, yerr=ek, capsize=2, ecolor="0.35", label="kinematic (T1) training tier", color="0.65")
        ax.bar(x + 0.2, q, 0.4, yerr=eq, capsize=2, label="MuJoCo full quadrotor", color="#2ca02c")
        ax.set_xticks(x); ax.set_xticklabels([tex_name(n) for n in names], rotation=30, ha="right", fontsize=6.5)
        ax.set_ylabel("Striker win rate"); ax.set_ylim(0, 1); ax.legend(fontsize=7, frameon=False)
        save(fig, "fig_quad_vs_kin")
        lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
                 r"Pairing & Win (kin) & Win (quad) & Exch./match & Friendly fire & Bound. exits & CBF interv. \\",
                 r"\midrule"]
        for n in names:
            a, b = val[n]["kin"], val[n]["quad"]
            lines.append(f"{tex_name(n)} & {a['striker_win']:.2f} & {b['striker_win']:.2f} & "
                         f"{b['exchanges_per_match']:.2f} & {b['friendly_fire_per_match']:.2f} & "
                         f"{b['boundary_exits_per_match']:.2f} & {b['cbf_intervention_rate']:.2f} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        open(os.path.join(OUT, "table_validation.tex"), "w").write("\n".join(lines))
        key = "sigmaS* vs sigmaG*"
        rows = [(key, val[key]["quad"])] + ([("MAPPO_S vs MAPPO_G", val["MAPPO_S vs MAPPO_G"]["quad"])]
                                            if "MAPPO_S vs MAPPO_G" in val else [])
        L = [r"\begin{tabular}{lcc}" if len(rows) == 2 else r"\begin{tabular}{lc}", r"\toprule",
             "Metric (MuJoCo quadrotor) & " + " & ".join(tex_name(r[0]) for r in rows) + r" \\", r"\midrule"]
        for mk, lab in [("guard_depth_m", "Guard mean distance to port (m)"),
                        ("intercept_dist_port_m", "Interdiction distance to port (m)"),
                        ("intercept_headon_frac", "Interdictions head-on/crossing (frac.)"),
                        ("intercept_pair_frac", r"Interdictions with $\geq$2 Guards within 1 m"),
                        ("guard_lost_redundant_frac", "Guards lost that were redundant (frac.)"),
                        ("striker_initiated_ram_frac", "Interdictions initiated by Striker sweep"),
                        ("entry_axis_entropy", "Entry-axis entropy (rel. to spawn, norm.)"),
                        ("feint_used", "Strikers executing a feint (frac.)"),
                        ("exchanges_per_match", "Exchanges per match"),
                        ("friendly_fire_per_match", "Friendly fire per match"),
                        ("boundary_exits_per_match", "Boundary exits per match"),
                        ("deadlocks_per_match", "Deadlocks per match"),
                        ("cbf_intervention_rate", "CBF intervention rate")]:
            L.append(lab + " & " + " & ".join(f"{r[1].get(mk, float('nan')):.2f}" for r in rows) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}"]
        open(os.path.join(OUT, "table_behavior.tex"), "w").write("\n".join(L))
    results.update(final_eval=fe)
    json.dump(results, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=float)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
