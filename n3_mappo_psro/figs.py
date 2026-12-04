"""Figures, tables and results.json for n3 (PSRO with a MAPPO best-response oracle).

Reads out/state.json, out/exploit.json, out/validation.json, out/ckpt/*_log.txt and the f2 CEM-PSRO
state/final_eval for reference. Writes out/fig_*.{pdf,png}, out/table_*.tex, out/results.json.
Run:  python -m n3_mappo_psro.figs
"""
from __future__ import annotations

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .common import OUT, CK, ROOT, solve_zero_sum

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "serif", "mathtext.fontset": "dejavuserif",
                     "figure.dpi": 150, "savefig.bbox": "tight"})
F2 = os.path.join(ROOT, "f2_psro", "out")
CS, CG, CK_, CH = "#d62728", "#1f77b4", "0.15", "#9467bd"


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else {}


def train_rows(path):
    p = path.replace(".pt", "_log.txt")
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p) if l.strip().startswith("{")]


def main():
    st = jload(os.path.join(OUT, "state.json"))
    ex = jload(os.path.join(OUT, "exploit.json"))
    val = jload(os.path.join(OUT, "validation.json"))
    f2 = jload(os.path.join(F2, "psro_state.json"))
    f2fe = jload(os.path.join(F2, "final_eval.json"))
    hist = st.get("hist", [])
    k0 = len(f2["hist"])                         # n3 iteration k is drawn at x = k0 + k
    results = dict(n3_iterations=hist, final=st.get("final"), exploit=ex, validation=val)

    # ------------------------------------------------ exploitability per iteration
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.6, 1]))
    fi = np.array([h["iter"] for h in f2["hist"]]); fe = np.array([h["expl"] for h in f2["hist"]])
    ax[0].plot(fi, fe, "o-", color="0.6", ms=3, lw=1, label=r"CEM-PSRO (f2): $\widehat{\mathrm{Expl}}_k$, CEM oracle")
    if hist:
        x = k0 + np.array([h["iter"] for h in hist])
        ax[0].plot(x, [h["expl_mappo"] for h in hist], "o-", color=CK_, ms=3.5, label=r"MAPPO-PSRO: $\widehat{\mathrm{Expl}}_k$, MAPPO oracle")
        ax[0].plot(x, [h["expl_cem"] for h in hist], "s--", color="0.45", ms=3, lw=1, label="same iterations, CEM shadow oracle")
        ax[0].plot(x, [h["expl_hybrid"] for h in hist], "D:", color=CH, ms=3, lw=1, label="hybrid (better BR per team)")
        ax[0].plot(x, [h["gapS_mappo"] for h in hist], "^-", color=CS, ms=3, lw=0.8, alpha=0.8, label=r"MAPPO Striker BR gain $J(\beta_S,\sigma_G)-v_k$")
        ax[0].plot(x, [h["gapG_mappo"] for h in hist], "v-", color=CG, ms=3, lw=0.8, alpha=0.8, label=r"MAPPO Guard BR gain $v_k-J(\sigma_S,\beta_G)$")
    ax[0].axvline(k0 - 0.5, color="0.6", ls="--", lw=0.8)
    ax[0].text(k0 - 0.4, 0.97, "MAPPO oracle\nfrom here", transform=ax[0].get_xaxis_transform(), fontsize=6, va="top", color="0.35")
    xs = (k0 + len(hist)) + 0.6
    e_old = f2fe.get("exploit", {}).get("psro", {})
    if e_old:
        ax[0].scatter([k0 - 1 + 0.6], [e_old["expl"]], marker="*", s=70, color="0.6", zorder=5, label="CEM-PSRO final, CEM exploiters")
    if "mappo_old" in ex and "expl" in ex["mappo_old"]:
        ax[0].scatter([k0 - 1 + 0.6], [ex["mappo_old"]["expl"]], marker="P", s=45, color="0.6", zorder=5,
                      label="CEM-PSRO final, MAPPO exploiters")
    if "cem_new" in ex and "expl" in ex["cem_new"]:
        ax[0].scatter([xs], [ex["cem_new"]["expl"]], marker="*", s=70, color=CK_, zorder=5, label="MAPPO-PSRO final, CEM exploiters")
    if "mappo_new" in ex and "expl" in ex["mappo_new"]:
        ax[0].scatter([xs], [ex["mappo_new"]["expl"]], marker="P", s=45, color=CK_, zorder=5, label="MAPPO-PSRO final, MAPPO exploiters")
    ax[0].axhline(0, color="0.75", lw=0.6)
    ax[0].set_xlabel("PSRO iteration $k$ (f2 CEM-PSRO 0–%d, then MAPPO oracle)" % (k0 - 1))
    ax[0].set_ylabel("exploitability ($J\\in[-1,1]$)")
    ax[0].legend(fontsize=5.8, frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.22), ncol=2)
    fv = np.array([h["v"] for h in f2["hist"]])
    ax[1].plot(fi, 0.5 * (fv + 1), "o-", color="0.6", ms=3, lw=1, label="CEM-PSRO")
    if hist:
        vv = [h["v"] for h in hist] + ([st["final"]["v"]] if st.get("final") else [])
        xx = k0 + np.arange(len(vv))
        ax[1].plot(xx, 0.5 * (np.array(vv) + 1), "o-", color=CK_, ms=3, label="MAPPO-PSRO")
    ax[1].axvline(k0 - 0.5, color="0.6", ls="--", lw=0.8)
    ax[1].set_xlabel("PSRO iteration $k$"); ax[1].set_ylabel("meta-game Striker win prob."); ax[1].set_ylim(0, 1)
    ax[1].legend(fontsize=6.5, frameon=False, loc="lower right")
    save(fig, "fig_exploitability")

    # ------------------------------------------------ meta matrix
    if st.get("M"):
        M = np.array(st["M"])
        fin = st.get("final")
        if fin:
            sS, sG = np.array(fin["sigmaS"]), np.array(fin["sigmaG"])
        else:
            sS, sG, _ = solve_zero_sum(M)
        nS, nG = M.shape
        nmS, nmG = [m["name"] for m in st["mS"]][:nS], [m["name"] for m in st["mG"]][:nG]
        fig = plt.figure(figsize=(0.3 * nG + 2.4, 0.27 * nS + 1.8))
        gs = fig.add_gridspec(2, 2, width_ratios=[nG, 1.6], height_ratios=[1.6, nS], wspace=0.05, hspace=0.05)
        axm = fig.add_subplot(gs[1, 0])
        im = axm.imshow(0.5 * (M + 1), cmap="RdBu_r", vmin=0, vmax=1, aspect="auto")
        axm.set_xticks(range(nG)); axm.set_xticklabels(nmG, rotation=75, fontsize=5.5)
        axm.set_yticks(range(nS)); axm.set_yticklabels(nmS, fontsize=5.5)
        n0S = sum(m["type"] == "theta" for m in st["mS"][:nS]); n0G = sum(m["type"] == "theta" for m in st["mG"][:nG])
        axm.axhline(n0S - 0.5, color="k", lw=0.8); axm.axvline(n0G - 0.5, color="k", lw=0.8)
        for tl in axm.get_xticklabels()[n0G:] + axm.get_yticklabels()[n0S:]:
            tl.set_fontweight("bold")
        axm.set_xlabel("Guard population (scripted | neural N_G$k$)"); axm.set_ylabel("Striker population (scripted | neural N_S$k$)")
        axt = fig.add_subplot(gs[0, 0], sharex=axm); axt.bar(range(nG), sG, color=CG); axt.set_ylim(0, 1)
        axt.set_ylabel(r"$\sigma_G^\star$", fontsize=7); plt.setp(axt.get_xticklabels(), visible=False)
        axr = fig.add_subplot(gs[1, 1], sharey=axm); axr.barh(range(nS), sS, color=CS); axr.set_xlim(0, 1)
        axr.set_xlabel(r"$\sigma_S^\star$", fontsize=7); plt.setp(axr.get_yticklabels(), visible=False)
        cb = fig.colorbar(im, ax=[axm, axr], fraction=0.04, pad=0.02); cb.set_label("Striker win prob. (512 matches, CRN)", fontsize=7)
        save(fig, "fig_meta_matrix")

    # ------------------------------------------------ training curves
    curves = []
    for h in hist:
        for tm in "SG":
            p = os.path.join(CK, f"N_{tm}{h['iter']}.pt")
            curves.append((tm, h["iter"], train_rows(p), h))
    xs_ = {tm: [(f"X_{t}_{tm}.pt", t) for t in ("old", "new")] for tm in "SG"}
    if curves or any(os.path.exists(os.path.join(CK, f)) for tm in "SG" for f, _ in xs_[tm]):
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=False)
        cmap = plt.get_cmap("viridis")
        K = max(1, len(hist))
        for tm, k, rows, h in curves:
            a = ax[0 if tm == "S" else 1]
            if rows:
                y = [r["win"] for r in rows]
                a.plot([r["min"] for r in rows], y, color=cmap(k / max(1, K - 1) * 0.85), lw=0.9, label=f"in-loop BR, $k$={k}")
        for i, tm in enumerate("SG"):
            for f, t in xs_[tm]:
                rows = train_rows(os.path.join(CK, f))
                if rows:
                    ax[i].plot([r["min"] for r in rows], [r["win"] for r in rows], color="k" if t == "new" else "0.55",
                               ls="--", lw=1.1, label=f"exploiter vs {'MAPPO' if t == 'new' else 'CEM'}-PSRO $\\sigma^\\star$")
            ax[i].set_xlabel("wall-clock training time (min)")
            ax[i].set_ylabel(("Striker" if tm == "S" else "Guard") + " win rate (training rollouts)")
            ax[i].set_title(("Striker" if tm == "S" else "Guard") + " best responses (residual MAPPO)", fontsize=8)
            ax[i].legend(fontsize=5.5, frameon=False, ncol=2)
        save(fig, "fig_training")

    # ------------------------------------------------ comparison table (both PSRO variants x both exploiter types)
    rows = []
    def cell(d, k):
        return f"{d[k]:+.3f}" if d and k in d else "--"
    old_c = f2fe.get("exploit", {}).get("psro", {})
    old_m, new_c, new_m = ex.get("mappo_old", {}), ex.get("cem_new", {}), ex.get("mappo_new", {})
    tab = dict(
        old=dict(J=ex.get("J_sigma_old"), cem=dict(J_S=old_c.get("J_brS"), J_G=old_c.get("J_brG"), expl=old_c.get("expl"),
                                                     note="f2 final_eval: 2 restarts x 14 it x 36 x 256, 2048 eval seeds"),
                 mappo=dict(J_S=old_m.get("J_S"), J_G=old_m.get("J_G"), expl=old_m.get("expl"))),
        new=dict(J=ex.get("J_sigma_new"), cem=dict(J_S=new_c.get("J_S"), J_G=new_c.get("J_G"), expl=new_c.get("expl")),
                 mappo=dict(J_S=new_m.get("J_S"), J_G=new_m.get("J_G"), expl=new_m.get("expl"))))
    for t in ("old", "new"):
        c, m = tab[t]["cem"], tab[t]["mappo"]
        if None not in (c["J_S"], m["J_S"]) and None not in (c["J_G"], m["J_G"]):
            tab[t]["hybrid"] = dict(J_S=max(c["J_S"], m["J_S"]), J_G=min(c["J_G"], m["J_G"]))
            tab[t]["hybrid"]["expl"] = tab[t]["hybrid"]["J_S"] - tab[t]["hybrid"]["J_G"]
    results["comparison"] = tab
    f = lambda x, s="+": "--" if x is None else (f"{x:+.3f}" if s == "+" else f"{x:.3f}")
    L = [r"\begin{tabular}{llcccc}", r"\toprule",
         r"$\sigma^\star$ & exploiter & $J(\sigma_S^\star,\sigma_G^\star)$ & $J(\beta_S,\sigma_G^\star)$ & $J(\sigma_S^\star,\beta_G)$ & $\widehat{\mathrm{Expl}}$ \\",
         r"\midrule"]
    for t, lab in (("old", "CEM-PSRO (f2)"), ("new", "MAPPO-PSRO (n3)")):
        for kind, kl in (("cem", "CEM (scripted family)"), ("mappo", "MAPPO (residual)"), ("hybrid", "better of both")):
            d = tab[t].get(kind, {})
            L.append(f"{lab} & {kl} & {f(tab[t]['J'])} & {f(d.get('J_S'))} & {f(d.get('J_G'))} & {f(d.get('expl'), '')} \\\\")
        L.append(r"\midrule" if t == "old" else r"\bottomrule")
    L.append(r"\end{tabular}")
    open(os.path.join(OUT, "table_exploitability.tex"), "w").write("\n".join(L))

    # ------------------------------------------------ per-iteration table
    if hist:
        L = [r"\begin{tabular}{rrrcccccc}", r"\toprule",
             r"$k$ & $|\Pi_S|$ & $|\Pi_G|$ & $v_k$ & $J(\beta^{\rm MAPPO}_S)$ & $J(\beta^{\rm MAPPO}_G)$ & $J(\beta^{\rm CEM}_S)$ & $J(\beta^{\rm CEM}_G)$ & Expl (MAPPO / CEM / hyb.) \\",
             r"\midrule"]
        for h in hist:
            L.append(f"{h['iter']} & {h['nS']} & {h['nG']} & {h['v']:+.3f} & {h['J_brS_mappo']:+.3f} & {h['J_brG_mappo']:+.3f} & "
                     f"{h['J_brS_cem']:+.3f} & {h['J_brG_cem']:+.3f} & {h['expl_mappo']:.3f} / {h['expl_cem']:.3f} / {h['expl_hybrid']:.3f} \\\\")
        L += [r"\bottomrule", r"\end{tabular}"]
        open(os.path.join(OUT, "table_iterations.tex"), "w").write("\n".join(L))

    # ------------------------------------------------ quad validation table + figure
    q = val.get("quad", {})
    if q:
        names = list(q)
        fig, ax = plt.subplots(figsize=(4.6, 2.4))
        x = np.arange(len(names))
        kq = [q[n]["quad"]["striker_win"] for n in names]; kk = [q[n]["kin"]["striker_win"] for n in names]
        e = lambda p, n: 1.96 * np.sqrt(p * (1 - p) / n)
        ax.bar(x - 0.2, kk, 0.4, yerr=[e(p, q[n]["kin"]["n"]) for p, n in zip(kk, names)], capsize=2, color="0.65", label="T1 kinematic tier")
        ax.bar(x + 0.2, kq, 0.4, yerr=[e(p, q[n]["quad"]["n"]) for p, n in zip(kq, names)], capsize=2, color="#2ca02c", label="MuJoCo quadrotor")
        lab = lambda n: n.replace("sigma_S*", r"$\sigma_S^\star$").replace("sigma_G*", r"$\sigma_G^\star$").replace("sigma*", r"$\sigma^\star$")
        ax.set_xticks(x); ax.set_xticklabels([lab(n) for n in names], rotation=20, ha="right", fontsize=6.5)
        ax.set_ylabel("Striker win rate"); ax.set_ylim(0, 1); ax.legend(fontsize=6.5, frameon=False, loc="lower right")
        save(fig, "fig_quad_vs_kin")
        L = [r"\begin{tabular}{l" + "c" * len(names) + "}", r"\toprule",
             "Metric (MuJoCo quadrotor, 200 matches) & " + " & ".join(lab(n) for n in names) + r" \\", r"\midrule"]
        for mk, lb in [("striker_win", "Striker win (quad)"), ("striker_win_kin", "Striker win (T1, same initial states)"),
                       ("exchanges_per_match", "Exchanges per match"),
                       ("guard_depth_m", "Guard mean distance to port (m)"),
                       ("intercept_headon_frac", "Interdictions head-on/crossing (frac.)"),
                       ("intercept_pair_frac", r"Interdictions with $\geq$2 Guards within 1 m"),
                       ("guard_lost_redundant_frac", "Guards lost that were redundant (frac.)$^\\dagger$"),
                       ("entry_axis_entropy", "Entry-axis entropy (norm.)"),
                       ("friendly_fire_per_match", "Friendly fire per match"),
                       ("boundary_exits_per_match", "Boundary exits per match"),
                       ("deadlocks_per_match", "Deadlocks per match"),
                       ("cbf_intervention_rate", "CBF intervention rate"), ("mean_t_end", "Match length (s)")]:
            vals = [(q[n]["kin"]["striker_win"] if mk == "striker_win_kin" else q[n]["quad"].get(mk, float("nan"))) for n in names]
            L.append(lb + " & " + " & ".join(f"{v:.2f}" for v in vals) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}"]
        open(os.path.join(OUT, "table_validation.tex"), "w").write("\n".join(L))
    json.dump(results, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=float)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
