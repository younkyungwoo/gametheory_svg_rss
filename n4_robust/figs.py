"""Figures and LaTeX tables for N4 (robust opponent constraints).
Run: python -m n4_robust.figs
"""
from __future__ import annotations

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .common import OUT

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "serif", "figure.dpi": 150, "savefig.bbox": "tight",
                     "axes.grid": True, "grid.color": "0.9", "grid.linewidth": 0.6, "legend.frameon": False})
# categorical slots (validated reference palette): 1 blue, 2 orange, 3 aqua, 4 yellow
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
TEAM_C = {"G": C1, "S": C2}
FORM_LS = {"t0": dict(ls="-", marker="o"), "t1": dict(ls="--", marker="s")}
OPP_C = {"sigma": C1, "ram": C2}
RHO = 5.0 / 6.0


def _save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)


def _curve(rate):
    k = np.array(sorted(float(x) for x in rate))
    v = np.array([rate[str(x)] if str(x) in rate else rate[f"{x}"] for x in k])
    return k, v


def fig_feasibility(F):
    P, Ch = F["pointwise"], F["chase"]
    fig, ax = plt.subplots(1, 4, figsize=(10.2, 2.35))
    for team, tname in (("G", "Guard vs Strikers"), ("S", "Striker vs Guards")):
        for form in ("t0", "t1"):
            st = dict(color=TEAM_C[team], ms=3, lw=1.6, **FORM_LS[form])
            r = P.get(f"boundary_h0|{team}|{form}|open")
            if r:
                k, v = _curve({str(float(a)): b for a, b in r["rate"].items()})
                ax[0].plot(k, v, label=f"{tname}, {form.upper()}", **st)
            r = P.get(f"onpolicy|{team}|{form}|walls")
            if r:
                k, v = _curve({str(float(a)): b for a, b in r["rate"].items()})
                ax[1].plot(k, v, **st)
            for j, env in ((2, "open"), (3, "arena"), (2, "dodge")):
                if env == "dodge" and team == "S":
                    continue        # never captured; stated in the caption
                pts = sorted([(c["kappa"], c["capture"] + c["boundary"]) for c in Ch.values()
                              if c["env"] == env and c["own"] == team and c["form"] == form and c["n_p"] == 1])
                if pts:
                    x, y = zip(*pts)
                    if env == "dodge":
                        ax[j].plot(x, y, color=C3, ms=3, lw=1.6, mfc="white", **FORM_LS[form],
                                   label=f"Guard, lateral-dodge nominal, {form.upper()}")
                    else:
                        ax[j].plot(x, y, **st)
    ax[0].set_title("(a) one opponent, on $h=0$", fontsize=8)
    ax[0].set_ylabel("robust set empty (fraction)")
    ax[1].set_title(r"(b) 3 vs 5 states ($\sigma^*$ play), walls", fontsize=8)
    ax[2].set_title(r"(c) one pursuer in $\mathcal{D}$, open space", fontsize=8)
    ax[2].legend(fontsize=6, loc="center right")
    ax[3].set_title(r"(d) one pursuer in $\mathcal{D}$, 10×10×5 m arena", fontsize=8)
    ax[2].set_ylabel("loss within 10 s (fraction)")
    for a in ax:
        a.set_xlabel(r"capability scale $\kappa$")
        a.set_xlim(-0.02, 1.02); a.set_ylim(-0.03, 1.03)
        a.axvline(RHO, color="0.45", lw=0.8, ls=":")
    ax[0].text(RHO - 0.02, 0.55, r"$\kappa = v_G/v_S$", rotation=90, ha="right", va="center", fontsize=7, color="0.35")
    ax[0].legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    _save(fig, "fig_feasibility")


def _series(K, team, opp, form, key, mask="assign"):
    xs, ys = [], []
    for kp in (0.0, 0.25, 0.5, 0.75, 1.0):
        s = K.get(f"{team}|{opp}|{form}|{kp}|{mask}")
        if s is not None and key(s) is not None:
            xs.append(kp); ys.append(key(s))
    return xs, ys


def fig_tradeoff(T):
    K = T["kin"]
    metrics = [("own unintended losses / match", lambda s: s["own_unint"]),
               ("Striker win rate", lambda s: s["win"]),
               ("robust constraint violated after QP", lambda s: s.get("slack_rate")),
               ("own losses to walls + friendly / match", None)]
    fig, ax = plt.subplots(2, 3, figsize=(8.4, 4.6))
    for r, team in enumerate(("G", "S")):
        opp_lbl = {"G": {"sigma": r"vs $\sigma_S^*$", "ram": "vs rammer Strikers"}, "S": {"sigma": r"vs $\sigma_G^*$", "ram": "vs aggressive Guards"}}[team]
        for c, (yl, fn) in enumerate(metrics[:3]):
            a = ax[r, c]
            for opp in ("sigma", "ram"):
                for form in ("t0", "t1"):
                    x, y = _series(K, team, opp, form, fn)
                    a.plot(x, y, color=OPP_C[opp], ms=3, lw=1.5, label=f"{opp_lbl[opp]}, {form.upper()}", **FORM_LS[form])
                b = K.get(f"{team}|{opp}|base|-|assign")
                if b is not None and fn(b) is not None:
                    a.plot([-0.18], [fn(b)], marker="*", ms=8, color=OPP_C[opp], ls="none")
                elif b is not None and c == 2:
                    a.plot([-0.18], [0.0], marker="*", ms=8, color=OPP_C[opp], ls="none")
            a.set_xticks([-0.18, 0, 0.25, 0.5, 0.75, 1.0]); a.set_xticklabels(["off", "0", ".25", ".5", ".75", "1"])
            a.set_ylabel(yl)
            if r == 1:
                a.set_xlabel(r"capability scale $\kappa$ of $\mathcal{D}$")
        ax[r, 0].set_title((r"Guards filtered ($\sigma_G^*$)" if team == "G" else r"Strikers filtered ($\sigma_S^*$)"), fontsize=8, loc="left")
        ax[r, 0].legend(fontsize=6, loc="best")
    fig.tight_layout()
    _save(fig, "fig_tradeoff")


def fig_pareto(T):
    K = T["kin"]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for j, team in enumerate(("G", "S")):
        a = ax[j]
        opp_lbl = {"G": {"sigma": r"vs $\sigma_S^*$", "ram": "vs rammers"}, "S": {"sigma": r"vs $\sigma_G^*$", "ram": "vs aggressive G"}}[team]
        for opp in ("sigma", "ram"):
            b = K.get(f"{team}|{opp}|base|-|assign")
            own_win = (lambda s: 1 - s["win"]) if team == "G" else (lambda s: s["win"])
            for form in ("t0", "t1"):
                x, y = _series(K, team, opp, form, lambda s: s["own_unint"])
                _, w = _series(K, team, opp, form, own_win)
                a.plot(x and y, w, color=OPP_C[opp], ms=3, lw=1.2, label=f"{opp_lbl[opp]}, {form.upper()}", **FORM_LS[form])
                if form == "t1":
                    for kp, xx, yy in zip(x, y, w):
                        if kp in (0.0, 1.0):
                            a.annotate(f"κ={kp:g}", (xx, yy), fontsize=6, xytext=(3, 2), textcoords="offset points", color="0.3")
            if b is not None:
                a.plot([b["own_unint"]], [own_win(b)], marker="*", ms=9, color=OPP_C[opp], ls="none",
                       label=f"{opp_lbl[opp]}, no robust filter")
        a.set_xlabel("own unintended losses per match")
        a.set_ylabel(("Guard" if team == "G" else "Striker") + " win rate")
        a.set_title("Guards filtered" if team == "G" else "Strikers filtered", fontsize=8, loc="left")
        a.legend(fontsize=5.8, loc="best")
    fig.tight_layout()
    _save(fig, "fig_pareto")


def fig_exploit(X):
    rows = [v for k, v in X.items() if "J_brS" in v]
    for k, v in X.items():
        v["_key"] = k
    order = lambda v: (-1, 0) if v["_key"] == "base" else ((0 if v["_key"].startswith("t1") else 1), float(v["kappa"]))
    rows = sorted(rows, key=order)
    if not rows:
        return
    lab = ["off" if r["_key"] == "base" else f"{r['_key'].split('|')[0].upper()}\n$\\kappa$={float(r['kappa']):g}" for r in rows]
    x = np.arange(len(rows))
    w = lambda J: (np.asarray(J) + 1) / 2
    fig, a = plt.subplots(figsize=(4.0, 2.6))
    a.errorbar(x - 0.1, w([r["J_sigmaS"] for r in rows]), yerr=[r["se_sigmaS"] / 2 for r in rows], color=C1, marker="o",
               ms=4, lw=0, elinewidth=1, capsize=2, label=r"$\sigma_S^*$ (equilibrium Striker)")
    a.errorbar(x + 0.1, w([r["J_brS"] for r in rows]), yerr=[r["se_brS"] / 2 for r in rows], color=C2, marker="s",
               ms=4, lw=0, elinewidth=1, capsize=2, label="CEM exploiter of these Guards")
    xb = [i for i, r in enumerate(rows) if "J_brbase_vs_this" in r]
    if xb:
        a.plot(np.array(xb), w([rows[i]["J_brbase_vs_this"] for i in xb]), color=C3, marker="^", ms=4, ls="none",
               label="exploiter of the unfiltered Guards")
    a.set_xticks(x); a.set_xticklabels(lab, fontsize=7)
    a.set_xlabel("Guard robust filter")
    a.set_ylabel("Striker win rate")
    a.set_ylim(0.5, 1.02)
    a.legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    _save(fig, "fig_exploit")


def tables(T):
    K, Q = T.get("kin", {}), T.get("quad", {})
    lines = [r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
             r"filtered & opponent & form, $\kappa$ & win$_S$ & own unint. & $\Pr[\text{any}]$ & infeas. & deadl. \\", r"\midrule"]
    for team in ("G", "S"):
        for opp in ("sigma", "ram"):
            for key in [f"{team}|{opp}|base|-|assign"] + [f"{team}|{opp}|{f}|{k}|assign" for f in ("t0", "t1") for k in (0.0, 0.5, 1.0)]:
                s = K.get(key)
                if s is None:
                    continue
                fk = "off" if "base" in key else f"{key.split('|')[2].upper()}, {float(key.split('|')[3]):g}"
                oname = {"G": {"sigma": r"$\sigma_S^*$", "ram": "rammers"}, "S": {"sigma": r"$\sigma_G^*$", "ram": "aggr. G"}}[team][opp]
                lines.append(f"{'Guards' if team == 'G' else 'Strikers'} & {oname} & {fk} & {s['win']:.2f} & {s['own_unint']:.2f} & "
                             f"{s['p_any_unint']:.2f} & {s.get('slack_rate', 0):.3f} & {s['deadlocks']:.2f} \\\\")
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "table_tradeoff.tex"), "w").write("\n".join(lines) + "\n")
    if Q:
        lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule", r"setting & win$_S$ kin & win$_S$ quad & unint. kin & unint. quad \\", r"\midrule"]
        for key, q in Q.items():
            k = K.get(key, {})
            lines.append(f"{key.replace('|assign', '').replace('|', ' ').replace('_', ' ')} & {k.get('win', float('nan')):.2f} & {q['win']:.2f} & "
                         f"{k.get('own_unint', float('nan')):.2f} & {q['own_unint']:.2f} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        open(os.path.join(OUT, "table_quad.tex"), "w").write("\n".join(lines) + "\n")


def main():
    p = lambda n: os.path.join(OUT, n)
    if os.path.exists(p("feasibility.json")):
        F = json.load(open(p("feasibility.json")))
        if "pointwise" in F and "chase" in F:
            fig_feasibility(F)
    if os.path.exists(p("tradeoff.json")):
        T = json.load(open(p("tradeoff.json")))
        if "kin" in T:
            fig_tradeoff(T); fig_pareto(T); tables(T)
    if os.path.exists(p("exploit.json")):
        fig_exploit(json.load(open(p("exploit.json"))))


if __name__ == "__main__":
    main()
