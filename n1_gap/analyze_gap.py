"""Collect every N1 run (out/runs/*.npz) and margin solve (out/margins/*.jsonl) into out/results.json, print
the README tables, and draw the figures (PDF + PNG, serif).

    JAX_PLATFORMS=cpu python analyze_gap.py

Metrics per run (400 states; T0 = the f1_hj lookahead rollout from the same state; V = original HJ value):
  agree_t0      outcome == T0 outcome           agree_signV   outcome == sign(V) prediction
  G|V>0         Guard win rate where V > 0       S|V<=0        Striker win rate where V <= 0
95 % intervals: percentile bootstrap over states (2000 resamples); before/after differences are paired
(same states) with an exact McNemar test on the agreement indicator.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import F1, OUT  # noqa: E402

RNG = np.random.default_rng(0)
B = 2000


def metrics(o, v0, ot0):
    pred = np.where(v0 <= 0, 1, -1)
    return dict(agree_t0=float((o == ot0).mean()), agree_signV=float((o == pred).mean()),
                G_given_Vg=float((o[pred == -1] == -1).mean()), S_given_Vs=float((o[pred == 1] == 1).mean()),
                striker_win=float((o == 1).mean()))


def boot_ci(o, v0, ot0):
    n = len(o)
    idx = RNG.integers(0, n, (B, n))
    out = {k: [] for k in ("agree_t0", "agree_signV", "G_given_Vg", "S_given_Vs")}
    for b in range(B):
        m = metrics(o[idx[b]], v0[idx[b]], ot0[idx[b]])
        for k in out:
            out[k].append(m[k])
    return {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for k, v in out.items()}


def paired(o_a, o_b, v0, ot0):
    """after (b) - before (a): bootstrap CI of the differences and exact McNemar p on agreement with T0 / sign V."""
    from scipy.stats import binomtest
    n = len(o_a)
    idx = RNG.integers(0, n, (B, n))
    keys = ("agree_t0", "agree_signV", "G_given_Vg", "S_given_Vs")
    d = {k: [] for k in keys}
    for b in range(B):
        ma, mb = metrics(o_a[idx[b]], v0[idx[b]], ot0[idx[b]]), metrics(o_b[idx[b]], v0[idx[b]], ot0[idx[b]])
        for k in keys:
            d[k].append(mb[k] - ma[k])
    res = {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for k, v in d.items()}
    pred = np.where(v0 <= 0, 1, -1)
    for name, ref in (("t0", ot0), ("signV", pred)):
        a_ok, b_ok = o_a == ref, o_b == ref
        n01, n10 = int((~a_ok & b_ok).sum()), int((a_ok & ~b_ok).sum())
        res[f"mcnemar_{name}"] = dict(fixed=n01, broken=n10,
                                      p=float(binomtest(n01, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0)
    return res


def load_runs():
    runs = {}
    for p in sorted(glob.glob(os.path.join(OUT, "runs", "*.npz"))):
        name = os.path.basename(p)[:-4]
        z = np.load(p)
        runs[name] = dict(o=z["o"], v0=z["v0"], o_t0=z["o_t0"], n_cross=z["n_cross"], min_d2=z["min_d2"],
                          min_d3=z["min_d3"], max_dz=z["max_dz"], n_friendly_g=z["n_friendly_g"], t_end=z["t_end"])
    # the original f1_hj no-CBF quad run (same 400 states)
    q = np.load(os.path.join(F1, "out", "quad_2v1_nocbf_outcomes.npz"))
    runs["2v1_quad_base_nocbf"] = dict(o=q["o_quad"], v0=q["v0"], o_t0=q["o_t0"])
    return runs


def main():
    runs = load_runs()
    res = dict(runs={}, paired={}, margins={})
    for name, r in runs.items():
        m = metrics(r["o"], r["v0"], r["o_t0"])
        m["n"] = int(len(r["o"]))
        if "_cal" not in name:
            m["ci95"] = boot_ci(r["o"], r["v0"], r["o_t0"])
        if "n_friendly_g" in r:
            m["guard_guard_collisions"] = int(r["n_friendly_g"].sum())
            m["interdictions_per_match"] = float(r["n_cross"].mean())
            m["median_max_altitude_dev"] = float(np.median(r["max_dz"]))
            flip = (r["o"] == 1) & (r["o_t0"] == -1)
            m["median_closest_approach_GtoS_flips"] = float(np.median(r["min_d2"][flip])) if flip.any() else None
            m["planar_hit_3d_miss"] = int(((r["min_d2"] <= 0.25) & (r["min_d3"] > 0.25) & (r["o"] == 1)).sum())
        res["runs"][name] = m
    # before / after pairs (test states)
    pairs = [("1v1_quad_base", "1v1_quad_base_gp0.35s"), ("1v1_quad_base", "1v1_quad_base_alt"),
             ("1v1_t1_base", "1v1_t1_base_gp0.15s"),
             ("2v1_quad_base", "2v1_quad_base_gp0.15s"), ("2v1_quad_base", "2v1_quad_base_gp0.15s_cbfa25"),
             ("2v1_t1_base", "2v1_t1_base_gp0.1s"), ("2v1_t1_base", "2v1_t1_base_gp0.1s_cbfa25"),
             ("2v1_t0kin_base", "2v1_t0kin_base_cbfa25"), ("2v1_t0kin_base", "2v1_t0kin_base_nocbf")]
    for a, b in pairs:
        if a in runs and b in runs:
            res["paired"][f"{a} -> {b}"] = paired(runs[a]["o"], runs[b]["o"], runs[a]["v0"], runs[a]["o_t0"])
    # margins: sign(V_margin) vs outcomes
    for tag in ("1v1", "2v1"):
        p = os.path.join(OUT, "margins", f"values_{tag}.jsonl")
        if not os.path.exists(p):
            continue
        targets = {k[len(tag) + 1:]: v for k, v in runs.items() if k.startswith(tag) and "_cal" not in k}
        rows, seen = [], set()
        for line in open(p):
            r = json.loads(line)
            key = (r["N"], r["dv"], r["ddc"], r.get("dc_gg"))
            if key in seen:
                continue
            seen.add(key)
            v = np.asarray(r["values"])
            pred = np.where(v[:400] <= 0, 1, -1)
            row = dict(N=r["N"], dv=r["dv"], ddc=r["ddc"], dc_gg=r.get("dc_gg"), frac_V_le_0=r["frac_V_le_0"],
                       n_guard_pred=int((pred == -1).sum()),
                       agree={k: float((pred == t["o"]).mean()) for k, t in targets.items()})
            rows.append(row)
        res["margins"][tag] = rows
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    print_tables(res)
    figures(res, runs)


def fmt_ci(m, k):
    c = m.get("ci95", {}).get(k)
    return f"{100*m[k]:.1f}" + (f" [{100*c[0]:.0f}, {100*c[1]:.0f}]" if c else "")


def print_tables(res):
    R = res["runs"]
    print("\n| run | agree T0 | agree sign V | Guard win \\| V>0 | Striker win \\| V<=0 | G-G collisions |")
    print("|---|---|---|---|---|---|")
    for name, m in R.items():
        if "_cal" in name:
            continue
        print(f"| {name} | {fmt_ci(m,'agree_t0')} | {fmt_ci(m,'agree_signV')} | {fmt_ci(m,'G_given_Vg')} | "
              f"{fmt_ci(m,'S_given_Vs')} | {m.get('guard_guard_collisions','')} |")
    print("\ncalibration set (states 400-799):")
    for name, m in R.items():
        if "_cal" in name:
            print(f"| {name} | {100*m['agree_t0']:.1f} | {100*m['agree_signV']:.1f} | {100*m['G_given_Vg']:.1f} | "
                  f"{100*m['S_given_Vs']:.1f} |")
    print("\npaired:")
    for k, v in res["paired"].items():
        print(k, json.dumps(v))
    for tag, rows in res["margins"].items():
        print(f"\nmargins {tag}:")
        for r in rows:
            print(r["N"], r["dv"], r["ddc"], r["dc_gg"], f"Pr[V<=0]={r['frac_V_le_0']:.3f}",
                  {k: round(v, 3) for k, v in r["agree"].items() if k in (
                      "quad_base", "quad_base_gp0.35s", "quad_base_gp0.15s", "t1_base", "t1_base_gp0.15s",
                      "t1_base_gp0.1s", "quad_base_gp0.15s_cbfa25")})


# ----------------------------------------------------------------------------------------- figures
C = dict(t0kin="#257de0", t1="#f47230", quad="#00b894", fix="#6a4ce2", grey="#8a8a8a")


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                         "font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    return plt


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200, bbox_inches="tight")


def bars(ax, items, R, key, title):
    """items: list of (label, run name, color). Horizontal bars with bootstrap CIs."""
    ys = np.arange(len(items))[::-1]
    for y, (lab, name, col) in zip(ys, items):
        if name not in R:
            continue
        m = R[name]
        v = 100 * m[key]
        ci = m.get("ci95", {}).get(key)
        ax.barh(y, v, height=0.68, color=col, edgecolor="white", linewidth=1.0)
        if ci:
            ax.errorbar(v, y, xerr=[[v - 100 * ci[0]], [100 * ci[1] - v]], fmt="none", ecolor="0.25", elinewidth=0.7,
                        capsize=1.5)
        ax.text(2, y, f"{v:.0f}", va="center", ha="left", fontsize=6.5, color="white", fontweight="bold")
    ax.set_yticks(ys)
    ax.set_yticklabels([it[0] for it in items], fontsize=6.8)
    ax.set_xlim(0, 100)
    ax.set_title(title)
    ax.grid(axis="x", color="0.88", lw=0.5)
    ax.set_axisbelow(True)


def figures(res, runs):
    plt = _style()
    from matplotlib.patches import Patch
    R = res["runs"]
    # ---- Fig. 1: tiers (original Guards) -------------------------------------------------------------
    items1 = [("T0-kin (50 Hz, CBF)", "1v1_t0kin_base", C["t0kin"]), ("T1 (a <= 20 m/s$^2$)", "1v1_t1_base", C["t1"]),
              ("T2 quadrotor", "1v1_quad_base", C["quad"])]
    items2 = [("T0-kin, CBF $\\alpha$=4 (deployed)", "2v1_t0kin_base", C["t0kin"]),
              ("T0-kin, CBF $\\alpha$=25", "2v1_t0kin_base_cbfa25", C["t0kin"]),
              ("T0-kin, no CBF", "2v1_t0kin_base_nocbf", C["t0kin"]),
              ("T1, CBF $\\alpha$=4", "2v1_t1_base", C["t1"]), ("T1, CBF $\\alpha$=25", "2v1_t1_base_cbfa25", C["t1"]),
              ("T1, no CBF", "2v1_t1_base_nocbf", C["t1"]),
              ("T2 quad, CBF $\\alpha$=4", "2v1_quad_base", C["quad"]),
              ("T2 quad, CBF $\\alpha$=25", "2v1_quad_base_cbfa25", C["quad"]),
              ("T2 quad, no CBF", "2v1_quad_base_nocbf", C["quad"])]
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.6), sharey="row", gridspec_kw=dict(height_ratios=[3, 9]))
    bars(ax[0, 0], items1, R, "agree_t0", "1S vs 1G: outcome = T0 outcome [%]")
    bars(ax[0, 1], items1, R, "G_given_Vg", "1S vs 1G: Guard win where $V>0$ [%]")
    bars(ax[1, 0], items2, R, "agree_t0", "1S vs 2G: outcome = T0 outcome [%]")
    bars(ax[1, 1], items2, R, "G_given_Vg", "1S vs 2G: Guard win where $V>0$ [%]")
    for a in ax[:, 1]:
        a.tick_params(labelleft=False)
    fig.legend(handles=[Patch(color=C["t0kin"], label="T0 kinematic (single integrator)"),
                        Patch(color=C["t1"], label="T1 point mass, velocity lag + accel. limit"),
                        Patch(color=C["quad"], label="T2 MuJoCo quadrotor")],
               loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=6.8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "fig_tiers")
    plt.close(fig)

    # ---- Fig. 2: Guard fix before / after ------------------------------------------------------------
    cfgs = [("1v1", "T1", "1v1_t1_base", "1v1_t1_base_gp0.15s", None),
            ("1v1", "quad", "1v1_quad_base", "1v1_quad_base_gp0.35s", None),
            ("2v1", "T1", "2v1_t1_base", "2v1_t1_base_gp0.1s", "2v1_t1_base_gp0.1s_cbfa25"),
            ("2v1", "quad", "2v1_quad_base", "2v1_quad_base_gp0.15s", "2v1_quad_base_gp0.15s_cbfa25")]
    keys = [("agree_t0", "= T0 outcome"), ("agree_signV", "= sign V"), ("G_given_Vg", "Guard win | V>0"),
            ("S_given_Vs", "Striker win | V$\\leq$0")]
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.3), sharey=True)
    for ax, (game, plant, a, b, c) in zip(axs, cfgs):
        x = np.arange(len(keys))
        w = 0.27
        for j, (name, col, lab) in enumerate(((a, C["grey"], "original HJ Guards"),
                                              (b, C["fix"], "lag-compensated Guards"),
                                              (c, C["t1"], "lag-comp. + CBF $\\alpha$=25"))):
            if name is None or name not in R:
                continue
            vals = [100 * R[name][k] for k, _ in keys]
            ci = R[name].get("ci95", {})
            err = [[v - 100 * ci[k][0] for v, (k, _) in zip(vals, keys)], [100 * ci[k][1] - v for v, (k, _) in zip(vals, keys)]]
            ax.bar(x + (j - 1) * w, vals, w, color=col, edgecolor="white", linewidth=0.8, label=lab,
                   yerr=err, error_kw=dict(elinewidth=0.6, capsize=1.2, ecolor="0.3"))
        ax.set_xticks(x)
        ax.set_xticklabels([k[1] for k in keys], rotation=35, ha="right", fontsize=6.5)
        ax.set_title(f"{'1 S vs 1 G' if game == '1v1' else '1 S vs 2 G'}, {'T1' if plant == 'T1' else 'T2 quad'}")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", color="0.88", lw=0.5)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("% of the 400 test states")
    h, l = axs[3].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save(fig, "fig_guard_fix")
    plt.close(fig)

    # ---- Fig. 3: lag-compensation horizon (calibration and test states) --------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
    for ax, game in zip(axs, ("1v1", "2v1")):
        for plant, col, mk in (("t1", C["t1"], "o"), ("quad", C["quad"], "s")):
            for split, ls, fill in (("_cal400", "-", True), ("", ":", False)):
                taus, gv, ag = [], [], []
                for tau in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4):
                    nm = f"{game}_{plant}_base" + (f"_gp{tau:g}s" if tau else "") + split
                    if nm in R:
                        taus.append(tau); gv.append(100 * R[nm]["G_given_Vg"]); ag.append(100 * R[nm]["agree_signV"])
                if not taus:
                    continue
                ax.plot(taus, gv, ls=ls, color=col, marker=mk, ms=3.5, lw=1.2, mfc=col if fill else "white",
                        label=f"{'T1' if plant == 't1' else 'quad'}, {'calibration' if split else 'test'} states")
        ax.axvspan(0.18, 0.27, ymin=0.0, ymax=0.06, color=C["t1"], alpha=0.35, lw=0)
        ax.axvspan(0.23, 0.34, ymin=0.06, ymax=0.12, color=C["quad"], alpha=0.35, lw=0)
        ax.text(0.175, 1.0, "T1 lag", fontsize=5.8, color="0.3", va="bottom", ha="right")
        ax.text(0.225, 7.0, "quad lag", fontsize=5.8, color="0.3", va="bottom", ha="right")
        ax.set_xlim(-0.01, 0.42)
        ax.set_xlabel(r"lag-compensation horizon $\tau$ [s]  (Guards play $V$ at $p+\tau v$)")
        ax.set_title("1 S vs 1 G" if game == "1v1" else "1 S vs 2 G (CBF $\\alpha$=4)")
        ax.grid(color="0.9", lw=0.5)
        ax.set_ylim(0, 100)
    axs[0].set_ylabel("Guard win where $V>0$ [%]")
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, "fig_lag_compensation")
    plt.close(fig)

    # ---- Fig. 4: margins ------------------------------------------------------------------------------
    if "1v1" in res["margins"]:
        rows = [r for r in res["margins"]["1v1"] if r["N"] == 101]
        fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3))
        tg = [("quad_base", "quad, original Guards", C["quad"], "-"),
              ("quad_base_gp0.35s", "quad, lag-comp. Guards", C["fix"], "-"),
              ("t1_base_gp0.15s", "T1, lag-comp. Guards", C["t1"], "--")]
        for ax, var, fixed, xl in ((axs[0], "dv", ("ddc", 0.0), r"Guard speed margin $\Delta v$ [m/s]"),
                                   (axs[1], "ddc", ("dv", 0.0), r"capture margin $\delta$ [m]  ($d_c-\delta$)")):
            sel = sorted([r for r in rows if r[fixed[0]] == fixed[1]], key=lambda r: r[var])
            xs = [r[var] for r in sel]
            for key, lab, col, ls in tg:
                ax.plot(xs, [100 * r["agree"].get(key, np.nan) for r in sel], ls=ls, color=col, marker="o", ms=3,
                        lw=1.1, label=lab)
            ax.set_xlabel(xl)
            ax.set_ylim(75, 100)
            ax.grid(color="0.9", lw=0.5)
            ax.axvline(0, color="0.6", lw=0.5)
        axs[0].set_ylabel("sign $V_{margin}$ = outcome [%]")
        axs[0].set_title("1v1 (N = 101): speed margin")
        axs[1].set_title("1v1 (N = 101): capture margin")
        axs[0].legend(frameon=False, fontsize=6, loc="lower left")
        sel = sorted([r for r in rows if r["ddc"] == 0.0], key=lambda r: r["dv"])
        axs[2].plot([r["dv"] for r in sel], [100 * (1 - r["frac_V_le_0"]) for r in sel], color=C["t0kin"], marker="o",
                    ms=3, lw=1.1, label=r"speed margin $\Delta v$")
        sel = sorted([r for r in rows if r["dv"] == 0.0], key=lambda r: r["ddc"])
        axs[2].plot([r["ddc"] * 6 for r in sel], [100 * (1 - r["frac_V_le_0"]) for r in sel], color=C["t1"],
                    marker="s", ms=3, lw=1.1, label=r"capture margin, $6\,\delta$")
        axs[2].axvline(0.5, color="0.4", lw=0.6, ls="--")
        axs[2].text(0.52, 15, "$\\rho_{eff}=1-d_{c}/r$", fontsize=6.5, color="0.3")
        axs[2].set_xlabel(r"$\Delta v$  or  $6\,\delta$  [m/s]")
        axs[2].set_ylabel("Pr[$V>0$] (Guard wins) [%]")
        axs[2].set_title("1v1: Guard-win set vs margin")
        axs[2].legend(frameon=False, fontsize=6)
        axs[2].grid(color="0.9", lw=0.5)
        fig.tight_layout()
        save(fig, "fig_margins")
        plt.close(fig)


if __name__ == "__main__":
    main()
