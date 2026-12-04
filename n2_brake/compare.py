"""Collect the n2_brake runs into out/results.json, print the README tables, and draw
out/fig_old_vs_new.{pdf,png}: boundary exits per match (top) and quadrotor win rates (bottom), per
pairing, for the old and new safety layers (F1, F2 scripted, F2 MAPPO, F3).

    python n2_brake/compare.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
sys.path.insert(0, HERE)

# configuration -> (label, color); fixed categorical order (validated: n2_brake/README.md)
CONF = {
    "fo": ("first-order wall CBF (F1/F3 old; F2 without governor)", "#257de0"),
    "gov": ("first-order CBF + F2 policy governor (published F2 = old)", "#f47230"),
    "brake": ("braking CBF a=4, τ=0.2, governor off (new)", "#00b894"),
    "ceil": ("recommended: braking CBF a=4, τ=0.2 (ceiling a=2, τ=0.3), governor off", "#f2a600"),
    "desat": ("braking CBF + thrust-preserving mixer (plant ablation)", "#ee7fac"),
    "vp": ("braking CBF + vertical-priority controller (plant ablation)", "#6a4ce2"),
}
FIG_KEYS = ("fo", "gov", "brake", "ceil")
F2_SHORT = {
    "sigmaS* vs sigmaG*": "σS*–σG*", "sigmaS* vs layered": "σS*–layered", "sigmaS* vs coalition": "σS*–coalition",
    "sigmaS* vs interceptor": "σS*–intercept.", "sigmaS* vs goal_tender": "σS*–goal_tender",
    "direct_split vs sigmaG*": "direct_split–σG*", "feint_split vs sigmaG*": "feint_split–σG*",
    "bubble_skirt vs sigmaG*": "bubble_skirt–σG*", "sweeper vs sigmaG*": "sweeper–σG*",
    "MAPPO_S vs MAPPO_G": "MAPPO self-play", "MAPPO_S vs sigmaG*": "MAPPO-S–σG*",
    "sigmaS* vs MAPPO_G": "σS*–MAPPO-G", "sigmaS* vs MAPPO_Gbr": "σS*–MAPPO-G(BR)",
}
F3_SHORT = {
    "guard_budget_vs_fixed_axis_striker": "G budget–fixed-axis S",
    "striker_budget_vs_lagged_interpose_guard": "S budget–interpose G",
    "guard_gto_vs_hj_striker": "G GTO–HJ S",
    "guards2_budget_vs_greedy_striker": "2G budget–greedy S",
    "striker_budget_vs_pursuit_guards2": "S budget–pursuit 2G",
}


def _load(name):
    p = os.path.join(OUT, name)
    return json.load(open(p)) if os.path.exists(p) else None


def collect():
    R = {"F1": {}, "F2": {}, "F3": {}}
    for g in ("1v1", "2v1"):
        for tag, key in (("old", "fo"), ("brake", "brake")):
            d = _load(f"f1_quad_{g}_{tag}.json")
            if d:
                R["F1"].setdefault(g, {})[key] = d
    main = _load("f2_quad_eval.json") or {}
    des = _load("f2_quad_eval_desat.json") or {}
    sens = _load("f2_quad_eval_sens.json") or {}
    cmap = {"none": "fo", "old": "gov", "new": "brake", "brake_gov": "brake_gov", "new_team": "brake_team"}
    for cname, key in cmap.items():
        for pair, v in main.get(cname, {}).items():
            R["F2"].setdefault(pair, {})[key] = {pl: v[pl] for pl in ("quad", "kin") if pl in v}
    vp = _load("f2_quad_eval_vp.json") or {}
    ceil = _load("f2_quad_eval_ceil.json") or {}
    for src, cname, key in ((des, "new_desat", "desat"), (des, "old_desat", "gov_desat"), (vp, "new_vp", "vp"),
                            (vp, "old_vp", "gov_vp")):
        for pair, v in src.get(cname, {}).items():
            R["F2"].setdefault(pair, {})[key] = {pl: v[pl] for pl in ("quad",) if pl in v}
    for cname, v0 in ceil.items():
        if cname == "brake":
            continue
        key = "ceil" if cname == "new_a4_t0.2_u2_t0.3" else cname
        for pair, v in v0.items():
            R["F2"].setdefault(pair, {})[key] = {pl: v[pl] for pl in ("quad", "kin") if pl in v}
    for cname, v0 in sens.items():
        if cname == "brake":
            continue
        for pair, v in v0.items():
            R["F2"].setdefault(pair, {})[cname] = {pl: v[pl] for pl in ("quad", "kin") if pl in v}
    R["F3_16"] = {}
    for tag, key in (("old", "fo"), ("new", "brake")):
        for sfx, dst in (("", "F3_16"), ("_ext", "F3")):
            d = _load(f"f3_mujoco_{tag}{sfx}.json")
            if d:
                for name, v in d.items():
                    R[dst].setdefault(name, {})[key] = {k: v[k] for k in v if k != "rows"}
    # 16-candidate 2v1 demos that hit GPU OOM were rerun on the CPU (JAX_PLATFORMS=cpu); the CPU rerun of
    # the old configuration reproduced the GPU results exactly, so the CPU entries fill the gaps
    for tag, key in (("old", "fo"), ("new", "brake")):
        d = _load(f"f3_mujoco_{tag}_cpu.json") or {}
        for name, v in d.items():
            if key not in R["F3_16"].get(name, {}):
                R["F3_16"].setdefault(name, {})[key] = {k: v[k] for k in v if k != "rows"}
    if not R["F3"]:
        R["F3"] = R["F3_16"]
    meas = _load("brake_measure.json")
    if meas:
        R["measure"] = {"closed_loop": {k: {kk: vv for kk, vv in v.items() if kk != "per_case"}
                                        for k, v in meas["closed_loop"].items()},
                        "open_loop": meas["open_loop"], "jitter_climb": meas.get("jitter_climb")}
    json.dump(R, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=float)
    return R


def tables(R):
    L = []
    if R["F1"]:
        L.append("| F1 game | config | quad Striker win | T0 Striker win | agreement quad = T0 (all / abs(V) >= 0.2) | flips S-win(quad)/G-win(T0), reverse | boundary exits (S / G) | min wall clearance (m) |")
        L.append("|---|---|---|---|---|---|---|---|")
        for g, d in R["F1"].items():
            for key, r in d.items():
                L.append(f"| {g} | {CONF[key][0]} | {r['frac_striker_win_quad']:.3f} | {r['frac_striker_win_t0']:.3f} | "
                         f"{r['agreement_quad_vs_t0']:.4f} / {r['agreement_quad_vs_t0_absV_ge_0p2']:.3f} | "
                         f"{r['quad_striker_won_t0_guard_won']}, {r['quad_guard_won_t0_striker_won']} | "
                         f"{r['boundary_exits_striker'] + r['boundary_exits_guard']} ({r['boundary_exits_striker']} / {r['boundary_exits_guard']}) | "
                         f"{r['min_wall_clearance_min']:.3f} |")
        L.append("")
    if R["F2"]:
        keys = [k for k in ("fo", "gov", "brake", "brake_gov", "brake_team", "new_a2_t0.3", "ceil", "new_a4_t0.2_u1_t0.4",
                            "desat", "gov_desat", "vp", "gov_vp")
                if any(k in v for v in R["F2"].values())]
        L.append("| F2 pairing | " + " | ".join(keys) + " |")
        L.append("|---|" + "---|" * len(keys))
        for metric, fmt in (("striker_win", "{:.3f}"), ("boundary_exits_per_match", "{:.3f}")):
            L.append(f"| **{metric} (quad)** |" + " |" * len(keys))
            for pair, d in R["F2"].items():
                L.append(f"| {pair} | " + " | ".join(fmt.format(d[k]["quad"][metric]) if k in d else "–" for k in keys) + " |")
        L.append("")
    for src, lab in (("F3_16", "16 candidates per demo (first 8 = the original demo set)"),
                     ("F3", "extended: state pool 1024, up to 64 candidates per demo")):
        if not R.get(src):
            continue
        L.append("")
        L.append(f"F3, {lab}")
        L.append("")
        L.append("| F3 demo | config | quad: our side wins (n) | first 8 | boundary exits | min wall clearance (m) |")
        L.append("|---|---|---|---|---|---|")
        for name, d in R[src].items():
            for key, r in d.items():
                L.append(f"| {name} | {CONF[key][0].split(' (')[0]} | {r['quad_we_win_rate']:.3f} ({r['n_candidates']}) | "
                         f"{r['quad_we_win_rate_first8']:.3f} | {r['boundary_exits']} | {r['min_wall_clearance']:.2f} |")
    return "\n".join(L)


def figure(R):
    from plotstyle import setup, save
    plt = setup()
    f2_scr = [p for p in F2_SHORT if p in R["F2"] and not p.startswith("MAPPO") and "MAPPO" not in p]
    f2_map = [p for p in F2_SHORT if p in R["F2"] and "MAPPO" in p]
    f1 = list(R["F1"].keys())
    f3 = [n for n in F3_SHORT if n in R["F3"]]
    panels = [("F1: HJ policy, 1 S vs 1–2 G (400 each)", f1, ["fo", "brake"], "F1"),
              ("F2 scripted pairings (200 each)", f2_scr, list(FIG_KEYS), "F2"),
              ("F2 MAPPO pairings (200 each)", f2_map, list(FIG_KEYS), "F2"),
              ("F3 demos (≤ 64 states each)", f3, ["fo", "brake"], "F3")]
    panels = [p for p in panels if p[1]]
    widths = [max(len(p[1]), 2) * (len(p[2]) + 1) for p in panels]
    fig, axs = plt.subplots(2, len(panels), figsize=(7.2, 4.4), gridspec_kw=dict(width_ratios=widths), squeeze=False)
    for c, (title, items, keys, form) in enumerate(panels):
        keys = [k for k in keys if any(k in (R[form][it] if form != "F1" else R["F1"][it]) for it in items)]
        nk = len(keys)
        w = 0.8 / nk
        for r_, metric in enumerate(("exits", "win")):
            ax = axs[r_, c]
            for j, k in enumerate(keys):
                xs, ys, kin = [], [], []
                for i, it in enumerate(items):
                    d = R[form][it].get(k)
                    if d is None:
                        continue
                    if form == "F1":
                        y = d["boundary_exits_per_match"] if metric == "exits" else d["frac_striker_win_quad"]
                        kk = d["frac_striker_win_t0"] if metric == "win" else None
                    elif form == "F2":
                        y = d["quad"]["boundary_exits_per_match"] if metric == "exits" else d["quad"]["striker_win"]
                        kk = d["kin"]["striker_win"] if (metric == "win" and "kin" in d) else None
                    else:
                        y = (d["boundary_exits"] / max(d["n_candidates"], 1)) if metric == "exits" else d["quad_we_win_rate"]
                        kk = None
                    xs.append(i + (j - (nk - 1) / 2) * w); ys.append(y); kin.append(kk)
                ax.bar(xs, ys, width=w * 0.92, color=CONF[k][1], edgecolor="white", linewidth=0.6,
                       label=CONF[k][0] if (r_ == 0) else None, zorder=2)
                zx = [x for x, y in zip(xs, ys) if y == 0]
                if zx:      # zero exits: a small marker on the baseline, so "0" is not read as "missing"
                    ax.plot(zx, [0] * len(zx), "o", ms=2.2, color=CONF[k][1], clip_on=False, zorder=4)
                for x, kk in zip(xs, kin):
                    if kk is not None:
                        ax.plot([x - w * 0.42, x + w * 0.42], [kk, kk], color="#191919", lw=1.0, zorder=3)
            ax.set_xticks(range(len(items)))
            if form == "F2":
                lab = [F2_SHORT[it] for it in items]
            elif form == "F3":
                lab = [F3_SHORT[it] for it in items]
            else:
                lab = [f"1 S vs {it[0]} G" for it in items]
            ax.set_xticklabels(lab if r_ == 1 else [], rotation=55, ha="right", rotation_mode="anchor", fontsize=5.5)
            ax.grid(axis="y", color="0.9", lw=0.6, zorder=0)
            ax.tick_params(axis="y", labelsize=6)
            if r_ == 0:
                ax.set_title(title, fontsize=7)
                if c == 0:
                    ax.set_ylabel("boundary exits per match", fontsize=7)
            else:
                ax.set_ylim(0, 1.05)
                if c == 0:
                    ax.set_ylabel("quad win rate\n(Striker; F3: our side)", fontsize=7)
    # shared legend
    used = [k for k in FIG_KEYS if any(k in v for v in R["F2"].values())]
    h = [plt.Rectangle((0, 0), 1, 1, color=CONF[k][1]) for k in used]
    lab = [CONF[k][0] for k in used]
    h.append(plt.Line2D([0], [0], color="#191919", lw=1.0)); lab.append("same config on the T0 / kin tier")
    fig.legend(h, lab, loc="lower center", ncol=2, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, os.path.join(OUT, "fig_old_vs_new"))


def main():
    R = collect()
    print(tables(R))
    figure(R)


if __name__ == "__main__":
    main()
