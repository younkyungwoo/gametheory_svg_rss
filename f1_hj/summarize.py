"""Collect all F1 numbers into out/results.json and LaTeX tables out/table_f1.tex, out/table_f1_gridstudy.tex.

    JAX_PLATFORMS=cpu python summarize.py
(needs out/results_{1v1,2v1}.json, samples_*.npz, quad_*.json, grid_study.json, slice_stats.json, diag_tau_2v1.json)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
sys.path.insert(0, HERE)


def _j(name):
    p = os.path.join(OUT, name)
    return json.load(open(p)) if os.path.exists(p) else None


def containment_beyond_one_cell(tag, hv):
    """Fraction of arrives-first sample states with V>0 even after moving the Striker one grid cell
    (dx) straight toward the port."""
    z = np.load(os.path.join(OUT, f"samples_{tag}.npz"))
    x0, v0, af = z["x0"], z["v0"], z["arrives_first"]
    xs = x0.copy()
    p = x0[:, 0:2]
    xs[:, 0:2] = p - hv.dx * p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-9)
    vs = np.concatenate([np.asarray(hv.value(xs[i:i + 1000])) for i in range(0, len(xs), 1000)])
    viol = af & (v0 > 0)
    return dict(n_arrives_first=int(af.sum()), n_violation=int(viol.sum()),
                violation=float(viol.sum() / max(af.sum(), 1)),
                violation_beyond_1cell=float((viol & (vs > 0)).sum() / max(af.sum(), 1)))


def main():
    from hj_value import HJValue
    res = dict(formulation="F1: HJ reach-avoid value vs Prop. 1 dominance geometry (planar T0, 1 Striker vs 1-2 Guards)",
               rules=dict(arena="[-5,5]^2 (planar slice of 10x10x5 m)", r_port=1.0, vS=6.0, vG=5.0, rho=5 / 6,
                          d_c=0.25, guards_in_port=True, win="Striker reaches port disk (1 arrival)",
                          interdiction="|p_S - p_G| <= d_c removes both; Guard-Guard contact removes both"))
    games = {}
    for tag in ["1v1", "2v1"]:
        r = _j(f"results_{tag}.json")
        if r is None:
            continue
        g = r["grid"]
        hv = HJValue.load(os.path.join(OUT, "V_1v1.npz" if tag == "1v1" else "V_2v1_fp16.npy"),
                          dtype="float32" if tag == "1v1" else "float16")
        cont = containment_beyond_one_cell(tag, hv)
        del hv
        la, gr = r["rollouts"]["lookahead"], r["rollouts"].get("grad")
        q = _j(f"quad_{tag}.json")
        games[tag] = dict(
            grid=dict(dims=g["ndim"], N=g["cfg"]["N"], nodes=int(g["cfg"]["N"] ** g["ndim"]), dx=g["dx"],
                      scheme=g["cfg"].get("scheme", "lf"), g_scale=g["cfg"]["g_scale"], horizon_s=g["horizon"],
                      iterations=g["iterations"], solve_wall_s=g["wall_s"], final_rate=g["final_rate"]),
            n_states=r["n"],
            frac_V_striker_win=r["frac_V_striker_win"],
            geometry=dict(r["geometry"], containment_violation_beyond_1cell=cont["violation_beyond_1cell"]),
            t0_rollouts=dict(
                policy="one-step minimax lookahead on V (Striker argmin max, Guards argmax min)",
                tau=r.get("tau2" if tag == "2v1" else "tau", 0.05),
                frac_striker_win=la["frac_striker_win"], misclassification=la["misclassification"],
                misclassification_absV_ge_0p2=la["mis_excluding_abs_V_below_0p2"],
                frac_states_absV_lt_0p2=la["frac_states_abs_V_below_0p2"],
                mis_pred_guard_striker_won=la["mis_pred_guard_but_striker_won"],
                mis_pred_striker_guard_won=la["mis_pred_striker_but_guard_won"],
                arrives_first_striker_win_rate=la["arrives_first_striker_win_rate"],
                detour_states_striker_win_rate=la["detour_states_striker_win_rate"],
                binned=la["binned"],
                gradient_policy_misclassification=gr["misclassification"] if gr else None),
            quad=None if q is None else {k: q[k] for k in q if not isinstance(q[k], list)},
        )
    res["games"] = games
    res["slices"] = _j("slice_stats.json")
    res["grid_study_1v1_N41"] = _j("grid_study.json")
    res["diag_tau_2v1"] = _j("diag_tau_2v1.json")
    extra = {}
    for nm in ["quad_2v1_nocbf.json", "quad_2v1_tp0.1.json", "quad_2v1_tp0.2.json"]:
        d = _j(nm)
        if d:
            extra[nm[:-5]] = {k: d[k] for k in d if not isinstance(d[k], list)}
    res["quad_ablations"] = extra
    res["diag_quad_2v1"] = _j("diag_quad_2v1.json")
    res["media_cases"] = _j("media_cases.json")
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(res, f, indent=2)

    # ---------------- LaTeX: main table
    def pc(x, d=1):
        return "--" if x is None else f"{100 * x:.{d}f}\\%"
    G = games
    cols = [t for t in ["1v1", "2v1"] if t in G]
    hdr = " & ".join({"1v1": "1 S vs 1 G", "2v1": "1 S vs 2 G"}[t] for t in cols)
    rows = []

    def row(name, f):
        rows.append(f"{name} & " + " & ".join(f(G[t]) for t in cols) + r" \\")
    row("HJ grid (dims, $N$, $\\Delta x$)", lambda g: f"{g['grid']['dims']}-D, ${g['grid']['N']}$, {g['grid']['dx']:.3f} m")
    row("nodes / solve time (GPU)", lambda g: f"{g['grid']['nodes']:.2e} / {g['grid']['solve_wall_s']:.0f} s".replace("e+0", "e"))
    row("scheme, $g$-scale", lambda g: f"{'Godunov' if g['grid']['scheme'] == 'godunov' else 'Lax--Friedrichs'}, {g['grid']['g_scale']:g}")
    row("$\\Pr[V\\le0]$ / $\\Pr[$arrives first$]$", lambda g: f"{pc(g['frac_V_striker_win'])} / {pc(g['geometry']['frac_arrives_first'])}")
    row("containment viol.\\ (all / $>$1 cell)", lambda g: f"{pc(g['geometry']['containment_violation'], 2)} / {pc(g['geometry']['containment_violation_beyond_1cell'], 2)}")
    row("detour wins (share of BRT)", lambda g: pc(g["geometry"]["frac_Vwin_not_arrives_first"]))
    row("blocked-free states with $V>0$", lambda g: pc(g["geometry"]["blocked_frac_V_guard_win"]))
    row("T0 misclass.\\ (all / $|V|\\ge0.2$)", lambda g: f"{pc(g['t0_rollouts']['misclassification'])} / {pc(g['t0_rollouts']['misclassification_absV_ge_0p2'])}")
    row("arrives-first $\\Rightarrow$ Striker wins (T0)", lambda g: pc(g["t0_rollouts"]["arrives_first_striker_win_rate"]))
    row("quad vs T0 agreement (all / $|V|\\ge0.2$)", lambda g: "--" if not g["quad"] else f"{pc(g['quad']['agreement_quad_vs_t0'])} / {pc(g['quad']['agreement_quad_vs_t0_absV_ge_0p2'])}")
    row("quad misclass.\\ vs $V$", lambda g: "--" if not g["quad"] else pc(g["quad"]["misclassification_quad_vs_V"]))
    tex = ("% F1 summary table (auto-generated by f1_hj/summarize.py)\n"
           "\\begin{table}[t]\\centering\\footnotesize\n"
           "\\caption{F1: HJ reach-avoid value vs.\\ dominance geometry (planar T0, $\\rho=5/6$, $d_c=0.25$\\,m, $r=1$\\,m). "
           f"Statistics over {G[cols[0]]['n_states']} / {G[cols[-1]]['n_states']} uniformly sampled initial states; "
           "T0 rollouts use one-step minimax lookahead on $V$; quad = MuJoCo quadrotor plant with team CBF.}\n"
           "\\label{tab:f1}\n\\begin{tabular}{l" + "c" * len(cols) + "}\n\\toprule\n & " + hdr + r" \\" + "\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    open(os.path.join(OUT, "table_f1.tex"), "w").write(tex)

    # ---------------- LaTeX: 1v1 coarse-grid calibration
    gs = res["grid_study_1v1_N41"] or []
    lines = []
    for r in gs:
        lines.append(f"{'Godunov' if r['scheme'] == 'godunov' else 'LF'} & {r['g_scale']:g} & {pc(r['frac_striker_win'])} & "
                     f"{pc(r['sign_agreement_with_ref'])} & {pc(r['containment_violation'], 2)} & {pc(r['misclassification'])} \\\\")
    tex2 = ("% 1v1 coarse-grid (N=41, dx=0.25 m = d_c) calibration vs N=151 reference (auto-generated)\n"
            "\\begin{table}[t]\\centering\\footnotesize\n"
            "\\caption{1 S vs 1 G at the 2v1 resolution ($N=41$, $\\Delta x=d_c$): scheme and avoid-scale $g$ vs.\\ the $N=151$ reference. "
            "The calibrated pair (Godunov, $g=5$) is used for the 6-D solve.}\n\\label{tab:f1grid}\n"
            "\\begin{tabular}{llcccc}\n\\toprule\nscheme & $g$ & $\\Pr[V\\le0]$ & sign agr.\\ w/ ref & cont.\\ viol. & misclass. \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    open(os.path.join(OUT, "table_f1_gridstudy.tex"), "w").write(tex2)
    print(tex)
    print(json.dumps({t: dict(geometry=g["geometry"], quad=g["quad"]) for t, g in G.items()}, indent=1))


if __name__ == "__main__":
    main()
