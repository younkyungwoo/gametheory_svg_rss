"""Run the F1 HJ policy on the 400 quad-transfer states of one game on one or more plants, optionally with the
Guard terminal guidance and/or the altitude-priority quadrotor controller, and store per-episode outcomes.

    python evaluate.py --k 2 --plants t0kin,t1,quad                       # tiers T0(kin) / T1 / T2, original Guards
    python evaluate.py --k 2 --plants t1,quad --tg --r_engage 1.5        # + Guard terminal guidance
    python evaluate.py --k 2 --plants quad --tg --alt                     # + altitude-priority controller (quad_alt.py)

Writes out/runs/{1v1|2v1}_{plant}_{variant}.npz (outcomes, closest approaches, altitude, counters) and appends
one JSON line per run to out/runs/summary.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, Guidance, load_policy, load_samples, run_batch, summarize  # noqa: E402


def variant_name(a):
    s = "base" if not a.tg else Guidance(r_engage=a.r_engage, horizon=a.horizon, robust=a.robust,
                                         delay=a.delay, gate_V=a.gate_V).tag()
    if a.tg and a.n_head_tg != 48:
        s += f"_nh{a.n_head_tg}"
    if a.tg and a.kv_tg != 6.0:
        s += f"_kv{a.kv_tg:g}"
    if a.guard_pred:
        s += f"_gp{a.guard_pred:g}" + ("s" if a.guard_pred_self else "")
    if a.striker_pred:
        s += f"_sp{a.striker_pred:g}"
    if a.tau_guard:
        s += f"_tg{a.tau_guard:g}"
    if a.v2_guard:
        s += "_G" + os.path.splitext(os.path.basename(a.v2_guard))[0].replace("V_2v1_", "").replace("_fp16", "")
    if a.v2:
        s += "_V" + os.path.splitext(os.path.basename(a.v2))[0].replace("V_2v1_", "").replace("_fp16", "")
    if a.z_match:
        s += "_zm"
    if a.alt:
        s += "_alt"
    if a.no_cbf:
        s += "_nocbf"
    if a.cbf_alpha is not None:
        s += f"_cbfa{a.cbf_alpha:g}"
    if a.dt_ctrl != 0.02:
        s += f"_dt{a.dt_ctrl:g}"
    if a.n != 400:
        s += f"_n{a.n}"
    if a.offset:
        s += f"_cal{a.offset}"
    return s + a.suffix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--offset", type=int, default=0, help="400 = calibration states 400..799 of the T0 sample")
    ap.add_argument("--plants", type=str, default="t0kin,t1,quad")
    ap.add_argument("--tg", action="store_true", help="Guard terminal guidance")
    ap.add_argument("--r_engage", type=float, default=1.5)
    ap.add_argument("--horizon", type=float, default=0.6)
    ap.add_argument("--robust", action="store_true")
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--gate_V", action="store_true")
    ap.add_argument("--n_head_tg", type=int, default=48)
    ap.add_argument("--kv_tg", type=float, default=6.0)
    ap.add_argument("--z_match", action="store_true")
    ap.add_argument("--guard_pred", type=float, default=0.0, help="Guards anticipate: Striker extrapolated by this many s")
    ap.add_argument("--guard_pred_self", action="store_true")
    ap.add_argument("--striker_pred", type=float, default=0.0, help="Striker lag compensation (s)")
    ap.add_argument("--tau_guard", type=float, default=0.0, help="Guards' lookahead horizon (default: same 0.05 s)")
    ap.add_argument("--v2", type=str, default="", help="alternative 2v1 value (fp16 .npy) for both players")
    ap.add_argument("--v2_guard", type=str, default="", help="alternative 2v1 value (fp16 .npy) for the Guards only")
    ap.add_argument("--alt", action="store_true", help="altitude-priority quad controller (quad_alt.QuadSimAlt)")
    ap.add_argument("--no_cbf", action="store_true")
    ap.add_argument("--cbf_alpha", type=float, default=None, help="(diagnostic) team-CBF class-K gain (config: 4)")
    ap.add_argument("--dt_ctrl", type=float, default=0.02, help="strategy-layer period (default 50 Hz)")
    ap.add_argument("--n_rec", type=int, default=0)
    ap.add_argument("--rec", type=str, default="", help="comma-separated episode ids to record")
    ap.add_argument("--suffix", type=str, default="")
    ap.add_argument("--multi", type=str, default="",
                    help="several variants in one process (value grids loaded once): ';'-separated extra-arg strings")
    a0 = ap.parse_args()
    import shlex
    argv = sys.argv[1:]
    if a0.multi:
        i = argv.index("--multi")
        base = argv[:i] + argv[i + 2:]
        for extra in a0.multi.split(";"):
            run_one(ap.parse_args(base + shlex.split(extra)))
    else:
        run_one(a0)


_POL = {}


def run_one(a):
    tag = "1v1" if a.k == 1 else "2v1"
    S = load_samples(a.k, a.n, a.offset)
    from common import V2_PATH
    key = (a.k, a.v2 or V2_PATH)
    if key not in _POL:
        _POL.clear()
        _POL[key] = load_policy(a.k, v2_path=a.v2 or V2_PATH)
    pol = _POL[key]
    pol_guard = None
    if a.v2_guard:
        from common import Policy, _padded
        import jax
        from hj_value import HJValue
        from rollout_t0 import make_lookahead
        hvg = HJValue.load(a.v2_guard, dtype="float16")
        pol_guard = Policy(2, pol.hv1, hvg, pol.la1,
                           _padded(jax.jit(make_lookahead(hvg, n_head=12, tau=0.05)), hvg.V))
    if a.tau_guard:
        from common import Policy, _padded
        import jax
        from rollout_t0 import make_lookahead
        pol_guard = Policy(a.k, pol.hv1, pol.hv2,
                           _padded(jax.jit(make_lookahead(pol.hv1, n_head=32, tau=a.tau_guard)), pol.hv1.V),
                           _padded(jax.jit(make_lookahead(pol.hv2, n_head=12, tau=a.tau_guard)), pol.hv2.V)
                           if a.k == 2 else None)
    g = None
    if a.tg:
        g = Guidance(r_engage=a.r_engage, horizon=a.horizon, robust=a.robust, delay=a.delay, gate_V=a.gate_V,
                     n_head=a.n_head_tg, kv=a.kv_tg, z_match=a.z_match)
    value_fn = None
    if a.gate_V:
        hv = pol.hv2 if a.k == 2 else pol.hv1
        def value_fn(xy, aG):
            return np.asarray(hv.value(xy))
    quad_cls = None
    if a.alt:
        from quad_alt import QuadSimAlt as quad_cls
    elif a.z_match:
        from quad_alt import QuadSimZOnly as quad_cls
    rec = list(range(a.n_rec)) + ([int(s) for s in a.rec.split(",")] if a.rec else [])
    vname = variant_name(a)
    os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
    for plant in a.plants.split(","):
        t0 = time.time()
        r = run_batch(S["x0"], pol, plant=plant, guidance=g, use_cbf=not a.no_cbf, record=rec,
                      quad_cls=quad_cls if plant == "quad" else None, value_fn=value_fn,
                      dt_ctrl=a.dt_ctrl, guard_pred=a.guard_pred, guard_pred_self=a.guard_pred_self,
                      pol_guard=pol_guard, striker_pred=a.striker_pred, cbf_alpha=a.cbf_alpha)
        o = np.where(r["s_win"], 1, -1)
        summ = summarize(o, S["v0"], S["o_t0"], S["o_quad_orig"])
        flipGS = (o == 1) & (S["o_t0"] == -1)
        summ.update(game=tag, plant=plant, variant=vname, wall_s=time.time() - t0,
                    cross_per_match=float(r["n_cross"].mean()), friendly_g=int(r["n_friendly_g"].sum()),
                    boundary=int(r["n_boundary"].sum()),
                    eng_frac=float(r["eng_frac"].mean()),
                    median_min_d2_flipGS=float(np.median(r["min_d2"][flipGS])) if flipGS.any() else None,
                    median_max_dz=float(np.median(r["max_dz"])),
                    near_miss_3d=int(((r["min_d2"] <= 0.25) & (r["min_d3"] > 0.25) & (o == 1)).sum()))
        print(json.dumps(summ), flush=True)
        np.savez_compressed(os.path.join(OUT, "runs", f"{tag}_{plant}_{vname}.npz"), o=o, x0=S["x0"], v0=S["v0"],
                            o_t0=S["o_t0"], o_quad_orig=S["o_quad_orig"], t_end=r["t_end"], min_d2=r["min_d2"],
                            min_d3=r["min_d3"], max_dz=r["max_dz"], n_cross=r["n_cross"],
                            n_friendly_g=r["n_friendly_g"], eng_frac=r["eng_frac"])
        with open(os.path.join(OUT, "runs", "summary.jsonl"), "a") as f:
            f.write(json.dumps(summ) + "\n")
        if rec:
            from svg.runner import save_traj
            os.makedirs(os.path.join(OUT, "traj"), exist_ok=True)
            for e in rec:
                tr = r["sims"][e].trajectory() if plant == "quad" else r["sims"].trajectory(e)
                meta = dict(study="n1_gap", game=tag, plant=plant, variant=vname, episode=int(e), V0=float(S["v0"][e]),
                            outcome=int(o[e]), outcome_t0=int(S["o_t0"][e]))
                save_traj(os.path.join(OUT, "traj", f"{tag}_{plant}_{vname}_{e:03d}.npz"), tr, r["cfg"], meta)


if __name__ == "__main__":
    main()
