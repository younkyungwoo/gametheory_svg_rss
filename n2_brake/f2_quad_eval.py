"""F2 quadrotor validation pairings (f2_psro/final_eval.py, stage 3) rerun under different boundary-safety
configurations, on the same initial states and seeds (200 matches per pairing, chunks of 10, seeds
900_000 + 1000 c), on both the MuJoCo quadrotor plant and the kinematic T1 tier.

Configurations (--configs, comma separated):
  old       : GameConfig() (first-order wall CBF), F2 policy governor ON   (= the published final_eval run)
  new       : cbf_brake=True with (a, tau) from --a/--tau on every bound (ceiling too), governor OFF
  rec       : GameConfig(cbf_brake=True) defaults = a 4, tau 0.2, ceiling a 2, tau 0.3; governor OFF
              (the recommended configuration; identical to new_a4_t0.2_u2_t0.3)
  brake_gov : cbf_brake=True, governor ON                                   (both layers)
  none      : no brake, governor OFF                                        (what the governor bought)
  new_team  : as new, plus cbf_brake_team=True (braking profile on the teammate barrier too)
  <cfg>_desat : plant ablation: same as <cfg> but the quadrotor uses n2_brake/plant_desat.py
              (thrust-preserving motor desaturation instead of per-rotor clipping); kin tier unchanged
  <cfg>_vp    : plant ablation with n2_brake/plant_desat.py::VertPrioController (vertical-priority
              collective, 60-degree tilt limit, torque desaturation)
  new_a<A>_t<TAU> : as new with a different (a, tau), e.g. new_a2_t0.3
  new_a<A>_t<TAU>_u<A_UP>_t<TAU_UP> : separate (a, tau) for the ceiling, e.g. new_a4_t0.2_u2_t0.3

Instrumentation is f2_psro/analysis.py::instrumented_run (copied, not imported, so that the matches are
identical) plus: boundary exits split into floor / wall / ceiling, the per-match minimum clearance to
the hard boundary, and the per-match minimum teammate distance.

    python n2_brake/f2_quad_eval.py --configs old,new,brake_gov,none,new_team --workers 10
      -> n2_brake/out/f2_quad_eval.json, n2_brake/out/logs/f2_quad_eval.log
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
import multiprocessing as mp
import sys
import time
from dataclasses import replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from svg.config import GameConfig        # noqa: E402
from svg.cbf import team_filter          # noqa: E402
from svg.kin import KinSim               # noqa: E402
from svg.quad import QuadSim             # noqa: E402
from svg.referee import outcome          # noqa: E402
from svg.runner import sample_init       # noqa: E402

import f2_psro.policies as F2P           # noqa: E402
from f2_psro.evalcore import make_policy, mix_spec   # noqa: E402
from f2_psro.analysis import merge, summarize_behavior   # noqa: E402

OUT = os.path.join(HERE, "out")
F2OUT = os.path.join(ROOT, "f2_psro", "out")
BRAKE = dict(a=4.0, tau=0.2)          # overwritten by --a / --tau


def config_spec(name):
    """-> (GameConfig kwargs, governor_on)."""
    name = name.replace("_desat", "").replace("_vp", "")
    if name.startswith("new_a"):           # new_a<A>_t<TAU>[_u<A_UP>_t<TAU_UP>]
        parts = name[5:].split("_u")
        a_, t_ = parts[0].split("_t")
        kw = dict(cbf_brake=True, cbf_brake_a=float(a_), cbf_brake_tau=float(t_), cbf_brake_a_up=None,
                  cbf_brake_tau_up=None)
        if len(parts) > 1:
            au, tu = parts[1].split("_t")
            kw.update(cbf_brake_a_up=float(au), cbf_brake_tau_up=float(tu))
        return kw, False
    # symmetric brake (the ceiling uses the same a, tau): explicit None overrides the ceiling defaults
    b = dict(cbf_brake=True, cbf_brake_a=BRAKE["a"], cbf_brake_tau=BRAKE["tau"], cbf_brake_a_up=None,
             cbf_brake_tau_up=None)
    return {"old": ({}, True), "new": (b, False), "brake_gov": (b, True), "none": ({}, False),
            "new_team": (dict(b, cbf_brake_team=True), False),
            "rec": (dict(cbf_brake=True), False)}[name]       # recommended: GameConfig defaults with the brake on


def clearance(pos, cfg):
    """Distance of each drone to the referee's hard boundary (negative = outside). pos (..., 3)."""
    return np.minimum.reduce([pos[..., 2] - cfg.r_drone, cfg.arena_h - pos[..., 2],
                              cfg.half - np.abs(pos[..., 0]), cfg.half - np.abs(pos[..., 1])])


def exit_kind(p, cfg):
    v = dict(floor=cfg.r_drone - p[2], ceiling=p[2] - cfg.arena_h,
             wall=max(abs(p[0]) - cfg.half, abs(p[1]) - cfg.half))
    return max(v, key=v.get)


def team_min_dist(pos, act, sl):
    P = pos[:, sl]; a = act[:, sl]
    d = np.linalg.norm(P[:, :, None] - P[:, None], axis=-1)
    n = P.shape[1]
    ok = a[:, :, None] & a[:, None, :] & ~np.eye(n, dtype=bool)[None]
    return np.where(ok, d, np.inf).min((1, 2))


def instrumented_run(sim, polS, polG, cfg: GameConfig, pos0, rng, use_cbf=True):
    """Copy of f2_psro.analysis.instrumented_run with extra boundary/teammate instrumentation."""
    obs = sim.reset(pos0)
    E, n_s, N = sim.E, cfg.n_s, sim.N
    polS.reset(E, rng); polG.reset(E, rng)
    pc = cfg.port()
    spawn_az = np.arctan2(pos0[:, :n_s, 1] - pc[1], pos0[:, :n_s, 0] - pc[0])
    done = np.zeros(E, bool); s_win = np.zeros(E, bool); t_end = np.full(E, cfg.t_max)
    ev_seen = 0
    cross_ev, arr_ev = [], []
    depth_sum = np.zeros(E); depth_cnt = np.zeros(E)
    interv = []; deadlock = np.zeros(E, int); stall = np.zeros((E, N))
    feint_used = []
    min_clear = np.full(E, np.inf); min_team = np.full(E, np.inf)
    exits = dict(floor=0, wall=0, ceiling=0)
    exit_list = []
    n_steps = int(round(cfg.t_max / cfg.dt_ctrl))
    for k in range(n_steps):
        active = obs["alive"] & ~obs["arrived"]
        u_s = np.asarray(polS(obs, cfg)).reshape(E, n_s, 3)
        u_g = np.asarray(polG(obs, cfg)).reshape(E, N - n_s, 3)
        u_nom = np.concatenate([u_s, u_g], 1)
        if use_cbf:
            u = np.concatenate([
                team_filter(u_s, obs["pos"][:, :n_s], active[:, :n_s], cfg, cfg.v_s, False),
                team_filter(u_g, obs["pos"][:, n_s:], active[:, n_s:], cfg, cfg.v_g, True)], 1)
        else:
            u = u_nom
        live = active & ~done[:, None]
        dlt = np.linalg.norm(u - u_nom, axis=-1)
        interv.append(((dlt > 0.25) & live).sum() / max(live.sum(), 1))
        spd = np.linalg.norm(obs["vel"], axis=-1)
        stuck = live & (spd < 0.25) & (np.linalg.norm(u_nom, axis=-1) > 1.0) & (dlt > 0.5)
        stall = np.where(stuck, stall + cfg.dt_ctrl, 0.0)
        deadlock += ((stall >= 1.0) & (stall < 1.0 + cfg.dt_ctrl / 2)).sum(1)
        g_live = live[:, n_s:]
        dg = np.linalg.norm(obs["pos"][:, n_s:] - pc, axis=-1)
        depth_sum += (dg * g_live).sum(1); depth_cnt += g_live.sum(1)
        # extra: clearance to the hard boundary and teammate separation (live drones, undecided envs)
        cl = np.where(live, clearance(obs["pos"], cfg), np.inf).min(1)
        min_clear = np.minimum(min_clear, cl)
        tm = np.minimum(team_min_dist(obs["pos"], live, slice(0, n_s)), team_min_dist(obs["pos"], live, slice(n_s, N)))
        min_team = np.minimum(min_team, tm)
        pre = obs
        u[~active] = 0.0
        obs = sim.step(u)
        evs = sim.events[ev_seen:]
        ev_seen = len(sim.events)
        for ev in evs:
            e = ev["env"]
            if done[e]:
                continue
            if ev["kind"] == "cross":
                i, j = sorted([ev["i"], ev["j"]])          # i striker, j guard
                ps, vs = pre["pos"][e, i], pre["vel"][e, i]
                pg, vg = pre["pos"][e, j], pre["vel"][e, j]
                to_g = pg - ps
                cos_s = float(vs @ to_g / (np.linalg.norm(vs) * np.linalg.norm(to_g) + 1e-9))
                gd = np.linalg.norm(pre["pos"][e, n_s:] - ps, axis=-1)
                near = int(((gd < 1.0) & active[e, n_s:]).sum())
                gi = j - n_s
                role = int(getattr(polG, "role", np.zeros((E, N - n_s), int))[e, gi]) if hasattr(polG, "role") else -1
                partner = False
                if hasattr(polG, "prev"):
                    a = polG.prev[e]
                    partner = bool(a[gi] >= 0 and (a == a[gi]).sum() > 1)
                s_mode = int(polS.mode[e, i]) if hasattr(polS, "mode") else -1
                s_tgt = int(polS.ram_tgt[e, i]) if hasattr(polS, "ram_tgt") else -1
                cross_ev.append(dict(env=e, t=ev["t"], headon=cos_s > 0.0, cos=cos_s, pair=near >= 2,
                                     guard_role=role, guard_partner=partner,
                                     striker_ram=(s_mode == 3 and s_tgt == gi),
                                     dist_port=float(np.linalg.norm(ps - pc))))
            elif ev["kind"] == "arrival":
                i = ev["i"]
                p = obs["pos"][e, i]
                az = np.arctan2(p[1] - pc[1], p[0] - pc[0])
                arr_ev.append(dict(env=e, t=ev["t"], daz=float(np.angle(np.exp(1j * (az - spawn_az[e, i])))),
                                   el=float(np.arcsin(np.clip((p[2] - pc[2]) / max(np.linalg.norm(p - pc), 1e-6), -1, 1)))))
            elif ev["kind"] == "boundary":
                i = ev["i"]
                kind = exit_kind(obs["pos"][e, i], cfg)
                exits[kind] += 1
                exit_list.append(dict(env=e, i=int(i), t=ev["t"], kind=kind, team="S" if i < n_s else "G",
                                      pos_pre=pre["pos"][e, i].tolist(), vel_pre=pre["vel"][e, i].tolist()))
        d, w = outcome(obs["alive"], obs["arrived"], obs["t"], cfg, n_s)
        newly = d & ~done
        s_win[newly] = w[newly]; t_end[newly] = obs["t"]; done |= newly
        if done.all():
            break
    if hasattr(polS, "feint"):
        feint_used = (polS.feint & polS.switched).mean()
    c = sim.counters.as_dict()
    return dict(striker_win=s_win, t_end=t_end, cross_ev=cross_ev, arr_ev=arr_ev,
                depth=depth_sum / np.maximum(depth_cnt, 1), cbf_rate=float(np.mean(interv)),
                deadlocks=deadlock, friendly=c["friendly_s"] + c["friendly_g"],
                boundary=c["boundary_s"] + c["boundary_g"], cross=c["cross"],
                feint_used=float(feint_used) if np.size(feint_used) else 0.0,
                min_clear=min_clear, min_team=min_team, exits=exits, exit_list=exit_list)


def task(args):
    """(cfg_name, brake(a, tau), specS, specG, E, seed, plant) -> merged raw dict (as analysis.behavior_task)."""
    cname, (a_, tau_), specS, specG, E, seed, plant = args
    BRAKE.update(a=a_, tau=tau_)
    kw, gov = config_spec(cname)
    F2P.GOVERNOR_ON = gov
    cfg = replace(GameConfig(), **kw)
    rng = np.random.default_rng(seed)
    p0 = sample_init(cfg, E, rng)
    if plant == "kin":
        polS = make_policy(specS, E, np.random.default_rng(seed + 1))
        polG = make_policy(specG, E, np.random.default_rng(seed + 2))
        sim = KinSim(cfg, E, record_envs=range(E))
        return instrumented_run(sim, polS, polG, cfg, p0, np.random.default_rng(seed + 3))
    outs = []
    for e in range(E):
        pS = make_policy(specS, 1, np.random.default_rng(seed + 10 * e + 1))
        pG = make_policy(specG, 1, np.random.default_rng(seed + 10 * e + 2))
        qs = QuadSim(cfg)
        if cname.endswith("_desat"):
            from plant_desat import DesatController
            qs.ctrl = DesatController(cfg.amax_vec())
        elif cname.endswith("_vp"):
            from plant_desat import VertPrioController
            qs.ctrl = VertPrioController(cfg.amax_vec())
        o = instrumented_run(qs, pS, pG, cfg, p0[e:e + 1], np.random.default_rng(seed + 10 * e + 3))
        for x in o["exit_list"]:
            x["env"] = e
            x["seed"] = int(seed)
        outs.append(o)
    return merge_ext(outs)


def merge_ext(outs):
    m = merge(outs)
    m["min_clear"] = np.concatenate([np.atleast_1d(o["min_clear"]) for o in outs])
    m["min_team"] = np.concatenate([np.atleast_1d(o["min_team"]) for o in outs])
    m["exits"] = {k: int(sum(o["exits"][k] for o in outs)) for k in ("floor", "wall", "ceiling")}
    m["exit_list"] = sum([o["exit_list"] for o in outs], [])
    # cbf_rate: analysis.merge averages per-match step rates; keep that convention
    return m


def summarize_ext(m):
    s = summarize_behavior(m)
    n = len(m["striker_win"])
    mc = m["min_clear"][np.isfinite(m["min_clear"])]
    mt = m["min_team"][np.isfinite(m["min_team"])]
    s.update(exits_floor=m["exits"]["floor"] / n, exits_wall=m["exits"]["wall"] / n,
             exits_ceiling=m["exits"]["ceiling"] / n,
             matches_with_exit=float(np.mean(m["boundary"] > 0)),
             min_clearance_p01=float(np.quantile(mc, 0.01)) if len(mc) else float("nan"),
             min_clearance_p05=float(np.quantile(mc, 0.05)) if len(mc) else float("nan"),
             min_clearance_median=float(np.median(mc)) if len(mc) else float("nan"),
             near_exits_lt_0p1=float(np.mean(mc < 0.1)) if len(mc) else float("nan"),
             min_team_dist_min=float(mt.min()) if len(mt) else float("nan"),
             min_team_dist_p01=float(np.quantile(mt, 0.01)) if len(mt) else float("nan"),
             min_team_dist_median=float(np.median(mt)) if len(mt) else float("nan"))
    return s


def pairings():
    from f2_psro.final_eval import load_state
    from f2_psro.policies import STRIKER_SEEDS, GUARD_SEEDS
    cwd = os.getcwd()
    st, M, popS, popG, sS, sG, v = load_state()
    specS, specG = mix_spec("S", popS, sS), mix_spec("G", popG, sG)
    mpt, gpt = os.path.join(F2OUT, "mappo.pt"), os.path.join(F2OUT, "mappo_gbr.pt")
    mS = {"kind": "mappo", "team": "S", "path": mpt}
    mG = {"kind": "mappo", "team": "G", "path": mpt}
    gG = {"kind": "mappo", "team": "G", "path": gpt, "deterministic": True}
    pair = {"sigmaS* vs sigmaG*": (specS, specG)}
    for gn, gt in GUARD_SEEDS.items():
        pair[f"sigmaS* vs {gn}"] = (specS, mix_spec("G", gt[None]))
    for sn, stt in STRIKER_SEEDS.items():
        pair[f"{sn} vs sigmaG*"] = (mix_spec("S", stt[None]), specG)
    pair["MAPPO_S vs MAPPO_G"] = (mS, mG)
    pair["MAPPO_S vs sigmaG*"] = (mS, specG)
    pair["sigmaS* vs MAPPO_G"] = (specS, mG)
    pair["sigmaS* vs MAPPO_Gbr"] = (specS, gG)
    return pair


def _dump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="old,new")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--n_quad", type=int, default=200)
    ap.add_argument("--a", type=float, default=4.0)
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--plants", default="quad,kin")
    ap.add_argument("--only", default="", help="comma-separated substrings of pairing names to keep")
    ap.add_argument("--tag", default="f2_quad_eval")
    args = ap.parse_args()
    BRAKE.update(a=args.a, tau=args.tau)
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    logf = open(os.path.join(OUT, "logs", f"{args.tag}.log"), "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    pair = pairings()
    if args.only:
        keys = [s.strip() for s in args.only.split(",")]
        pair = {k: v for k, v in pair.items() if any(s in k for s in keys)}
    res_path = os.path.join(OUT, f"{args.tag}.json")
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    res.setdefault("brake", {})
    chunk = 10
    nchunks = args.n_quad // chunk
    plants = args.plants.split(",")
    ctx = mp.get_context("fork")
    with ctx.Pool(args.workers) as pool:
        for cname in args.configs.split(","):
            kw, gov = config_spec(cname)
            res["brake"][cname] = dict(cfg=kw, governor=gov, plant=("desat" if cname.endswith("_desat") else "vp" if cname.endswith("_vp") else "quad"))
            tasks, keys = [], []
            for name, (a, b) in pair.items():
                for c in range(nchunks):
                    for plant in plants:
                        tasks.append((cname, (args.a, args.tau), a, b, chunk, 900_000 + 1000 * c, plant))
                        keys.append((name, plant))
            t0 = time.time()
            outs = pool.map(task, tasks, chunksize=1)
            log(f"[{cname}] cfg={kw} governor={gov}: {len(tasks)} tasks in {time.time() - t0:.0f}s")
            agg = {}
            for (name, plant), o in zip(keys, outs):
                agg.setdefault(name, {}).setdefault(plant, []).append(o)
            val = res.setdefault(cname, {})
            for name, d in agg.items():
                val[name] = {}
                for plant, lst in d.items():
                    mm = merge_ext(lst)
                    val[name][plant] = summarize_ext(mm)
                    if plant == "quad":
                        val[name]["quad_exit_list"] = mm["exit_list"]
                q = val[name].get("quad", {}); kk = val[name].get("kin", {})
                log(f"  {name:24s} quad win={q.get('striker_win', np.nan):.3f} kin win={kk.get('striker_win', np.nan):.3f} "
                    f"bnd={q.get('boundary_exits_per_match', np.nan):.3f} (fl {q.get('exits_floor', np.nan):.3f} "
                    f"wa {q.get('exits_wall', np.nan):.3f} ce {q.get('exits_ceiling', np.nan):.3f}) "
                    f"ff={q.get('friendly_fire_per_match', np.nan):.3f} dl={q.get('deadlocks_per_match', np.nan):.3f} "
                    f"cbf={q.get('cbf_intervention_rate', np.nan):.3f} clr_p01={q.get('min_clearance_p01', np.nan):.2f} "
                    f"team_min={q.get('min_team_dist_min', np.nan):.2f} kin_bnd={kk.get('boundary_exits_per_match', np.nan):.3f}")
            _dump(res, res_path)
    log("done")


if __name__ == "__main__":
    main()
