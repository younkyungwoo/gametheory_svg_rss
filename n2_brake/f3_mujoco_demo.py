"""n2_brake copy of f3_exploit/mujoco_demo.py: the five F3 quadrotor demos, rerun under two safety
configurations on the same candidate start states and seeds, with boundary-exit accounting.

  --cfg old : exactly as the original: only Guards pass through the within-team CBF, and only when
              k > 1 (the Striker and the single 1v1 Guard are unfiltered); first-order wall CBF.
  --cfg new : every drone passes through svg.cbf.team_filter with the braking-distance wall
              constraint (GameConfig.cbf_brake=True, a, tau from --a/--tau).
  --cfg filt: every drone filtered, no brake (separates "filter everyone" from "brake").

For each demo, pick_states() selects up to --n_cand candidate states from the kinematic F3 game (the
original used 8); every candidate is played on the quadrotor plant (seed = demo index, as in the
original) and we record whether our side wins, the events, boundary exits and the minimum clearance
to the arena walls. The demo video is the first candidate our side wins (as in the original).

    python n2_brake/f3_mujoco_demo.py --cfg old --n_cand 8
    python n2_brake/f3_mujoco_demo.py --cfg new --n_cand 8
  -> n2_brake/out/f3_mujoco_{cfg}.json  (+ trajectories in n2_brake/out/traj/f3_{cfg}_*.npz)
Extended run (more matches of the same pairings, larger state pool):
    python n2_brake/f3_mujoco_demo.py --cfg old --n_cand 64 --pool 1024 --tag _ext
F3_ONLY=1 / F3_ONLY=2 restricts to the 1v1 / 2v1 demos (the 2v1 value needs ~9 GiB of GPU memory).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

N2 = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(N2)
F3 = os.path.join(ROOT, "f3_exploit")
sys.path.insert(0, ROOT)
sys.path.insert(0, F3)
import jax                                   # noqa: E402
import jax.numpy as jnp                      # noqa: E402

from svg.config import GameConfig            # noqa: E402
from svg.quad import QuadSim                 # noqa: E402
from svg.cbf import team_filter              # noqa: E402
from svg.runner import save_traj             # noqa: E402
from svg.referee import outcome              # noqa: E402

import f3core as C                           # noqa: E402
import sim                                   # noqa: E402
import states                                # noqa: E402

OUT = os.path.join(N2, "out")
CFG = dict(name="old", a=4.0, tau=0.2)


def run_quad_match(V, k, we, opp, mode, s0, eps0=0.0, seed=0, t_max=4.0, iters=2000, record=True):
    kw = dict(cbf_brake=True, cbf_brake_a=CFG["a"], cbf_brake_tau=CFG["tau"]) if CFG["name"] == "new" else {}
    cfg = GameConfig(n_s=1, n_g=k, planar=True, M=1, t_max=t_max, guards_in_port=True, **kw)
    qs = QuadSim(cfg, record=record)
    pos0 = np.c_[s0.reshape(1 + k, 2), np.full(1 + k, cfg.z_plane)]
    obs = qs.reset(pos0)
    HS = C.heading_set(16)
    gidx = C.joint_guard_actions(HS, k)
    nT = len(sim.opp_types(we))
    belief = jnp.full((1, nT), 1.0 / nT)
    cum_eta = jnp.zeros(1); cum_gift = jnp.zeros(1)
    ost = {kk: jnp.asarray(v) for kk, v in sim.init_opp_state(s0[None], k, we, None).items()}
    key = jax.random.PRNGKey(seed)
    log = []
    n_rep = int(round(0.04 / cfg.dt_ctrl))
    min_wall = np.inf
    while True:
        s = jnp.asarray(obs["pos"][0, :, :2].reshape(1, -1), jnp.float32)
        _, _, belief, cum_eta, cum_gift, ost, key, out, _ = sim.step(
            V.Vflat, V.fn, s, jnp.zeros(1, bool), belief, cum_eta, cum_gift, ost, key,
            jnp.float32(np.inf), jnp.float32(eps0), jnp.float32(0.005), jnp.float32(300.0),
            k=k, we=we, mode=mode, opp=opp, iters=iters)
        aS, aG = int(out["aS"][0]), int(out["aG"][0])
        u = np.zeros((1 + k, 3))
        u[0, :2] = C.VS * HS[aS]
        u[1:, :2] = C.VG * HS[gidx[aG]]
        act = obs["alive"][0] & ~obs["arrived"][0]
        if CFG["name"] == "old":
            if k > 1:
                u[1:] = team_filter(u[None, 1:], obs["pos"][:, 1:], act[None, 1:], cfg, cfg.v_g, True)[0]
        else:   # every team through the filter (walls are part of the within-team CBF for every drone)
            u[:1] = team_filter(u[None, :1], obs["pos"][:, :1], act[None, :1], cfg, cfg.v_s, False)[0]
            u[1:] = team_filter(u[None, 1:], obs["pos"][:, 1:], act[None, 1:], cfg, cfg.v_g, True)[0]
        log.append(dict(t=float(obs["t"]), V=float(V(s)[0]), gift=float(out["gift"][0]),
                        eta=float(out["eta"][0]), lam=float(out["lam"][0]), res=float(out["res"][0])))
        for _ in range(n_rep):
            obs = qs.step(u)
            a_ = obs["alive"][0] & ~obs["arrived"][0]
            if a_.any():
                min_wall = min(min_wall, float((cfg.half - np.abs(obs["pos"][0][a_, :2])).min()))
        done, win = outcome(obs["alive"], obs["arrived"], obs["t"], cfg, 1)
        if done[0]:
            break
    traj = qs.trajectory()
    c = qs.counters.as_dict(0)
    return cfg, traj, log, bool(win[0]), dict(boundary_s=c["boundary_s"], boundary_g=c["boundary_g"],
                                             cross=c["cross"], friendly=c["friendly_g"] + c["friendly_s"],
                                             min_wall=min_wall)


def pick_states(V, k, we, opp, mode, pool, want, n=8):
    """As in f3_exploit/mujoco_demo.py (n candidates instead of 8)."""
    summ, _, _ = sim.run_matches(V, pool, k, we, opp, mode)
    v0, win = summ["v_star"], summ["win_E"]
    if want == "flip":
        cand = np.nonzero((v0 < 0) & win)[0]
        cand = cand[np.argsort(-v0[cand])]
    else:
        cand = np.nonzero(win & (v0 > 0.3))[0]
    return [(pool[i], float(v0[i])) for i in cand[:n]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="old", choices=["old", "new", "filt"])
    ap.add_argument("--a", type=float, default=4.0)
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--n_cand", type=int, default=8)
    ap.add_argument("--pool", type=int, default=0, help="state-pool size (0 = original 256 / 128)")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--tag", default="", help="suffix of the output json (extended runs)")
    a = ap.parse_args()
    CFG.update(name=a.cfg, a=a.a, tau=a.tau)
    os.makedirs(os.path.join(OUT, "traj"), exist_ok=True)
    only = os.environ.get("F3_ONLY", "")
    loaders = {1: lambda: C.Value.load(os.path.join(ROOT, "f1_hj/out/V_1v1.npz")),
               2: lambda: C.Value.load(os.path.join(ROOT, "f1_hj/out/V_2v1_fp16.npy"), jnp.float16)}
    plan = []
    if only != "2":
        plan += [(0, "guard_budget_vs_fixed_axis_striker", 1, "G", "axis+", "budget", "flip"),
                 (1, "striker_budget_vs_lagged_interpose_guard", 1, "S", "interpose", "budget", "flip"),
                 (2, "guard_gto_vs_hj_striker", 1, "G", "hj", "eq", "keep")]
    if only != "1":
        plan += [(3, "guards2_budget_vs_greedy_striker", 2, "G", "greedy", "budget", "flip"),
                 (4, "striker_budget_vs_pursuit_guards2", 2, "S", "pursuit", "budget", "flip")]
    res_path = os.path.join(OUT, f"f3_mujoco_{a.cfg}{a.tag}.json")
    summary = json.load(open(res_path)) if os.path.exists(res_path) else {}
    V, Vk = None, None
    t0 = time.time()
    for idx, name, k, we, opp, mode, want in plan:
        if Vk != k:
            V = None
            V, Vk = loaders[k](), k
        n_pool = a.pool or (256 if k == 1 else 128)
        if k == 1:
            p = states.sample_states(V, 1, n_pool, np.random.default_rng(5), v_lo=-0.8, v_hi=2.0, s_r=(2.5, 4.0),
                                     g_r=(1.0, 3.2))
        else:
            p = states.sample_states(V, 2, n_pool, np.random.default_rng(11), v_lo=-0.8, v_hi=2.0, s_r=(2.5, 4.0),
                                     g_r=(1.0, 3.2))
        p = p[np.abs(p).max(1) < 4.2]
        cands = pick_states(V, k, we, opp, mode, p, want, n=a.n_cand)
        rows, chosen = [], None
        for ci, (s0c, p0c) in enumerate(cands):
            cfg, traj, log, s_win, ex = run_quad_match(V, k, we, opp, mode, s0c, seed=idx)
            ww = (not s_win) if we == "G" else s_win
            rows.append(dict(cand=ci, P0=p0c, we_win=bool(ww), striker_win=bool(s_win), events=traj["events"],
                             sum_gift=float(sum(l_["gift"] for l_ in log)), sum_eta=float(sum(l_["eta"] for l_ in log)),
                             **ex))
            if ww and chosen is None:
                chosen = (ci, s0c, p0c, cfg, traj, log, s_win)
            if ci < 8 and not a.tag:   # keep the original candidate set's trajectories (videos / inspection)
                save_traj(os.path.join(OUT, "traj", f"f3_{a.cfg}_{name}_c{ci}.npz"), traj, cfg,
                          dict(name=name, cand=ci, cfg=a.cfg, we_win=bool(ww), s0=s0c.tolist(), P0=p0c))
        n8 = rows[:8]
        summary[name] = dict(we=we, opp=opp, mode=mode, k=k, n_candidates=len(rows),
                             quad_we_win_rate=float(np.mean([r["we_win"] for r in rows])) if rows else None,
                             quad_we_win_rate_first8=float(np.mean([r["we_win"] for r in n8])) if n8 else None,
                             boundary_exits=int(sum(r["boundary_s"] + r["boundary_g"] for r in rows)),
                             boundary_exits_first8=int(sum(r["boundary_s"] + r["boundary_g"] for r in n8)),
                             min_wall_clearance=float(min([r["min_wall"] for r in rows])) if rows else None,
                             demo_candidate=chosen[0] if chosen else None, demo_we_win=chosen is not None,
                             rows=rows)
        s = summary[name]
        print(f"[{a.cfg}] {name}: quad we-win {s['quad_we_win_rate']:.3f} over {len(rows)} candidates "
              f"(first 8: {s['quad_we_win_rate_first8']:.3f}); exits {s['boundary_exits']}; "
              f"min wall clearance {s['min_wall_clearance']:.2f}; demo cand {s['demo_candidate']}  "
              f"[{time.time() - t0:.0f}s]", flush=True)
        json.dump(summary, open(res_path, "w"), indent=1, default=float)
        if a.video and chosen is not None:
            from svg.render import render_video
            render_video(chosen[4], chosen[3], os.path.join(OUT, "videos", f"f3_{a.cfg}_{name}.mp4"), camera="top",
                         speed=0.25, title=f"{name.replace('_', ' ')} ({a.cfg})")


if __name__ == "__main__":
    main()
