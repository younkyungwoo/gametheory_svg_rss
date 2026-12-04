"""Quadrotor validation, behavior/safety metrics and videos for the final MAPPO-PSRO sigma*.

  quad  : sigma* vs sigma* on the MuJoCo quadrotor plant (QuadSim) and on the T1 tier from the same
          initial states (200 matches each), with the f2 behavior/safety metrics (f2_psro.analysis);
          also the f2 CEM-PSRO sigma* on the same initial states for reference.
  videos: 1-2 representative QuadSim episodes of the final equilibrium (MP4 + .npz + HTML replay).
Run:  python -m n3_mappo_psro.validate --stage quad --workers 10 ;  python -m n3_mappo_psro.validate --stage videos
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
import multiprocessing as mp
import time

import numpy as np

from svg.config import GameConfig
from svg.kin import KinSim
from svg.quad import QuadSim
from svg.runner import sample_init, save_traj

from f2_psro.analysis import instrumented_run, merge, summarize_behavior
from .agents import make_agent
from .common import OUT, dump
from .exploit import target

RES = os.path.join(OUT, "validation.json")


def behavior_task(args):
    """(specS, specG, E, seed, plant) -> merged instrumented results (as f2_psro.analysis.behavior_task)."""
    specS, specG, E, seed, plant = args
    cfg = GameConfig()
    rng = np.random.default_rng(seed)
    p0 = sample_init(cfg, E, rng)
    if plant == "kin":
        polS = make_agent(specS, E, np.random.default_rng(seed + 1))
        polG = make_agent(specG, E, np.random.default_rng(seed + 2))
        out = instrumented_run(KinSim(cfg, E, record_envs=range(E)), polS, polG, cfg, p0, np.random.default_rng(seed + 3))
    else:
        outs = []
        for e in range(E):
            pS = make_agent(specS, 1, np.random.default_rng(seed + 10 * e + 1))
            pG = make_agent(specG, 1, np.random.default_rng(seed + 10 * e + 2))
            outs.append(instrumented_run(QuadSim(cfg), pS, pG, cfg, p0[e:e + 1], np.random.default_rng(seed + 10 * e + 3)))
        out = merge(outs)
    return out


def member_names(spec, E, seed):
    a = make_agent(spec, E, np.random.default_rng(seed))
    return [spec["members"][i]["name"] for i in a.idx]


def quad(args):
    new, old = target("new"), target("old")
    pairs = {"new sigma* vs sigma*": (new["specS"], new["specG"]),
             "old sigma* vs sigma*": (old["specS"], old["specG"]),
             "new sigma_S* vs old sigma_G*": (new["specS"], old["specG"]),
             "old sigma_S* vs new sigma_G*": (old["specS"], new["specG"])}
    chunk, nch = 10, args.n_quad // 10
    tasks, keys = [], []
    for name, (a, b) in pairs.items():
        for c in range(nch):
            for plant in ("quad", "kin"):
                tasks.append((a, b, chunk, 900_000 + 1000 * c, plant)); keys.append((name, plant))
    t0 = time.time()
    with mp.get_context("fork").Pool(args.workers) as pool:
        outs = pool.map(behavior_task, tasks, chunksize=1)
    agg = {}
    for (name, plant), o in zip(keys, outs):
        agg.setdefault(name, {}).setdefault(plant, []).append(o)
    res = {}
    for name, d in agg.items():
        res[name] = {plant: summarize_behavior(merge(lst)) for plant, lst in d.items()}
        q, k = res[name]["quad"], res[name]["kin"]
        print(f"{name:32s} quad win {q['striker_win']:.3f}  kin win {k['striker_win']:.3f}  exch {q['exchanges_per_match']:.2f}/"
              f"{k['exchanges_per_match']:.2f}  ff {q['friendly_fire_per_match']:.3f} bnd {q['boundary_exits_per_match']:.3f} "
              f"dl {q['deadlocks_per_match']:.3f} cbf {q['cbf_intervention_rate']:.2f}", flush=True)
    # share of matches in which a neural member was sampled (quad uses per-match seeds seed+10e+1/2)
    neur = {}
    for name, (a, b) in pairs.items():
        nS = nG = 0
        for c in range(nch):
            for e in range(chunk):
                s = 900_000 + 1000 * c
                nS += a["members"][make_agent(a, 1, np.random.default_rng(s + 10 * e + 1)).idx[0]]["type"] == "rmappo"
                nG += b["members"][make_agent(b, 1, np.random.default_rng(s + 10 * e + 2)).idx[0]]["type"] == "rmappo"
        neur[name] = dict(neural_S_frac=nS / (nch * chunk), neural_G_frac=nG / (nch * chunk))
    out = dict(quad=res, neural_share=neur, n=args.n_quad, sec=time.time() - t0)
    dump(out, RES)
    print(f"quad validation done in {time.time()-t0:.0f}s", flush=True)


def videos(args):
    from svg.render import render_video, export_html
    vdir = os.path.join(OUT, "videos"); os.makedirs(vdir, exist_ok=True)
    new = target("new")
    cfg = GameConfig()
    wanted = [("equilibrium_neural_striker_win", lambda m, nS, nG: nS and m["striker_win"][0]),
              ("equilibrium_neural_guard_win", lambda m, nS, nG: nG and not m["striker_win"][0])]
    eps, index = [], {}
    for name, crit in wanted:
        for s in range(200):
            seed = 4242 + 97 * s
            p0 = sample_init(cfg, 1, np.random.default_rng(seed))
            pS = make_agent(new["specS"], 1, np.random.default_rng(seed + 1))
            pG = make_agent(new["specG"], 1, np.random.default_rng(seed + 2))
            mSn = new["specS"]["members"][pS.idx[0]]; mGn = new["specG"]["members"][pG.idx[0]]
            nS, nG = mSn["type"] == "rmappo", mGn["type"] == "rmappo"
            if not (nS or nG):
                continue
            sim = QuadSim(cfg, record=True)
            m = instrumented_run(sim, pS, pG, cfg, p0, np.random.default_rng(seed + 3))
            if crit(m, nS, nG) and len(m["cross_ev"]) >= 1:
                desc = (f"MAPPO-PSRO sigma*: Strikers {mSn['name']} vs Guards {mGn['name']} "
                        f"({'Striker' if m['striker_win'][0] else 'Guard'} win), MuJoCo quadrotors")
                traj = sim.trajectory()
                save_traj(os.path.join(vdir, f"{name}.npz"), traj, cfg, meta=dict(desc=desc, seed=seed))
                render_video(traj, cfg, os.path.join(vdir, f"{name}.mp4"), title=desc)
                index[name] = dict(desc=desc, seed=seed, striker_win=bool(m["striker_win"][0]), t_end=float(m["t_end"][0]),
                                   striker_member=mSn["name"], guard_member=mGn["name"],
                                   events=[(round(e["t"], 2), e["kind"]) for e in traj["events"]])
                eps.append((f"{name}: {desc}", traj))
                print(name, index[name], flush=True)
                break
    export_html(eps, cfg, os.path.join(vdir, "n3_replay.html"), title="MAPPO-PSRO equilibrium (MuJoCo quadrotor)")
    dump(index, os.path.join(vdir, "index.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["quad", "videos"])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--n_quad", type=int, default=200)
    args = ap.parse_args()
    quad(args) if args.stage == "quad" else videos(args)


if __name__ == "__main__":
    main()
