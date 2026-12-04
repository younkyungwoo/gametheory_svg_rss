"""Quadrotor videos of cases that left the arena under the old safety layer and brake under the new one.
Each case is re-run with recording under both configurations from the same initial state and seeds,
then rendered with svg.render (MP4) and saved as a trajectory (.npz, svg.runner.save_traj), plus one
self-contained HTML replay with all episodes.

    python n2_brake/videos.py f1 --k 1 --ep 377          # F1 HJ transfer episode (index into samples_1v1)
    python n2_brake/videos.py f2 --pair "sweeper vs sigmaG*" --seed 900000 --env 3 --configs old,new
  -> n2_brake/out/videos/*.mp4, n2_brake/out/traj/vid_*.npz, n2_brake/out/videos/index.json
"""
from __future__ import annotations

import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import json
import sys
from dataclasses import replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")


def _index_add(entry):
    p = os.path.join(OUT, "videos", "index.json")
    idx = json.load(open(p)) if os.path.exists(p) else []
    idx = [e for e in idx if e["file"] != entry["file"]] + [entry]
    json.dump(idx, open(p, "w"), indent=1, default=float)


def f1_case(k, ep, a=4.0, tau=0.2, speed=0.5):
    import f1_quad_transfer as F1
    from svg.runner import save_traj
    from svg.render import render_video
    tag = "1v1" if k == 1 else "2v1"
    z = np.load(os.path.join(ROOT, "f1_hj", "out", f"samples_{tag}.npz"))
    x0 = z["x0"][ep:ep + 1]
    v0 = float(z["v0"][ep])
    hv1, hv2, la1, la2 = F1.make_policies(k)
    eps = []
    for name, kw in (("old", {}), ("brake", dict(cbf_brake=True, cbf_brake_a=a, cbf_brake_tau=tau))):
        s_win, t_end, sims, cfg = F1.run_quad(x0, k, la1, la2, 20.0, record=[0], verbose=False, cfg_kw=kw)
        c = sims[0].counters.as_dict(0)
        tr = sims[0].trajectory()
        ex = [e for e in tr["events"] if e["kind"] == "boundary"]
        title = (f"F1 {tag} ep {ep}, {'first-order wall CBF' if name == 'old' else f'braking CBF a={a:g} tau={tau:g}'}: "
                 f"{'Striker wins' if s_win[0] else 'Guard wins'}{', boundary exit' if ex else ''}")
        stem = f"f1_{tag}_ep{ep}_{name}"
        meta = dict(formulation="F1", game=tag, ep=ep, V0=v0, cfg=name, striker_win=bool(s_win[0]), counters=c)
        save_traj(os.path.join(OUT, "traj", f"vid_{stem}.npz"), tr, cfg, meta)
        render_video(tr, cfg, os.path.join(OUT, "videos", f"{stem}.mp4"), camera="top", speed=speed, title=title)
        _index_add(dict(file=f"{stem}.mp4", title=title, **meta))
        print(stem, "striker_win", bool(s_win[0]), "events", tr["events"], flush=True)
        eps.append((f"{tag} ep{ep} {name}", tr, cfg))
    return eps


def f2_case(pair, seed, env, configs, speed=0.5):
    import f2_quad_eval as Q
    import f2_psro.policies as F2P
    from f2_psro.evalcore import make_policy
    from svg.config import GameConfig
    from svg.quad import QuadSim
    from svg.runner import sample_init, save_traj
    from svg.render import render_video
    specS, specG = Q.pairings()[pair]
    eps = []
    for cname in configs:
        kw, gov = Q.config_spec(cname)
        F2P.GOVERNOR_ON = gov
        cfg = replace(GameConfig(), **kw)
        p0 = sample_init(cfg, 10, np.random.default_rng(seed))
        e = env
        pS = make_policy(specS, 1, np.random.default_rng(seed + 10 * e + 1))
        pG = make_policy(specG, 1, np.random.default_rng(seed + 10 * e + 2))
        qs = QuadSim(cfg, record=True)
        if cname.endswith("_desat"):
            from plant_desat import DesatController
            qs.ctrl = DesatController(cfg.amax_vec())
        elif cname.endswith("_vp"):
            from plant_desat import VertPrioController
            qs.ctrl = VertPrioController(cfg.amax_vec())
        o = Q.instrumented_run(qs, pS, pG, cfg, p0[e:e + 1], np.random.default_rng(seed + 10 * e + 3))
        tr = qs.trajectory()
        nb = int(o["boundary"][0])
        lab = {"old": "first-order CBF + F2 governor", "new": "braking CBF, no governor",
               "none": "first-order CBF, no governor"}.get(cname, cname)
        title = (f"F2 {pair}: {lab}: {'Strikers win' if o['striker_win'][0] else 'Guards win'}"
                 f"{f', {nb} boundary exit(s)' if nb else ', no exit'}")
        safe = pair.replace("*", "star").replace(" ", "_")
        stem = f"f2_{safe}_s{seed}_e{env}_{cname}"
        meta = dict(formulation="F2", pair=pair, seed=seed, env=env, cfg=cname, striker_win=bool(o["striker_win"][0]),
                    boundary=nb, exits=o["exit_list"])
        save_traj(os.path.join(OUT, "traj", f"vid_{stem}.npz"), tr, cfg, meta)
        render_video(tr, cfg, os.path.join(OUT, "videos", f"{stem}.mp4"), camera="iso", speed=speed, title=title)
        _index_add(dict(file=f"{stem}.mp4", title=title, **{k_: v for k_, v in meta.items() if k_ != "exits"}))
        print(stem, title, o["exit_list"], flush=True)
        eps.append((f"{pair} {cname}", tr, cfg))
    F2P.GOVERNOR_ON = True
    return eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["f1", "f2"])
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--ep", type=int, default=377)
    ap.add_argument("--pair", default="sweeper vs sigmaG*")
    ap.add_argument("--seed", type=int, default=900_000)
    ap.add_argument("--env", type=int, default=0)
    ap.add_argument("--configs", default="old,new")
    a = ap.parse_args()
    os.makedirs(os.path.join(OUT, "videos"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "traj"), exist_ok=True)
    from svg.render import export_html
    if a.which == "f1":
        eps = f1_case(a.k, a.ep)
        export_html([(n, t) for n, t, c in eps], eps[0][2], os.path.join(OUT, "videos", f"replay_f1_ep{a.ep}.html"),
                    title="n2_brake: F1 quadrotor episode, first-order vs braking wall CBF")
    else:
        eps = f2_case(a.pair, a.seed, a.env, a.configs.split(","))
        safe = a.pair.replace("*", "star").replace(" ", "_")
        export_html([(n, t) for n, t, c in eps], eps[0][2],
                    os.path.join(OUT, "videos", f"replay_f2_{safe}_s{a.seed}_e{a.env}.html"),
                    title=f"n2_brake: F2 {a.pair}, old vs new safety layer")


if __name__ == "__main__":
    main()
