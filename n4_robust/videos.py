"""MuJoCo quadrotor videos for N4 (robust opponent constraints).

  1. rammer_vs_{unfiltered,robust}_guard: RamStriker (2 rammers + 1 sigma_S* penetrator) vs
     sigma_G*, same initial state, without and with the T1 robust filter (kappa = 1) on the
     Guards' non-engaged edges. Chosen: a seed where the unfiltered Guards lose a drone on a
     non-engaged edge and the robust Guards lose none.
  2. exploiter_vs_{unfiltered,yielding}_guard: the CEM Striker exploiter found against the
     robust Guards (exploit.json, setting with the largest gain over the baseline exploiter) vs
     sigma_G* without and with that filter.
     Chosen: a seed where the exploiter loses against the unfiltered Guards and wins against
     the yielding ones.
Run: MUJOCO_GL=egl python -m n4_robust.videos
"""
from __future__ import annotations

import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json

import numpy as np

from svg.config import GameConfig
from svg.quad import QuadSim
from svg.runner import sample_init, save_traj
from svg.render import render_video, export_html

from f2_psro.evalcore import mix_spec

from .common import OUT, sigma_specs, run_batch


def episode(specS, specG, fspec, seed, record=False):
    cfg = GameConfig()
    p0 = sample_init(cfg, 1, np.random.default_rng(seed))
    sim = QuadSim(cfg, record=record)
    fq = dict(fspec, kv=6.0) if fspec else None
    m = run_batch(sim, specS, specG, fq, cfg, p0, seed)
    return cfg, sim, {k: float(np.asarray(v).ravel()[0]) for k, v in m.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tries", type=int, default=40)
    ap.add_argument("--no_mp4", action="store_true")
    args = ap.parse_args()
    vdir = os.path.join(OUT, "videos"); os.makedirs(vdir, exist_ok=True)
    specS, specG, _ = sigma_specs()
    ramS = {"kind": "ramS", "base": specS, "n_ram": 2}
    rob = dict(team="G", form="t1", kappa=1.0, mask="assign")
    eps = []
    index = {}

    def save(name, cfg, sim, m, title):
        tr = sim.trajectory()
        save_traj(os.path.join(vdir, f"{name}.npz"), tr, cfg, meta=dict(title=title, metrics=m))
        if not args.no_mp4:
            render_video(tr, cfg, os.path.join(vdir, f"{name}.mp4"), speed=0.5, title=title)
        eps.append((title, tr))
        index[name] = dict(title=title, metrics=m)
        print("saved", name, m, flush=True)

    # 1. rammer vs unfiltered / robust Guards
    for s in range(args.tries):
        seed = 77_000 + 13 * s
        _, _, m0 = episode(ramS, specG, None, seed)
        if m0["G_unint"] < 1:
            continue
        _, _, m1 = episode(ramS, specG, rob, seed)
        if m1["G_unint"] == 0 and m1["G_active"] > 0:
            cfg, sim, m0 = episode(ramS, specG, None, seed, record=True)
            save("rammer_vs_unfiltered_guard", cfg, sim, m0, "Rammers vs unfiltered Guards (team CBF only)")
            cfg, sim, m1 = episode(ramS, specG, rob, seed, record=True)
            save("rammer_vs_robust_guard", cfg, sim, m1, "Rammers vs robust Guards (T1, kappa = 1)")
            break

    # 2. exploiter vs unfiltered / yielding Guards
    ex = json.load(open(os.path.join(OUT, "exploit.json")))
    keys = [k for k in ex if k.split("|")[1] != "base" and "brS" in ex[k]]
    if keys:
        k = max(keys, key=lambda k: ex[k]["J_brS"] - ex.get("base", {}).get("J_brS", 0.0))   # largest exploiter gain
        kp = float(ex[k]["kappa"])
        br = mix_spec("S", np.array(ex[k]["brS"])[None])
        robk = dict(team="G", form=k.split("|")[0], kappa=kp, mask="assign")
        for s in range(args.tries):
            seed = 88_000 + 17 * s
            _, _, m0 = episode(br, specG, None, seed)
            if m0["win"] > 0:
                continue
            _, _, m1 = episode(br, specG, robk, seed)
            if m1["win"] > 0 and m1["G_active"] > 0:
                cfg, sim, m0 = episode(br, specG, None, seed, record=True)
                save("exploiter_vs_unfiltered_guard", cfg, sim, m0, "Exploiter Striker vs unfiltered Guards")
                cfg, sim, m1 = episode(br, specG, robk, seed, record=True)
                save("exploiter_vs_yielding_guard", cfg, sim, m1, f"Exploiter Striker vs yielding Guards (kappa = {kp:g})")
                break
    if eps:
        export_html(eps, GameConfig(), os.path.join(vdir, "n4_replay.html"), title="N4 robust opponent constraints")
    json.dump(index, open(os.path.join(vdir, "index.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
