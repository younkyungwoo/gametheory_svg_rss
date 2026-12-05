"""Representative MuJoCo-quadrotor episodes for F2: search seeds for episodes that
show a given behavior, save trajectories (svg.runner.save_traj), MP4 (svg.render)
and one combined self-contained HTML replay.
Run:  python -m f2_psro.videos [--no_mp4]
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

from .analysis import instrumented_run
from .evalcore import make_policy, mix_spec
from .policies import STRIKER_SEEDS, GUARD_SEEDS

OUT = os.environ.get("F2_OUT", os.path.join(os.path.dirname(__file__), "out"))


def run_one(specS, specG, seed):
    cfg = GameConfig()
    rng = np.random.default_rng(seed)
    p0 = sample_init(cfg, 1, rng)
    pS = make_policy(specS, 1, np.random.default_rng(seed + 1))
    pG = make_policy(specG, 1, np.random.default_rng(seed + 2))
    sim = QuadSim(cfg, record=True)
    m = instrumented_run(sim, pS, pG, cfg, p0, np.random.default_rng(seed + 3))
    return cfg, sim.trajectory(), m, pS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_mp4", action="store_true")
    ap.add_argument("--tries", type=int, default=60)
    args = ap.parse_args()
    vdir = os.path.join(OUT, "videos"); os.makedirs(vdir, exist_ok=True)
    try:
        from .live_policies import _final_specs
        sigS, sigG = _final_specs()
    except Exception:
        sigS = mix_spec("S", np.array(list(STRIKER_SEEDS.values())))
        sigG = mix_spec("G", np.array(list(GUARD_SEEDS.values())))
    seedS = {k: mix_spec("S", v[None]) for k, v in STRIKER_SEEDS.items()}
    seedG = {k: mix_spec("G", v[None]) for k, v in GUARD_SEEDS.items()}

    def feint_win(m, pS):
        return bool(m["striker_win"][0]) and bool((pS.feint & pS.switched).any())

    def pair_guard_win(m, pS):
        return (not m["striker_win"][0]) and any(e["pair"] for e in m["cross_ev"])

    def sweep_win(m, pS):
        return bool(m["striker_win"][0]) and any(e["striker_ram"] for e in m["cross_ev"])

    def split_win(m, pS):
        return bool(m["striker_win"][0]) and len(m["cross_ev"]) >= 1

    def eq_any(m, pS):            # prefer an equilibrium episode with at least two interdictions
        return len(m["cross_ev"]) >= 2

    wanted = [
        ("equilibrium_match", sigS, sigG, eq_any, "sigma_S* vs sigma_G* (final PSRO meta-strategies)"),
        ("split_attack", seedS["direct_split"], sigG, split_win, "split penetration beats the equilibrium Guards"),
        ("feint", seedS["feint_split"], seedG["coalition"], feint_win, "feint: axis switch induces Guard reassignment"),
        ("coalition_interception", sigS, seedG["coalition"], pair_guard_win, "pair (coalition) interception, Guard win"),
        ("critical_guard_sweep", seedS["sweeper"], seedG["layered"], sweep_win, "Striker sweeps a critical Guard"),
    ]
    episodes, index = [], {}
    for name, a, b, crit, desc in wanted:
        found = None
        for s in range(args.tries):
            cfg, traj, m, pS = run_one(a, b, 4242 + 97 * s)
            if crit(m, pS):
                found = (cfg, traj, m, s)
                break
        if found is None:
            print("no episode found for", name); continue
        cfg, traj, m, s = found
        path = os.path.join(vdir, f"{name}.npz")
        save_traj(path, traj, cfg, meta=dict(desc=desc, seed=s, striker_win=bool(m["striker_win"][0])))
        index[name] = dict(desc=desc, seed=s, striker_win=bool(m["striker_win"][0]), t_end=float(m["t_end"][0]),
                           events=[(round(e["t"], 2), e["kind"]) for e in traj["events"]])
        episodes.append((f"{name}: {desc}", traj))
        print(name, index[name])
        if not args.no_mp4:
            try:
                from svg.render import render_video
                render_video(traj, cfg, os.path.join(vdir, f"{name}.mp4"), title=desc)
            except Exception as ex:  # rendering is optional
                print("render failed:", ex)
    try:
        from svg.render import export_html
        export_html(episodes, GameConfig(), os.path.join(vdir, "f2_replay.html"), title=f"F2: {GameConfig().n_s} Strikers vs {GameConfig().n_g} Guards (MuJoCo quadrotor)")
    except Exception as ex:
        print("html failed:", ex)
    json.dump(index, open(os.path.join(vdir, "index.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
