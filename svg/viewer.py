"""Interactive MuJoCo viewer (run on the server's VNC display).

Replay saved trajectories (any .npz written by svg.runner.save_traj):
    DISPLAY=:0 python -m svg.viewer replay path/to/a.npz [path/to/b.npz ...] [--speed 0.5]

Run live quadrotor matches with any policies (module:Class, default = basic ones):
    DISPLAY=:0 python -m svg.viewer live [--striker svg.policies_basic:StrikerDirect]
                                         [--guard svg.policies_basic:GuardInterposeRam]
                                         [--n_s 3 --n_g 5 --planar --seed 0 --speed 0.5]

Keys (in the viewer window):  SPACE pause/resume   N next match/file   R restart
                              ] / [ faster / slower   TAB / Shift+TAB show MuJoCo UI panels
"""
from __future__ import annotations

import argparse
import importlib
import time

import numpy as np

GREY = np.array([0.55, 0.55, 0.55, 1.0])
GREEN = np.array([0.15, 0.75, 0.30, 1.0])
RED = np.array([0.90, 0.22, 0.20, 1.0])
BLUE = np.array([0.18, 0.42, 0.90, 1.0])


class _Keys:
    def __init__(self, speed):
        self.paused = False
        self.next = False
        self.restart = False
        self.speed = speed

    def __call__(self, key):
        if key == 32:
            self.paused = not self.paused
        elif key in (78,):          # N
            self.next = True
        elif key in (82,):          # R
            self.restart = True
        elif key == 93:             # ]
            self.speed = min(4.0, self.speed * 1.5)
        elif key == 91:             # [
            self.speed = max(0.05, self.speed / 1.5)


def _ids(model, n_s, n_g):
    import mujoco
    names = [f"s{i}" for i in range(n_s)] + [f"g{j}" for j in range(n_g)]
    core = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{n}_core") for n in names]
    hull = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{n}_hull") for n in names]
    return core, hull


def _colorize(model, core, hull, team, alive, arrived):
    for i in range(len(core)):
        base = RED if team[i] == 0 else BLUE
        c = GREY if not alive[i] else (GREEN if arrived[i] else base)
        model.geom_rgba[core[i]] = c
        model.geom_rgba[hull[i]] = np.r_[c[:3], 0.0 if not alive[i] else 0.35]


def _trails(viewer, hist, team):
    import mujoco
    scn = viewer.user_scn
    scn.ngeom = 0
    for i in range(hist.shape[1]):
        base = RED if team[i] == 0 else BLUE
        for k in range(0, hist.shape[0], 2):
            if scn.ngeom >= scn.maxgeom:
                return
            a = 0.15 + 0.6 * k / max(1, hist.shape[0])
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.025, 0, 0]),
                                hist[k, i], np.eye(3).ravel(), np.r_[base[:3], a].astype(np.float32))
            scn.ngeom += 1


def replay(paths, speed):
    import mujoco
    import mujoco.viewer
    from .runner import load_traj
    from .model import build_xml
    from .render import _render_positions

    keys = _Keys(speed)
    fi = 0
    tr, cfg, _ = load_traj(paths[fi])

    def load(idx):
        tr, cfg, meta = load_traj(paths[idx])
        team = np.asarray(tr["team"])
        n_s, n_g = int((team == 0).sum()), int((team == 1).sum())
        model = mujoco.MjModel.from_xml_string(build_xml(cfg, n_s, n_g))
        model.vis.global_.offwidth = 1920
        return tr, cfg, team, n_s, n_g, model, mujoco.MjData(model)

    tr, cfg, team, n_s, n_g, model, data = load(fi)
    while True:
        core, hull = _ids(model, n_s, n_g)
        pos = _render_positions(tr)
        quat = tr.get("quat")
        T, N = pos.shape[:2]
        print(f"[replay] {paths[fi]}  ({T} frames, plant={tr.get('plant')})  SPACE pause, N next, R restart, [ ] speed")
        with mujoco.viewer.launch_passive(model, data, key_callback=keys, show_left_ui=False, show_right_ui=False) as v:
            v.cam.lookat[:] = [0, 0, 1.5]; v.cam.distance = 14; v.cam.azimuth = 135; v.cam.elevation = -35
            k, t_acc, last = 0, 0.0, time.time()
            while v.is_running():
                now = time.time(); dt = now - last; last = now
                if keys.restart:
                    k, keys.restart = 0, False
                if keys.next:
                    keys.next = False
                    break
                if not keys.paused:
                    t_acc += dt * keys.speed
                    while t_acc >= cfg.dt_ctrl:
                        t_acc -= cfg.dt_ctrl
                        k = k + 1 if k < T - 1 else 0
                        if k == 0:
                            time.sleep(0.8)
                qp = data.qpos.reshape(N, 7)
                qp[:, :3] = pos[k]
                qp[:, 3:] = quat[k] if quat is not None and len(quat) else [1, 0, 0, 0]
                _colorize(model, core, hull, team, tr["alive"][k], tr["arrived"][k])
                mujoco.mj_forward(model, data)
                with v.lock():
                    _trails(v, pos[max(0, k - 50):k + 1], team)
                v.sync()
                time.sleep(0.005)
            else:
                return
        fi = (fi + 1) % len(paths)
        tr, cfg, team, n_s, n_g, model, data = load(fi)


def _load_cls(spec):
    mod, cls = spec.split(":")
    return getattr(importlib.import_module(mod), cls)


def live(args):
    import mujoco
    import mujoco.viewer
    from .config import GameConfig
    from .quad import QuadSim
    from .runner import sample_init
    from .cbf import team_filter
    from .referee import outcome

    cfg = GameConfig(n_s=args.n_s, n_g=args.n_g, planar=args.planar)
    rng = np.random.default_rng(args.seed)
    pol_s, pol_g = _load_cls(args.striker)(), _load_cls(args.guard)()
    sim = QuadSim(cfg)
    keys = _Keys(args.speed)
    core, hull = _ids(sim.model, cfg.n_s, cfg.n_g)
    team = cfg.team_vec()
    with mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=keys, show_left_ui=False, show_right_ui=False) as v:
        v.cam.lookat[:] = [0, 0, 1.5]; v.cam.distance = 14; v.cam.azimuth = 135; v.cam.elevation = -35
        n_match, wins = 0, 0
        while v.is_running():
            obs = sim.reset(sample_init(cfg, 1, rng)[0])
            pol_s.reset(1, rng); pol_g.reset(1, rng)
            hist = [obs["pos"][0].copy()]
            keys.restart = keys.next = False
            while v.is_running():
                t0 = time.time()
                if keys.next or keys.restart:
                    break
                if not keys.paused:
                    act = obs["alive"] & ~obs["arrived"]
                    u_s = team_filter(np.asarray(pol_s(obs, cfg)).reshape(1, cfg.n_s, 3), obs["pos"][:, :cfg.n_s],
                                      act[:, :cfg.n_s], cfg, cfg.v_s, False)
                    u_g = team_filter(np.asarray(pol_g(obs, cfg)).reshape(1, cfg.n_g, 3), obs["pos"][:, cfg.n_s:],
                                      act[:, cfg.n_s:], cfg, cfg.v_g, True)
                    with v.lock():
                        obs = sim.step(np.concatenate([u_s, u_g], 1))
                        _colorize(sim.model, core, hull, team, obs["alive"][0], obs["arrived"][0])
                        hist.append(obs["pos"][0].copy())
                        _trails(v, np.asarray(hist[-50:]), team)
                    done, win = outcome(obs["alive"], obs["arrived"], obs["t"], cfg, cfg.n_s)
                    if done[0]:
                        n_match += 1; wins += int(win[0])
                        print(f"match {n_match}: {'STRIKER' if win[0] else 'GUARD'} win at t={obs['t']:.2f}s "
                              f"(Striker win rate so far {wins}/{n_match})  events={[(round(e['t'],2), e['kind']) for e in sim.events]}")
                        v.sync(); time.sleep(1.5)
                        break
                v.sync()
                time.sleep(max(0.0, cfg.dt_ctrl / keys.speed - (time.time() - t0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay"); r.add_argument("paths", nargs="+"); r.add_argument("--speed", type=float, default=0.5)
    l = sub.add_parser("live")
    l.add_argument("--striker", default="svg.policies_basic:StrikerDirect")
    l.add_argument("--guard", default="svg.policies_basic:GuardInterposeRam")
    l.add_argument("--n_s", type=int, default=3); l.add_argument("--n_g", type=int, default=5)
    l.add_argument("--planar", action="store_true"); l.add_argument("--seed", type=int, default=0)
    l.add_argument("--speed", type=float, default=0.5)
    a = ap.parse_args()
    if a.cmd == "replay":
        replay(a.paths, a.speed)
    else:
        live(a)


if __name__ == "__main__":
    main()
