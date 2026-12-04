"""Measure how fast the MuJoCo quadrotor (svg/quad.py) can actually stop, to choose (a, tau) for the
braking-distance wall constraint in svg/cbf.py.

Part A (open loop): a single drone moving at v0 toward a bound is commanded to stop. We record the
distance it still travels along the approach direction before its velocity toward the bound is zero.
Three start states:
  cruise : steady flight at v0 (level attitude; no drag in the model, so this is the true cruise state)
  accel  : still accelerating toward the bound at full command when the stop command arrives
           (tilted the wrong way: worst attitude lag)
  lateral: cruise at v0 toward the bound plus 5 m/s sideways, and the stop command also reverses the
           sideways velocity (demands the full 20 m/s^2 horizontal authority at the same time;
           thrust saturation case for the floor)
Approach directions: horizontal (+x, a wall), down (-z, the floor), up (+z, the ceiling), and a 45-degree
dive (x and -z). The stopping distances are fitted by d = v tau + v^2 / (2 a).

Part B (closed loop): the drone is commanded at full speed toward the floor, the ceiling or a wall
(several approach angles), with or without per-step Gaussian jitter (std 0.3 or 0.6 of v_max per axis,
as from a stochastic policy), and the command goes through svg.cbf.team_filter. We record the deepest
point reached (clearance to the hard boundary: the referee removes a drone at |x| > 5, z > 5 or
z < r_drone = 0.15; here the plant runs in a large arena so nothing is removed and the overshoot is
measured). Compared: brake off (first-order CBF only) vs brake on for a grid of (a, tau).

Part C (plant): zero-mean command jitter with no filter. The cascaded controller climbs, because the
mixer clips rotor commands at 0 when the attitude loop asks for large torques, which raises the
collective thrust above what the vertical loop asked for (logged per run).

    python n2_brake/measure_brake.py [workers] -> n2_brake/out/brake_measure.json, fig_brake_measure.{pdf,png}
    python n2_brake/measure_brake.py plot      -> redraw the figure from the json
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from svg.config import GameConfig   # noqa: E402
from svg.quad import QuadSim        # noqa: E402
from svg.cbf import team_filter     # noqa: E402

OUT = os.path.join(HERE, "out")


def big_cfg():
    # one Guard (no arrival logic), large arena so nothing is removed during the open-loop test
    return GameConfig(n_s=0, n_g=1, arena_xy=60.0, arena_h=60.0, port_center=(100.0, 100.0, 100.0))


def stop_distance(direction, v0, mode, vmax=7.0, T=2.0):
    cfg = big_cfg()
    sim = QuadSim(cfg)
    d = np.asarray(direction, float); d /= np.linalg.norm(d)
    lat = np.cross(d, [0, 0, 1.0])
    if np.linalg.norm(lat) < 1e-6:
        lat = np.array([0.0, 1.0, 0.0])
    lat /= np.linalg.norm(lat)
    p0 = np.array([0.0, 0.0, 30.0])
    if mode == "cruise":
        obs = sim.reset(p0[None], vel0=(v0 * d)[None])
        cmd = np.zeros(3)
    elif mode == "lateral":
        obs = sim.reset(p0[None], vel0=(v0 * d + 5.0 * lat)[None])
        cmd = -5.0 * lat
    else:  # accel: spin up at full command, switch when the speed toward the bound reaches v0
        obs = sim.reset(p0[None])
        for _ in range(500):
            if obs["vel"][0, 0] @ d >= v0:
                break
            obs = sim.step((vmax * d)[None, None])
        cmd = np.zeros(3)
    x0 = obs["pos"][0, 0].copy()
    travel, t_stop = 0.0, np.nan
    for k in range(int(T / cfg.dt_ctrl)):
        obs = sim.step(cmd[None, None])
        s = (obs["pos"][0, 0] - x0) @ d
        travel = max(travel, s)
        if obs["vel"][0, 0] @ d <= 0.0:
            t_stop = (k + 1) * cfg.dt_ctrl
            break
    return travel, t_stop


def fit_a_tau(v, dist):
    # d = tau v + v^2/(2a): linear least squares in (tau, 1/(2a))
    A = np.c_[v, v ** 2]
    (tau, c), *_ = np.linalg.lstsq(A, dist, rcond=None)
    return float(1.0 / (2 * c)) if c > 0 else float("inf"), float(tau)


def envelope_a(v, dist, tau):
    """Largest a such that tau v + v^2/(2a) >= measured distance for every sample (conservative fit)."""
    rem = dist - tau * v
    with np.errstate(divide="ignore"):
        a = np.where(rem > 0, v ** 2 / (2 * np.maximum(rem, 1e-9)), np.inf)
    return float(a.min())


def part_a():
    dirs = {"wall (+x)": [1, 0, 0], "floor (-z)": [0, 0, -1], "ceiling (+z)": [0, 0, 1], "dive 45 deg": [1, 0, -1]}
    vs = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    res = {}
    for name, d in dirs.items():
        res[name] = {}
        for mode in ("cruise", "accel", "lateral"):
            dist, ts = zip(*[stop_distance(d, v, mode) for v in vs])
            dist = np.array(dist)
            a, tau = fit_a_tau(vs, dist)
            res[name][mode] = dict(v=vs.tolist(), d_stop=dist.tolist(), t_stop=list(ts), fit_a=a, fit_tau=tau,
                                   a_envelope_tau0p2=envelope_a(vs, dist, 0.2),
                                   a_envelope_tau0p15=envelope_a(vs, dist, 0.15),
                                   a_envelope_tau0p25=envelope_a(vs, dist, 0.25))
            print(f"{name:13s} {mode:8s} d_stop={np.round(dist, 2)}  fit a={a:5.1f} tau={tau:.3f}  "
                  f"a_env(tau=.2)={res[name][mode]['a_envelope_tau0p2']:.1f}", flush=True)
    return res


def closed_loop(args):
    """One drone is commanded at full speed toward `target` (floor / ceiling / wall), plus per-step
    Gaussian jitter of std jitter*vmax per axis (as from a stochastic policy), through team_filter(cfg_f).
    Returns the minimum clearance to the hard boundary over the run (negative = it would have exited)."""
    cfg_kw, target, angle_deg, jitter, seed = args
    T = 3.0
    real = replace(GameConfig(), n_s=0, n_g=1, **cfg_kw)            # filter geometry: the real arena
    cfg = replace(real, arena_xy=60.0, arena_h=60.0, port_center=(100.0, 100.0, 100.0))   # no removal
    sim = QuadSim(cfg)
    rng = np.random.default_rng(seed)
    th = np.deg2rad(angle_deg)
    if target == "floor":
        p0 = np.array([-3.5, 0.0, 3.5]); d = np.array([np.cos(th), 0.0, -np.sin(th)])    # angle = dive angle
    elif target == "ceiling":
        p0 = np.array([-3.5, 0.0, 1.5]); d = np.array([np.cos(th), 0.0, np.sin(th)])     # angle = climb angle
    else:
        p0 = np.array([0.0, 0.0, 2.5]); d = np.array([np.cos(th), np.sin(th), 0.0])      # angle = incidence
    obs = sim.reset(p0[None])
    vmax = real.v_s
    clear = np.inf
    for k in range(int(T / cfg.dt_ctrl)):
        u = vmax * d
        if jitter > 0:
            u = u + jitter * vmax * rng.standard_normal(3)
            u = u * min(1.0, vmax / np.linalg.norm(u))
        uf = team_filter(u[None, None], obs["pos"], np.ones((1, 1), bool), real, vmax, True)[0, 0]
        obs = sim.step(uf[None, None])
        p = obs["pos"][0, 0]
        c = min(p[2] - real.r_drone, real.arena_h - p[2], real.half - abs(p[0]), real.half - abs(p[1]))
        clear = min(clear, c)
    return float(clear)


def part_b(workers=10):
    import multiprocessing as mp
    settings = [("off", dict(cbf_brake=False))]
    for a in (2.0, 3.0, 4.0, 6.0, 8.0, 12.0):
        for tau in (0.1, 0.2, 0.3):
            settings.append((f"a={a:g},tau={tau:g}", dict(cbf_brake=True, cbf_brake_a=a, cbf_brake_tau=tau,
                                                          cbf_brake_a_up=None, cbf_brake_tau_up=None)))
    cases = []
    for target, angles in (("floor", (15, 45, 90)), ("ceiling", (15, 45, 90)), ("wall", (0, 45))):
        for ang in angles:
            for jit in (0.0, 0.3, 0.6):
                for s in range(4 if jit > 0 else 1):
                    cases.append((target, ang, jit, s))
    tasks = [(kw,) + c for _, kw in settings for c in cases]
    with mp.get_context("fork").Pool(workers) as pool:
        flat = pool.map(closed_loop, tasks, chunksize=4)
    res = {}
    for si, (name, kw) in enumerate(settings):
        cl = np.array(flat[si * len(cases):(si + 1) * len(cases)])
        by = {}
        for tgt in ("floor", "ceiling", "wall"):
            for jit in (0.0, 0.3, 0.6):
                m = np.array([c[0] == tgt and c[2] == jit for c in cases])
                by[f"{tgt}_j{jit:g}"] = dict(min=float(cl[m].min()), exits=int((cl[m] < 0).sum()), n=int(m.sum()))
        j0 = np.array([c[2] == 0.0 for c in cases])
        res[name] = dict(kw, min_clearance_nojitter=float(cl[j0].min()), n_exit_nojitter=int((cl[j0] < 0).sum()),
                         n_nojitter=int(j0.sum()), n_exit_jitter=int((cl[~j0] < 0).sum()), n_jitter=int((~j0).sum()),
                         by=by, per_case=cl.tolist())
        print(f"{name:18s} no jitter: min clearance {cl[j0].min():+.3f} m, exits {int((cl[j0] < 0).sum())}/{int(j0.sum())}; "
              f"jitter: exits {int((cl[~j0] < 0).sum())}/{int((~j0).sum())}  " +
              " ".join(f"{t}:{b['min']:+.2f}" for t, b in by.items() if t.endswith("j0")), flush=True)
    return res, cases


def part_c():
    """Zero nominal command + Gaussian jitter (horizontal only and all axes), no filter, 2 s, from hover.
    Records the altitude gained and, for the mechanism, the collective thrust the controller asks for
    vs the thrust the four rotors deliver after the mixer clips them to [0, f_max]."""
    from svg.quad import QuadController
    from svg.model import QUAD
    cfg = replace(GameConfig(), n_s=0, n_g=1, arena_xy=60.0, arena_h=60.0, port_center=(100.0, 100.0, 100.0))

    class Probe(QuadController):
        def __call__(self, pos, vel, quat, omega, v_cmd, z_ref=None):
            f = super().__call__(pos, vel, quat, omega, v_cmd, z_ref)
            a_des = self.kv * (v_cmd - vel)
            ah = np.linalg.norm(a_des[:, :2], axis=1, keepdims=True)
            a_des[:, :2] *= np.minimum(1.0, self.amax[:, None] / np.maximum(ah, 1e-9))
            a_des[:, 2] = np.clip(a_des[:, 2], -8.0, 15.0)
            from svg.quad import quat_to_mat
            F = self.m * (a_des + np.array([0.0, 0.0, 9.81]))
            b3 = quat_to_mat(quat)[:, :, 2]
            T = max(float(F[0] @ b3[0]), 0.0)
            self.log.append((T, float(f.sum()), float(b3[0, 2]), float(F[0, 2])))
            return f

    out = {}
    for axes in ("horizontal", "all"):
        for j in (0.0, 0.05, 0.1, 0.2, 0.3, 0.45):
            dz, Td, Tr, Fz_des, Fz_real = [], [], [], [], []
            for s in range(6):
                rng = np.random.default_rng(s)
                sim = QuadSim(cfg); sim.ctrl = Probe(cfg.amax_vec()); sim.ctrl.log = []
                obs = sim.reset(np.array([[0.0, 0.0, 30.0]]))
                for k in range(100):
                    u = j * cfg.v_g * rng.standard_normal(3)
                    if axes == "horizontal":
                        u[2] = 0.0
                    u *= min(1.0, cfg.v_g / max(np.linalg.norm(u), 1e-9))
                    obs = sim.step(u[None, None])
                L = np.array(sim.ctrl.log); m = QUAD["mass"]
                dz.append(float(obs["pos"][0, 0, 2] - 30.0))
                Td.append(L[:, 0].mean() / m); Tr.append(L[:, 1].mean() / m)
                Fz_des.append(L[:, 3].mean() / m); Fz_real.append(np.mean(L[:, 1] * L[:, 2]) / m)
            out[f"{axes}_{j:g}"] = dict(axes=axes, jitter=j, dz_mean=float(np.mean(dz)), dz=dz,
                                        T_cmd_over_m=float(np.mean(Td)), T_rotors_over_m=float(np.mean(Tr)),
                                        Fz_cmd_over_m=float(np.mean(Fz_des)), Fz_rotors_over_m=float(np.mean(Fz_real)))
            print(f"jitter {axes:10s} {j:4.2f}: climb in 2 s {np.mean(dz):+.2f} m  collective asked {np.mean(Td):5.2f} "
                  f"delivered {np.mean(Tr):5.2f} m/s^2 (vertical: asked {np.mean(Fz_des):5.2f}, got {np.mean(Fz_real):5.2f})",
                  flush=True)
    return out


def figure(ra, rb, rc):
    sys.path.insert(0, HERE)
    from plotstyle import setup, save
    plt = setup()
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    # (a) open-loop stopping distance vs the braking model
    ax = axs[0]
    cols = {"wall (+x)": "#257de0", "floor (-z)": "#f47230", "ceiling (+z)": "#00b894", "dive 45 deg": "#6a4ce2"}
    ls = {"cruise": "-", "lateral": ":"}
    for name, dd in ra.items():
        for mode in ("cruise", "lateral"):
            r = dd[mode]
            ax.plot(r["v"], r["d_stop"], ls[mode], color=cols[name], lw=1.3, label=name if mode == "cruise" else None)
    v = np.linspace(0, 6, 60)
    ax.plot(v, 0.2 * v + v ** 2 / 8.0, color="#191919", lw=2.0, label="model, a=4, τ=0.2")
    ax.plot([], [], "-", color="0.4", lw=1, label="steady cruise"); ax.plot([], [], ":", color="0.4", lw=1, label="+ sideways reversal")
    ax.set_xlabel("speed toward the bound (m/s)"); ax.set_ylabel("stopping distance (m)")
    ax.set_title("(a) open-loop stop", fontsize=8)
    ax.legend(fontsize=5.5, frameon=False, loc="upper left")
    ax.set_xlim(0, 6.2); ax.set_ylim(0, 6)
    # (b) closed loop, full-speed approach without jitter: worst clearance vs a
    ax = axs[1]
    names = [k for k in rb if k != "off"]
    A = sorted({rb[k]["cbf_brake_a"] for k in names}); T = sorted({rb[k]["cbf_brake_tau"] for k in names})
    tc = {0.1: "#257de0", 0.2: "#f47230", 0.3: "#00b894"}
    mk = {0.1: "o", 0.2: "s", 0.3: "^"}
    for t in T:
        ax.plot(A, [rb[f"a={a:g},tau={t:g}"]["min_clearance_nojitter"] for a in A], marker=mk[t], ms=4, lw=1.3,
                color=tc[t], label=f"brake, τ={t:g} s")
    ax.axhline(rb["off"]["min_clearance_nojitter"], color="#191919", ls="--", lw=1.2, label="no brake")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xscale("log"); ax.set_xticks(A); ax.set_xticklabels([f"{a:g}" for a in A])
    ax.set_xlabel("brake deceleration a (m/s²)"); ax.set_ylabel("worst clearance to boundary (m)")
    ax.set_title("(b) closed loop, steady command", fontsize=8)
    ax.legend(fontsize=5.5, frameon=False, loc="center left")
    # (c) jitter-driven climb (no filter, zero mean command)
    ax = axs[2]
    for axes, c, m_ in (("horizontal", "#257de0", "o"), ("all", "#f47230", "s")):
        rows = [r for r in rc.values() if r["axes"] == axes]
        ax.plot([r["jitter"] for r in rows], [r["dz_mean"] for r in rows], marker=m_, ms=4, lw=1.3, color=c,
                label=f"jitter on {'x, y' if axes == 'horizontal' else 'x, y, z'}")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xlabel("command jitter (std / v_max, per axis)"); ax.set_ylabel("altitude gained in 2 s (m)")
    ax.set_title("(c) zero-mean jitter: the quad climbs", fontsize=8)
    ax.legend(fontsize=5.5, frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, os.path.join(OUT, "fig_brake_measure"))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "plot":          # redraw from the saved json
        d = json.load(open(os.path.join(OUT, "brake_measure.json")))
        figure(d["open_loop"], d["closed_loop"], d["jitter_climb"])
        return
    t0 = time.time()
    ra = part_a()
    rb, cases = part_b(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
    rc = part_c()
    json.dump(dict(open_loop=ra, closed_loop=rb, closed_loop_cases=cases, jitter_climb=rc, wall_s=time.time() - t0),
              open(os.path.join(OUT, "brake_measure.json"), "w"), indent=1)
    figure(ra, rb, rc)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
