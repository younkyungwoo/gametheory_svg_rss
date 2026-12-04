"""Match runner, initial-condition sampler, policy interface, trajectory I/O.

Policy interface (both teams):
    class MyPolicy:
        team = "S" or "G"
        def reset(self, E: int, rng: np.random.Generator): ...
        def __call__(self, obs: dict, cfg: GameConfig) -> np.ndarray  # (E, n_team, 3) velocity cmds
obs = dict(pos (E,N,3), vel (E,N,3), alive (E,N), arrived (E,N), t float); drones
ordered Strikers [0, n_s) then Guards [n_s, N). Commands for removed/arrived
drones are ignored. Commands pass through the within-team CBF before the plant.
"""
from __future__ import annotations

import json
import numpy as np

from .config import GameConfig
from .cbf import team_filter
from .referee import outcome


# ---------------------------------------------------------------- scenarios
def sample_init(cfg: GameConfig, E: int, rng: np.random.Generator, min_sep: float = 0.8,
                s_band=(3.6, 4.3), g_rad=(1.4, 3.5), z_rng=(1.5, 3.5)) -> np.ndarray:
    """Strikers on the arena perimeter band, Guards in an annulus around the port."""
    N = cfg.n_s + cfg.n_g
    out = np.zeros((E, N, 3))
    pc = cfg.port()
    for e in range(E):
        while True:
            P = np.zeros((N, 3))
            for i in range(cfg.n_s):
                side = rng.integers(4)
                a = rng.uniform(-s_band[1], s_band[1])
                b = rng.uniform(*s_band) * (1 if side % 2 == 0 else -1)
                P[i, :2] = (b, a) if side < 2 else (a, b)
            for j in range(cfg.n_g):
                r = rng.uniform(*g_rad)
                th = rng.uniform(0, 2 * np.pi)
                P[cfg.n_s + j, :2] = pc[:2] + r * np.array([np.cos(th), np.sin(th)])
            P[:, 2] = cfg.z_plane if cfg.planar else rng.uniform(*z_rng, size=N)
            d = np.linalg.norm(P[:, None] - P[None], axis=-1) + np.eye(N) * 1e9
            if d.min() >= min_sep:
                out[e] = P
                break
    return out


# ---------------------------------------------------------------- runner
def run_match(sim, pol_s, pol_g, cfg: GameConfig, pos0, use_cbf: bool = True,
              rng: np.random.Generator | None = None, stop_when_done: bool = True, filter_fn=None) -> dict:
    """Runs a batch of matches. Returns per-env outcome and safety metrics.

    filter_fn: optional replacement for the default within-team filter,
    called as filter_fn(u_s, u_g, obs, active, cfg) -> (f_s, f_g)."""
    rng = np.random.default_rng() if rng is None else rng
    obs = sim.reset(pos0)
    E, n_s, N = sim.E, cfg.n_s, sim.N
    pol_s.reset(E, rng)
    pol_g.reset(E, rng)
    done = np.zeros(E, bool)
    s_win = np.zeros(E, bool)
    t_end = np.full(E, cfg.t_max)
    interv_sum = np.zeros(E); interv_cnt = np.zeros(E); interv_big = np.zeros(E)
    stall = np.zeros((E, N)); deadlocks = np.zeros(E, np.int32)
    snap = None
    n_steps = int(round(cfg.t_max / cfg.dt_ctrl))
    for k in range(n_steps):
        active = obs["alive"] & ~obs["arrived"]
        u_s = np.asarray(pol_s(obs, cfg), float).reshape(E, n_s, 3)
        u_g = np.asarray(pol_g(obs, cfg), float).reshape(E, N - n_s, 3)
        u_nom = np.concatenate([u_s, u_g], 1)
        if use_cbf and filter_fn is not None:
            f_s, f_g = filter_fn(u_s, u_g, obs, active, cfg)
            u = np.concatenate([f_s, f_g], 1)
        elif use_cbf:
            f_s = team_filter(u_s, obs["pos"][:, :n_s], active[:, :n_s], cfg, cfg.v_s, False)
            f_g = team_filter(u_g, obs["pos"][:, n_s:], active[:, n_s:], cfg, cfg.v_g, True)
            u = np.concatenate([f_s, f_g], 1)
        else:
            u = u_nom
        # safety-layer intervention and deadlock statistics (active, not-yet-done envs)
        live = active & ~done[:, None]
        dlt = np.linalg.norm(u - u_nom, axis=-1)
        interv_sum += (dlt * live).sum(1); interv_cnt += live.sum(1); interv_big += ((dlt > 0.25) & live).sum(1)
        spd = np.linalg.norm(obs["vel"], axis=-1)
        stuck = live & (spd < 0.25) & (np.linalg.norm(u_nom, axis=-1) > 1.0) & (dlt > 0.5)
        stall = np.where(stuck, stall + cfg.dt_ctrl, 0.0)
        deadlocks += ((stall >= 1.0) & (stall < 1.0 + cfg.dt_ctrl / 2)).sum(1).astype(np.int32)
        u[~active] = 0.0
        obs = sim.step(u)
        d, w = outcome(obs["alive"], obs["arrived"], obs["t"], cfg, n_s)
        newly = d & ~done
        if newly.any():
            s_win[newly] = w[newly]
            t_end[newly] = obs["t"]
            if snap is None:
                snap = {}
            for e in np.nonzero(newly)[0]:
                snap[int(e)] = (obs["alive"][e].copy(), obs["arrived"][e].copy())
            done |= newly
        if stop_when_done and done.all():
            break
    alive_end = np.stack([snap[e][0] if snap and e in snap else obs["alive"][e] for e in range(E)])
    arr_end = np.stack([snap[e][1] if snap and e in snap else obs["arrived"][e] for e in range(E)])
    c = sim.counters.as_dict()
    return dict(
        striker_win=s_win, t_end=t_end, done=done,
        arrivals=arr_end[:, :n_s].sum(1),
        strikers_alive=(alive_end[:, :n_s] & ~arr_end[:, :n_s]).sum(1),
        guards_alive=alive_end[:, n_s:].sum(1),
        cross=c["cross"], friendly_s=c["friendly_s"], friendly_g=c["friendly_g"],
        boundary_s=c["boundary_s"], boundary_g=c["boundary_g"],
        cbf_mean_dv=interv_sum / np.maximum(interv_cnt, 1),
        cbf_rate=interv_big / np.maximum(interv_cnt, 1),
        deadlocks=deadlocks,
    )


def summarize(res: dict) -> dict:
    """Scalar summary of a run_match result (means over envs)."""
    E = len(res["striker_win"])
    cross = res["cross"].sum()
    return dict(
        n=int(E),
        striker_win_rate=float(res["striker_win"].mean()),
        mean_arrivals=float(res["arrivals"].mean()),
        exchanges_per_match=float(res["cross"].mean()),
        friendly_fire_per_match=float((res["friendly_s"] + res["friendly_g"]).mean()),
        boundary_exits_per_match=float((res["boundary_s"] + res["boundary_g"]).mean()),
        cbf_intervention_rate=float(res["cbf_rate"].mean()),
        cbf_mean_dv=float(res["cbf_mean_dv"].mean()),
        deadlocks_per_match=float(res["deadlocks"].mean()),
        total_cross=int(cross),
    )


# ---------------------------------------------------------------- trajectory I/O
def save_traj(path, traj: dict, cfg: GameConfig, meta: dict | None = None):
    arrays = {k: np.asarray(v) for k, v in traj.items() if k not in ("events", "plant")}
    info = dict(events=traj.get("events", []), plant=traj.get("plant", ""), cfg=cfg.to_dict(), meta=meta or {})
    np.savez_compressed(path, info=np.array(json.dumps(info, default=float)), **arrays)


def load_traj(path):
    z = np.load(path, allow_pickle=False)
    info = json.loads(str(z["info"]))
    traj = {k: z[k] for k in z.files if k != "info"}
    traj["events"] = info["events"]
    traj["plant"] = info["plant"]
    cfgd = dict(info["cfg"])
    cfgd["port_center"] = tuple(cfgd["port_center"])
    return traj, GameConfig(**cfgd), info.get("meta", {})
