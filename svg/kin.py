"""Fast batched kinematic simulator (training tier) with the same API as QuadSim.

mode='t1' (default): velocity-tracking point mass that mimics the closed-loop
    quadrotor response:  v' = clip(kv (v_cmd - v), a_max),  |v| <= v_max.
mode='t0': pure single integrator, v = clip(v_cmd, v_max).
Control at cfg.dt_ctrl, integrated and refereed at n_sub substeps (4 ms).
Batched over E environments: pos0 (E, N, 3).
"""
from __future__ import annotations

import numpy as np

from .config import GameConfig
from .referee import referee_check, Counters


class KinSim:
    def __init__(self, cfg: GameConfig, E: int = 1, mode: str = "t1", kv: float = 5.5,
                 n_sub: int = 5, record_envs=()):
        self.cfg, self.E, self.mode, self.kv, self.n_sub = cfg, E, mode, kv, n_sub
        self.n_s, self.n_g = cfg.n_s, cfg.n_g
        self.N = self.n_s + self.n_g
        self.vmax = cfg.vmax_vec()[None, :, None]
        self.amax = cfg.amax_vec()[None, :, None]
        self.record_envs = list(record_envs)

    def obs(self):
        return dict(pos=self.pos.copy(), vel=self.vel.copy(), alive=self.alive.copy(),
                    arrived=self.arrived.copy(), t=self.t)

    def reset(self, pos0, vel0=None):
        pos0 = np.asarray(pos0, float).reshape(self.E, self.N, 3)
        self.pos = pos0.copy()
        self.vel = np.zeros_like(self.pos) if vel0 is None else np.asarray(vel0, float).reshape(self.pos.shape).copy()
        self.alive = np.ones((self.E, self.N), bool)
        self.arrived = np.zeros((self.E, self.N), bool)
        self.t = 0.0
        self.counters = Counters(self.E)
        self.events = [] if self.record_envs else None
        self.frames = {e: dict(t=[], pos=[], alive=[], arrived=[], vcmd=[]) for e in self.record_envs}
        self._log(np.zeros_like(self.pos))
        return self.obs()

    def _log(self, v_cmd):
        for e in self.record_envs:
            fr = self.frames[e]
            fr["t"].append(self.t); fr["pos"].append(self.pos[e].copy())
            fr["alive"].append(self.alive[e].copy()); fr["arrived"].append(self.arrived[e].copy())
            fr["vcmd"].append(np.asarray(v_cmd)[e].copy())

    def step(self, v_cmd):
        cfg = self.cfg
        v_cmd = np.asarray(v_cmd, float).reshape(self.pos.shape)
        dt = cfg.dt_ctrl / self.n_sub
        nrm = np.linalg.norm(v_cmd, axis=-1, keepdims=True)
        v_cmd = v_cmd * np.minimum(1.0, self.vmax / np.maximum(nrm, 1e-9))
        if cfg.planar:
            v_cmd[..., 2] = 0.0
        for _ in range(self.n_sub):
            active = (self.alive & ~self.arrived)[..., None]
            if self.mode == "t0":
                v = v_cmd
            else:
                a = self.kv * (v_cmd - self.vel)
                an = np.linalg.norm(a, axis=-1, keepdims=True)
                a = a * np.minimum(1.0, self.amax / np.maximum(an, 1e-9))
                v = self.vel + a * dt
                vn = np.linalg.norm(v, axis=-1, keepdims=True)
                v = v * np.minimum(1.0, self.vmax / np.maximum(vn, 1e-9))
            self.vel = np.where(active, v, 0.0)
            self.pos = self.pos + self.vel * dt
            self.t += dt
            self.alive, self.arrived = referee_check(self.pos, self.alive, self.arrived, cfg, self.n_s,
                                                     self.counters, self.t, self.events)
        self._log(v_cmd)
        return self.obs()

    def trajectory(self, e: int) -> dict:
        fr = {k: np.asarray(v) for k, v in self.frames[e].items()}
        fr["team"] = self.cfg.team_vec()
        fr["events"] = [ev for ev in (self.events or []) if ev["env"] == e]
        fr["plant"] = f"kinematic-{self.mode}"
        return fr
