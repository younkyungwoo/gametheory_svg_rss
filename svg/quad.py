"""Full-quadrotor MuJoCo simulator (T2 plant) driven by P0 velocity commands.

Layering (matches the architecture in the abstract, Fig. 2):
  strategy layer (50 Hz)  -> velocity command v_cmd  (single-integrator / P0 model)
  team CBF filter         -> safe v_cmd
  QuadController (500 Hz) -> velocity loop -> desired thrust vector -> geometric
                             attitude control (SO(3)) -> motor mixer -> 4 rotor thrusts
  MuJoCo rigid-body dynamics (RK4, 2 ms)
  referee (every physics step): interdiction / boundary / arrival

API (same as svg.kin.KinSim, batch dimension E = 1):
    sim = QuadSim(cfg)                 # cfg.n_s Strikers, cfg.n_g Guards
    obs = sim.reset(pos0)              # pos0: (N,3) or (1,N,3)
    obs = sim.step(v_cmd)              # v_cmd: (1,N,3) world-frame velocity commands
    obs keys: pos, vel (1,N,3); alive, arrived (1,N) bool; t (float)
"""
from __future__ import annotations

import numpy as np
import mujoco

from .config import GameConfig
from .model import build_xml, QUAD
from .referee import referee_check, Counters


def quat_to_mat(q):
    """q: (..., 4) MuJoCo (w, x, y, z) -> (..., 3, 3)."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z); R[..., 0, 1] = 2 * (x * y - z * w); R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w); R[..., 1, 1] = 1 - 2 * (x * x + z * z); R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w); R[..., 2, 1] = 2 * (y * z + x * w); R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


class QuadController:
    """Vectorized cascaded controller: velocity -> thrust vector -> SO(3) attitude -> motors."""

    def __init__(self, amax: np.ndarray, kv: float = 6.0, kp_z: float = 6.0, kd_z: float = 4.0):
        self.m = QUAD["mass"]
        self.J = np.array(QUAD["inertia"])
        self.amax = amax
        self.kv, self.kp_z, self.kd_z = kv, kp_z, kd_z
        wn_rp, wn_y, zeta = 28.0, 10.0, 0.85
        self.KR = self.J * np.array([wn_rp ** 2, wn_rp ** 2, wn_y ** 2])
        self.Kw = self.J * 2 * zeta * np.array([wn_rp, wn_rp, wn_y])
        a, k = QUAD["arm"] / np.sqrt(2), QUAD["k_yaw"]
        # rows: T, tau_x = sum y f, tau_y = -sum x f, tau_z = sum s k f ; motors at (1,1),(-1,1),(-1,-1),(1,-1)*a
        mix = np.array([[1, 1, 1, 1],
                        [a, a, -a, -a],
                        [-a, a, a, -a],
                        [k, -k, k, -k]])
        self.mix_inv = np.linalg.inv(mix)

    def __call__(self, pos, vel, quat, omega, v_cmd, z_ref=None):
        a_des = self.kv * (v_cmd - vel)
        if z_ref is not None:
            a_des[:, 2] = self.kp_z * (z_ref - pos[:, 2]) - self.kd_z * vel[:, 2]
        ah = np.linalg.norm(a_des[:, :2], axis=1, keepdims=True)
        a_des[:, :2] *= np.minimum(1.0, self.amax[:, None] / np.maximum(ah, 1e-9))
        a_des[:, 2] = np.clip(a_des[:, 2], -8.0, 15.0)
        F = self.m * (a_des + np.array([0.0, 0.0, 9.81]))
        R = quat_to_mat(quat)
        b3 = R[:, :, 2]
        T = np.maximum(np.einsum("nk,nk->n", F, b3), 0.0)
        b3d = F / np.linalg.norm(F, axis=1, keepdims=True)
        b1c = np.array([1.0, 0.0, 0.0])
        b2d = np.cross(b3d, b1c)
        b2d /= np.linalg.norm(b2d, axis=1, keepdims=True)
        b1d = np.cross(b2d, b3d)
        Rd = np.stack([b1d, b2d, b3d], axis=-1)
        E = np.einsum("nji,njk->nik", Rd, R) - np.einsum("nji,njk->nik", R, Rd)
        eR = 0.5 * np.stack([E[:, 2, 1], E[:, 0, 2], E[:, 1, 0]], axis=1)
        tau = -self.KR * eR - self.Kw * omega + np.cross(omega, self.J * omega)
        f = np.einsum("ij,nj->ni", self.mix_inv, np.c_[T, tau])
        return np.clip(f, 0.0, QUAD["f_max"])


class QuadSim:
    def __init__(self, cfg: GameConfig, record: bool = False):
        self.cfg = cfg
        self.n_s, self.n_g = cfg.n_s, cfg.n_g
        self.N = self.n_s + self.n_g
        self.E = 1
        self.model = mujoco.MjModel.from_xml_string(build_xml(cfg))
        self.data = mujoco.MjData(self.model)
        self.ctrl = QuadController(cfg.amax_vec())
        self.n_sub = int(round(cfg.dt_ctrl / cfg.dt_phys))
        self.record = record

    # --- state access -------------------------------------------------
    def _qpos(self):
        return self.data.qpos.reshape(self.N, 7)

    def _qvel(self):
        return self.data.qvel.reshape(self.N, 6)

    def obs(self):
        qp, qv = self._qpos(), self._qvel()
        return dict(pos=qp[None, :, :3].copy(), vel=qv[None, :, :3].copy(),
                    quat=qp[None, :, 3:].copy(), alive=self.alive.copy(),
                    arrived=self.arrived.copy(), t=self.t)

    def reset(self, pos0, vel0=None):
        pos0 = np.asarray(pos0, float).reshape(self.N, 3)
        mujoco.mj_resetData(self.model, self.data)
        qp = self._qpos()
        qp[:, :3] = pos0
        qp[:, 3:] = [1, 0, 0, 0]
        if vel0 is not None:
            self._qvel()[:, :3] = np.asarray(vel0).reshape(self.N, 3)
        mujoco.mj_forward(self.model, self.data)
        self.alive = np.ones((1, self.N), bool)
        self.arrived = np.zeros((1, self.N), bool)
        self.t = 0.0
        self.counters = Counters(1)
        self.events = []
        self.hold = pos0.copy()           # hover setpoint for arrived drones
        self.frames = dict(t=[], pos=[], quat=[], alive=[], arrived=[], vcmd=[])
        self._log(np.zeros((self.N, 3)))
        return self.obs()

    def _log(self, v_cmd):
        if not self.record:
            return
        qp = self._qpos()
        self.frames["t"].append(self.t)
        self.frames["pos"].append(qp[:, :3].copy())
        self.frames["quat"].append(qp[:, 3:].copy())
        self.frames["alive"].append(self.alive[0].copy())
        self.frames["arrived"].append(self.arrived[0].copy())
        self.frames["vcmd"].append(np.asarray(v_cmd).reshape(self.N, 3).copy())

    def step(self, v_cmd):
        cfg = self.cfg
        v_cmd = np.asarray(v_cmd, float).reshape(self.N, 3).copy()
        z_ref = cfg.z_plane if cfg.planar else None
        for _ in range(self.n_sub):
            qp, qv = self._qpos(), self._qvel()
            active = self.alive[0] & ~self.arrived[0]
            vc = v_cmd.copy()
            arr = self.arrived[0]
            if arr.any():                         # arrived Strikers hover in place
                vc[arr] = 1.5 * (self.hold[arr] - qp[arr, :3])
            f = self.ctrl(qp[:, :3], qv[:, :3], qp[:, 3:], qv[:, 3:], vc, z_ref)
            f[~self.alive[0]] = 0.0               # removed drones: motors off, they fall
            self.data.ctrl[:] = f.reshape(-1)
            mujoco.mj_step(self.model, self.data)
            self.t += cfg.dt_phys
            pos = self._qpos()[None, :, :3]
            before = self.arrived[0].copy()
            self.alive, self.arrived = referee_check(pos, self.alive, self.arrived, cfg, self.n_s,
                                                     self.counters, self.t, self.events)
            newly = self.arrived[0] & ~before
            if newly.any():
                self.hold[newly] = pos[0, newly]
        self._log(v_cmd)
        return self.obs()

    def trajectory(self) -> dict:
        fr = {k: np.asarray(v) for k, v in self.frames.items()}
        fr["team"] = self.cfg.team_vec()
        fr["events"] = list(self.events)
        fr["plant"] = "quadrotor"
        return fr
