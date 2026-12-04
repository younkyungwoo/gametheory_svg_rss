"""Altitude-priority variant of the MuJoCo quadrotor plant (copy-and-modify of svg/quad.py; svg/ is untouched).

Two changes to the low-level controller, applied to EVERY drone (both teams):
  1. stiffer altitude loop: kp_z 6 -> 25, kd_z 4 -> 10 (s^-2, s^-1; natural frequency 5 rad/s, zeta 1);
  2. tilt-compensated collective thrust: T = F_z / b3_z (the vertical thrust component equals the
     demanded one while the attitude is still rotating) instead of T = F . b3, which loses lift whenever
     the body is tilted beyond the commanded thrust direction (e.g. when un-tilting after a hard turn).
Optional per-drone altitude references (QuadSimAlt.z_ref_override = {drone index: z}) let a strategy
layer make an engaged Guard track the Striker's altitude (used with Guidance.z_match).
The velocity loop (kv 6, |a_xy| <= 20 m/s^2) and the attitude loop are unchanged.
"""
from __future__ import annotations

import numpy as np
import mujoco

from svg.quad import QuadController, QuadSim, quat_to_mat
from svg.model import QUAD
from svg.referee import referee_check


class QuadControllerAlt(QuadController):
    def __init__(self, amax, kv=6.0, kp_z=25.0, kd_z=10.0, tilt_comp=True):
        super().__init__(amax, kv=kv, kp_z=kp_z, kd_z=kd_z)
        self.tilt_comp = tilt_comp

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
        if self.tilt_comp:
            T = F[:, 2] / np.maximum(b3[:, 2], 0.3)
        else:
            T = np.einsum("nk,nk->n", F, b3)
        T = np.clip(T, 0.0, 4 * QUAD["f_max"])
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


class QuadSimAlt(QuadSim):
    def __init__(self, cfg, record=False, kp_z=25.0, kd_z=10.0, tilt_comp=True, alt_ctrl=True):
        super().__init__(cfg, record=record)
        if alt_ctrl:
            self.ctrl = QuadControllerAlt(cfg.amax_vec(), kp_z=kp_z, kd_z=kd_z, tilt_comp=tilt_comp)
        self.z_ref_override = {}

    def step(self, v_cmd):
        """Same as svg.quad.QuadSim.step, with per-drone altitude references."""
        cfg = self.cfg
        v_cmd = np.asarray(v_cmd, float).reshape(self.N, 3).copy()
        if cfg.planar:
            z_ref = np.full(self.N, cfg.z_plane)
            for i, z in self.z_ref_override.items():
                z_ref[i] = z
        else:
            z_ref = None
        for _ in range(self.n_sub):
            qp, qv = self._qpos(), self._qvel()
            vc = v_cmd.copy()
            arr = self.arrived[0]
            if arr.any():
                vc[arr] = 1.5 * (self.hold[arr] - qp[arr, :3])
            f = self.ctrl(qp[:, :3], qv[:, :3], qp[:, 3:], qv[:, 3:], vc, z_ref)
            f[~self.alive[0]] = 0.0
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


class QuadSimZOnly(QuadSimAlt):
    """Original controller, only the per-drone altitude references (for Guidance.z_match alone)."""
    def __init__(self, cfg, record=False):
        super().__init__(cfg, record=record, alt_ctrl=False)
