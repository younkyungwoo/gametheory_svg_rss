"""Diagnostic plant variants (ablations only; svg/quad.py is unchanged): the svg/quad.py cascaded
controller with (a) a thrust-preserving motor desaturation (DesatController) and (b) vertical-priority
thrust allocation + tilt limit + desaturation (VertPrioController, at the end of this file).

svg/quad.py clips each rotor command to [0, f_max] after the mixer. Under jittery velocity commands the
attitude loop asks for roll/pitch torques that need negative rotor thrust on some motors; clipping
those to 0 raises the collective thrust well above what the vertical loop asked for, and the drone
climbs even while it is commanded to descend (n2_brake/measure_brake.py part C). Here the torque part is
scaled by the largest s in [0, 1] that keeps every rotor in [0, f_max] (collective thrust has priority,
as in common flight stacks), so the delivered collective equals the commanded one.

Usage (monkeypatch a QuadSim instance):  sim.ctrl = DesatController(cfg.amax_vec())
"""
from __future__ import annotations

import numpy as np

from svg.quad import QuadController, quat_to_mat
from svg.model import QUAD


class DesatController(QuadController):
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
        fmax = QUAD["f_max"]
        T = np.minimum(T, 4 * fmax)
        fT = np.outer(T, self.mix_inv[:, 0])                           # (n, 4) collective share
        ft = np.einsum("ij,nj->ni", self.mix_inv[:, 1:], tau)         # (n, 4) torque share
        # largest s in [0,1] with 0 <= fT + s ft <= fmax on every rotor
        with np.errstate(divide="ignore", invalid="ignore"):
            s_lo = np.where(ft < 0, fT / np.maximum(-ft, 1e-12), np.inf)
            s_hi = np.where(ft > 0, (fmax - fT) / np.maximum(ft, 1e-12), np.inf)
        s = np.clip(np.minimum(s_lo, s_hi).min(1), 0.0, 1.0)
        f = fT + s[:, None] * ft
        return np.clip(f, 0.0, fmax)


class VertPrioController(QuadController):
    """Vertical-priority variant: (1) tilt limit, |a_h| <= (g + a_z) tan(tilt_max); (2) collective chosen so
    that the delivered vertical force equals the requested one at the CURRENT attitude,
    T = m (g + a_z) / max(b3_z, cos(tilt_max)) (instead of T = F . b3, which over- or under-shoots while
    the attitude lags); (3) torque desaturation as in DesatController."""

    tilt_max = np.deg2rad(60.0)

    def __call__(self, pos, vel, quat, omega, v_cmd, z_ref=None):
        g = 9.81
        a_des = self.kv * (v_cmd - vel)
        if z_ref is not None:
            a_des[:, 2] = self.kp_z * (z_ref - pos[:, 2]) - self.kd_z * vel[:, 2]
        a_des[:, 2] = np.clip(a_des[:, 2], -8.0, 15.0)
        ah = np.linalg.norm(a_des[:, :2], axis=1, keepdims=True)
        lim = np.minimum(self.amax[:, None], (g + a_des[:, 2:3]) * np.tan(self.tilt_max))
        a_des[:, :2] *= np.minimum(1.0, lim / np.maximum(ah, 1e-9))
        F = self.m * (a_des + np.array([0.0, 0.0, g]))
        R = quat_to_mat(quat)
        b3 = R[:, :, 2]
        T = F[:, 2] / np.maximum(b3[:, 2], np.cos(self.tilt_max))
        b3d = F / np.linalg.norm(F, axis=1, keepdims=True)
        b1c = np.array([1.0, 0.0, 0.0])
        b2d = np.cross(b3d, b1c)
        b2d /= np.linalg.norm(b2d, axis=1, keepdims=True)
        b1d = np.cross(b2d, b3d)
        Rd = np.stack([b1d, b2d, b3d], axis=-1)
        E = np.einsum("nji,njk->nik", Rd, R) - np.einsum("nji,njk->nik", R, Rd)
        eR = 0.5 * np.stack([E[:, 2, 1], E[:, 0, 2], E[:, 1, 0]], axis=1)
        tau = -self.KR * eR - self.Kw * omega + np.cross(omega, self.J * omega)
        fmax = QUAD["f_max"]
        T = np.clip(T, 0.0, 4 * fmax)
        fT = np.outer(T, self.mix_inv[:, 0])
        ft = np.einsum("ij,nj->ni", self.mix_inv[:, 1:], tau)
        with np.errstate(divide="ignore", invalid="ignore"):
            s_lo = np.where(ft < 0, fT / np.maximum(-ft, 1e-12), np.inf)
            s_hi = np.where(ft > 0, (fmax - fT) / np.maximum(ft, 1e-12), np.inf)
        s = np.clip(np.minimum(s_lo, s_hi).min(1), 0.0, 1.0)
        return np.clip(fT + s[:, None] * ft, 0.0, fmax)
