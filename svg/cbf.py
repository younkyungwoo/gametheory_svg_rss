"""Within-team CBF safety filter (cooperative, P0 / single-integrator level).

Per the rules, only teammate, wall/floor/ceiling (and optionally port, for
Guards when guards_in_port=False) constraints are enforced. There is NO CBF
between teams: avoiding or ramming opponents is left to the strategy layer
(Table I of the abstract with every opponent edge treated as "engaged").

For agent i and teammate j (cooperative reciprocal split, as in Wang/Ames/
Egerstedt and the GCBF cooperative assumption that teammates run the same
filter):
    h_ij = |p_i - p_j|^2 - D^2,   2 (p_i - p_j) . v_i >= -(alpha/2) h_ij
Walls: h = (b - margin) - x  =>  v_x <= alpha * h   (and similarly for the rest)
Speed: |v_i| <= v_max.
The QP  min |v - v_nom|^2  s.t. the above is solved exactly (to tolerance) by
Dykstra's alternating projection, batched over envs and agents.

Braking-distance wall constraint (cfg.cbf_brake, default False = the original filter above).
The first-order wall CBF lets a drone approach a bound at v = alpha d, which needs a deceleration
alpha * v (24 m/s^2 at 6 m/s) and ignores the plant's tracking lag; the MuJoCo quadrotor cannot
deliver that while maneuvering (20 m/s^2 horizontal cap, +15/-8 m/s^2 vertical caps, shared
thrust), so it overshot the margin and left the arena. With cbf_brake=True the same halfspace per
wall/floor/ceiling normal uses the class-K function
    gamma(d) = min(alpha d, phi(d)),   phi(d) = sqrt(2 a d + (a tau)^2) - a tau     (brake_speed)
i.e. speed toward the bound <= gamma(distance to the margin plane). phi is the largest speed from
which the plant can stop with deceleration a after a lag tau (v tau + v^2/2a <= d), so this is the
velocity-command form of the braking (higher-order) barrier h_b = d - v tau - v^2/(2a) >= 0; along
the boundary profile the deceleration demanded never exceeds a. Parameters: cfg.cbf_brake_a,
cfg.cbf_brake_tau, and optionally cfg.cbf_brake_a_up / cfg.cbf_brake_tau_up for the ceiling alone
(see n2_brake/README.md for the values measured on svg/quad.py). It replaces the
bound of the existing wall halfspace (no extra constraints, so the QP cost is unchanged).
cfg.cbf_brake_team (needs cbf_brake) applies the same profile to the teammate barrier: closing speed
<= phi_rel(|p_i - p_j| - D) with relative deceleration 2a, split evenly between the pair (tested in
n2_brake: it raises the intervention rate and does not improve safety, so it is not recommended).
Limits: this is a velocity-command filter; it cannot help when the plant does not track the command.
Under strongly jittering commands (stochastic MAPPO policies) the svg/quad.py mixer clips rotor
thrusts at 0, which adds collective thrust, and the drone climbs even when commanded down. Those
ceiling exits remain with or without the brake (n2_brake/README.md).
"""
from __future__ import annotations

import numpy as np

from .config import GameConfig


def brake_speed(d, a: float, tau: float):
    """Largest speed toward a bound at distance d from which a plant that starts decelerating at a after
    a lag tau stops before the bound:  v tau + v^2/(2a) <= d  <=>  v <= sqrt(2 a d + (a tau)^2) - a tau.
    For d < 0 (already past the bound) it continues linearly with the slope at 0, phi(d) = d / tau
    (negative: move away at |d|/tau). Along v = phi(d) the deceleration needed is phi phi' < a."""
    d = np.asarray(d, float)
    at = a * tau
    return np.where(d >= 0.0, np.sqrt(2.0 * a * np.maximum(d, 0.0) + at * at) - at, d / tau)


def team_filter(v_nom, pos, active, cfg: GameConfig, vmax: float, is_guard: bool,
                iters: int = 25, return_info: bool = False, extra=None):
    """v_nom, pos: (E, n, 3); active: (E, n) bool. Returns filtered v (E, n, 3).

    extra: optional (A_x, b_x) with shapes (E, n, K', 3) and (E, n, K'): additional halfspace
    constraints a . v >= b solved in the same QP (e.g. robust opponent constraints)."""
    E, n, _ = v_nom.shape
    A, b = [], []  # constraints a . v >= b, each (E, n, 3) / (E, n)

    brake = bool(getattr(cfg, "cbf_brake", False))
    # teammates
    if n > 1:
        dp = pos[:, :, None, :] - pos[:, None, :, :]                      # (E,n,n,3)
        h = np.einsum("eijk,eijk->eij", dp, dp) - cfg.cbf_d_safe ** 2
        valid = active[:, :, None] & active[:, None, :] & ~np.eye(n, dtype=bool)[None]
        team_brake = brake and bool(getattr(cfg, "cbf_brake_team", False))
        if team_brake:
            # closing speed of the pair <= phi_rel(r - D) (both brake: relative decel 2a), split evenly:
            # n_ij . v_i >= -phi_rel/2  <=>  2 dp . v_i >= -r phi_rel   (same normal, tighter bound wins)
            r = np.sqrt(np.einsum("eijk,eijk->eij", dp, dp))
            phi_rel = brake_speed(r - cfg.cbf_d_safe, 2.0 * cfg.cbf_brake_a, cfg.cbf_brake_tau)
        for j_off in range(1, n):
            idx = (np.arange(n) + j_off) % n
            a = 2.0 * dp[:, np.arange(n), idx]                             # (E,n,3)
            hh = h[:, np.arange(n), idx]
            vv = valid[:, np.arange(n), idx]
            bb = -0.5 * cfg.cbf_alpha * hh
            if team_brake:
                bb = np.maximum(bb, -r[:, np.arange(n), idx] * phi_rel[:, np.arange(n), idx])
            A.append(np.where(vv[..., None], a, 0.0))
            b.append(np.where(vv, bb, -1e9))

    # walls (x, y, z) both sides
    h_ = cfg.half - cfg.cbf_wall_margin
    lo = np.array([-h_, -h_, cfg.cbf_wall_margin])
    hi = np.array([h_, h_, cfg.arena_h - cfg.cbf_wall_margin])
    dims = (0, 1) if cfg.planar else (0, 1, 2)
    for d in dims:
        e = np.zeros(3); e[d] = 1.0
        d_hi = hi[d] - pos[..., d]
        d_lo = pos[..., d] - lo[d]
        if brake:
            # class-K function gamma(d) = min(alpha d, phi(d)): speed toward the bound <= gamma(d)
            a_hi, t_hi = cfg.cbf_brake_a, cfg.cbf_brake_tau
            if d == 2:   # ceiling: optional separate (a, tau) (the plant decelerates a climb worst)
                a_up, t_up = getattr(cfg, "cbf_brake_a_up", None), getattr(cfg, "cbf_brake_tau_up", None)
                a_hi = a_hi if a_up is None else a_up
                t_hi = t_hi if t_up is None else t_up
            g_hi = np.minimum(cfg.cbf_alpha * d_hi, brake_speed(d_hi, a_hi, t_hi))
            g_lo = np.minimum(cfg.cbf_alpha * d_lo, brake_speed(d_lo, cfg.cbf_brake_a, cfg.cbf_brake_tau))
        else:
            g_hi = cfg.cbf_alpha * d_hi
            g_lo = cfg.cbf_alpha * d_lo
        # upper: -v_d >= -gamma(hi - x)
        A.append(np.broadcast_to(-e, (E, n, 3)))
        b.append(-g_hi)
        # lower: v_d >= -gamma(x - lo)
        A.append(np.broadcast_to(e, (E, n, 3)))
        b.append(-g_lo)

    # port keep-out for Guards if the rules forbid entering the port
    if is_guard and not cfg.guards_in_port:
        dc = pos - cfg.port()[None, None]
        hp = np.einsum("enk,enk->en", dc, dc) - (cfg.r_port + cfg.r_drone) ** 2
        A.append(2.0 * dc)
        b.append(-cfg.cbf_alpha * hp)

    if extra is not None:
        A_x, b_x = extra
        A += [np.asarray(A_x)[:, :, k] for k in range(np.shape(A_x)[2])]
        b += [np.asarray(b_x)[:, :, k] for k in range(np.shape(b_x)[2])]

    A = np.stack(A, 2)                       # (E,n,K,3)
    b = np.stack(b, 2)                       # (E,n,K)
    if cfg.planar:
        A = A.copy(); A[..., 2] = 0.0
    an2 = np.einsum("enkd,enkd->enk", A, A) + 1e-12
    K = A.shape[2]

    v = v_nom.copy()
    if cfg.planar:
        v[..., 2] = 0.0
    # Dykstra over K halfspaces + speed ball
    y = np.zeros((E, n, K + 1, 3))
    for _ in range(iters):
        for k in range(K + 1):
            w = v + y[:, :, k]
            if k < K:
                viol = b[:, :, k] - np.einsum("end,end->en", A[:, :, k], w)
                step = np.maximum(viol, 0.0) / an2[:, :, k]
                p = w + step[..., None] * A[:, :, k]
            else:
                nrm = np.linalg.norm(w, axis=-1, keepdims=True)
                p = w * np.minimum(1.0, vmax / np.maximum(nrm, 1e-9))
            y[:, :, k] = w - p
            v = p
    v = np.where(active[..., None], v, 0.0)
    if return_info:
        return v, np.linalg.norm(v - v_nom, axis=-1)
    return v
