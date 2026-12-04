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
"""
from __future__ import annotations

import numpy as np

from .config import GameConfig


def team_filter(v_nom, pos, active, cfg: GameConfig, vmax: float, is_guard: bool,
                iters: int = 25, return_info: bool = False, extra=None):
    """v_nom, pos: (E, n, 3); active: (E, n) bool. Returns filtered v (E, n, 3).

    extra: optional (A_x, b_x) with shapes (E, n, K', 3) and (E, n, K'): additional halfspace
    constraints a . v >= b solved in the same QP (e.g. robust opponent constraints)."""
    E, n, _ = v_nom.shape
    A, b = [], []  # constraints a . v >= b, each (E, n, 3) / (E, n)

    # teammates
    if n > 1:
        dp = pos[:, :, None, :] - pos[:, None, :, :]                      # (E,n,n,3)
        h = np.einsum("eijk,eijk->eij", dp, dp) - cfg.cbf_d_safe ** 2
        valid = active[:, :, None] & active[:, None, :] & ~np.eye(n, dtype=bool)[None]
        for j_off in range(1, n):
            idx = (np.arange(n) + j_off) % n
            a = 2.0 * dp[:, np.arange(n), idx]                             # (E,n,3)
            hh = h[:, np.arange(n), idx]
            vv = valid[:, np.arange(n), idx]
            A.append(np.where(vv[..., None], a, 0.0))
            b.append(np.where(vv, -0.5 * cfg.cbf_alpha * hh, -1e9))

    # walls (x, y, z) both sides
    h_ = cfg.half - cfg.cbf_wall_margin
    lo = np.array([-h_, -h_, cfg.cbf_wall_margin])
    hi = np.array([h_, h_, cfg.arena_h - cfg.cbf_wall_margin])
    dims = (0, 1) if cfg.planar else (0, 1, 2)
    for d in dims:
        e = np.zeros(3); e[d] = 1.0
        # upper: -v_d >= -alpha (hi - x)
        A.append(np.broadcast_to(-e, (E, n, 3)))
        b.append(-cfg.cbf_alpha * (hi[d] - pos[..., d]))
        # lower: v_d >= -alpha (x - lo)
        A.append(np.broadcast_to(e, (E, n, 3)))
        b.append(-cfg.cbf_alpha * (pos[..., d] - lo[d]))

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
