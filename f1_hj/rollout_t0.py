"""Vectorized T0 (single-integrator) rollouts of the planar 1v1 / 2v1 game with HJ-optimal feedback.

Rules: interdiction when two alive drones come within dc (continuous check: minimum distance along
the relative straight segment inside each step), both removed; Striker wins on entering the port;
Guards win on interdicting the Striker or at T_max. Arena walls are a hard constraint for both teams
(the safety layer's boundary constraint): commanded velocities are projected so no drone leaves.
If one Guard is lost in 2v1, play continues with the 1v1 value; with no Guard left the Striker flies
straight to the port.
"""
from __future__ import annotations

import numpy as np


def seg_min_dist(p, q, dp, dq):
    """Minimum distance between points moving p->p+dp and q->q+dq over one step (linear motion)."""
    import jax.numpy as jnp
    r0 = p - q
    dv = dp - dq
    tau = jnp.clip(-jnp.sum(r0 * dv, -1) / (jnp.sum(dv * dv, -1) + 1e-12), 0.0, 1.0)
    return jnp.linalg.norm(r0 + tau[..., None] * dv, axis=-1)


def project_wall(p, u, dt, half):
    """Clip velocity so p + u dt stays in the arena (hard boundary constraint)."""
    import jax.numpy as jnp
    pn = jnp.clip(p + u * dt, -half + 1e-3, half - 1e-3)
    return (pn - p) / dt


def make_lookahead(hv, n_head=16, tau=0.1, vS=6.0, vG=5.0, guard_rule="maxmin"):
    """One-step minimax lookahead over discretized headings (plus 'hold'):
    Q[b, i, j] = V(x + tau * (uS_i, uG_j)), uG_j ranges over joint Guard headings.
    Striker plays its security action argmin_i max_j Q; Guards play argmax_j min_i Q
    (each side assumes the other responds adversarially - the conservative, non-anticipative choice).
    Returns controls(x, V) -> (uS (B,2), uG (B,k,2)); pass V = hv.V (jit-compatible)."""
    import itertools
    import jax.numpy as jnp
    k = hv.k
    ang = np.linspace(0, 2 * np.pi, n_head, endpoint=False)
    H = np.concatenate([np.stack([np.cos(ang), np.sin(ang)], -1), np.zeros((1, 2))], 0)  # (nH+1,2)
    US = jnp.asarray(vS * H, jnp.float32)
    joint = np.array(list(itertools.product(range(len(H)), repeat=k)))                   # (nJ,k)
    UG = jnp.asarray(vG * H[joint], jnp.float32)                                           # (nJ,k,2)
    nS, nJ = US.shape[0], UG.shape[0]

    def controls(x, V):
        B = x.shape[0]
        dS = tau * US                                                    # (nS,2)
        dG = tau * UG.reshape(nJ, 2 * k)                                 # (nJ,2k)
        xp = (x[:, None, None, :] +
              jnp.concatenate([jnp.broadcast_to(dS[:, None, :], (nS, nJ, 2)),
                               jnp.broadcast_to(dG[None, :, :], (nS, nJ, 2 * k))], -1)[None])
        Q = hv.interp_fn(xp.reshape(-1, 2 + 2 * k), V).reshape(B, nS, nJ)
        iS = jnp.argmin(jnp.max(Q, axis=2), axis=1)
        if guard_rule == "respond":   # Guards best-respond to the Striker's (computable) security action
            jG = jnp.argmax(jnp.take_along_axis(Q, iS[:, None, None], axis=1)[:, 0], axis=1)
        else:
            jG = jnp.argmax(jnp.min(Q, axis=1), axis=1)
        return US[iS], UG[jG]

    return controls


def make_rollout(hv1, hv2=None, dt=0.01, T_max=20.0, half=5.0, r_port=1.0, dc=0.25,
                 vS=6.0, record_every=5, policy="grad", n_head=16, tau=0.1, tau2=None,
                 n_head2=None, guard_rule2="maxmin"):
    """hv1: HJValue 1v1; hv2: HJValue 2v1 or None (then 1v1 game). Returns jitted rollout(x0)->dict.
    policy: "grad" (u = -/+ v grad V / |grad V|) or "lookahead" (one-step minimax over headings)."""
    import jax
    import jax.numpy as jnp
    from jax import lax

    k = 1 if hv2 is None else 2
    n_steps = int(round(T_max / dt))
    if policy == "lookahead":
        la1 = make_lookahead(hv1, n_head=n_head, tau=tau, vS=vS, vG=hv1.vG)
        la2 = make_lookahead(hv2, n_head=(max(8, n_head * 3 // 8) if n_head2 is None else n_head2),
                             tau=tau if tau2 is None else tau2, vS=vS, vG=hv1.vG,
                             guard_rule=guard_rule2) if hv2 is not None else None
        ctrl1 = la1
        ctrl2 = la2
    else:
        ctrl1 = hv1.hj_controls_fn
        ctrl2 = hv2.hj_controls_fn if hv2 is not None else None

    def controls(pS, pG, aG, V1, V2):
        B = pS.shape[0]
        straight = -vS * pS / (jnp.linalg.norm(pS, axis=-1, keepdims=True) + 1e-9)
        if k == 1:
            uS, uG = ctrl1(jnp.concatenate([pS, pG[:, 0]], -1), V1)
            uS = jnp.where(aG[:, 0:1], uS, straight)
            return uS, uG
        uS2, uG2 = ctrl2(jnp.concatenate([pS, pG.reshape(B, 4)], -1), V2)
        # 1v1 fallbacks for each surviving Guard (gradient policy: cheap, and rarely needed)
        uSa, uGa = hv1.hj_controls_fn(jnp.concatenate([pS, pG[:, 0]], -1), V1)
        uSb, uGb = hv1.hj_controls_fn(jnp.concatenate([pS, pG[:, 1]], -1), V1)
        both = aG[:, 0] & aG[:, 1]
        only0 = aG[:, 0] & ~aG[:, 1]
        only1 = ~aG[:, 0] & aG[:, 1]
        uS = jnp.where(both[:, None], uS2, jnp.where(only0[:, None], uSa, jnp.where(only1[:, None], uSb, straight)))
        uG0 = jnp.where(both[:, None], uG2[:, 0], uGa[:, 0])
        uG1 = jnp.where(both[:, None], uG2[:, 1], uGb[:, 0])
        return uS, jnp.stack([uG0, uG1], 1)

    def step(carry, t, V1, V2):
        pS, pG, aS, aG, done, outcome, t_end = carry
        uS, uG = controls(pS, pG, aG, V1, V2)
        uS = project_wall(pS, uS, dt, half)
        uG = project_wall(pG, uG, dt, half)
        live = ~done
        uS = jnp.where((aS & live)[:, None], uS, 0.0)
        uG = jnp.where((aG & live[:, None])[..., None], uG, 0.0)
        dS, dG = uS * dt, uG * dt
        # interdictions (continuous check)
        hitSG = (seg_min_dist(pS[:, None], pG, dS[:, None], dG) <= dc) & aG & aS[:, None] & live[:, None]
        if k == 2:
            hitGG = (seg_min_dist(pG[:, 0], pG[:, 1], dG[:, 0], dG[:, 1]) <= dc) & aG[:, 0] & aG[:, 1] & live
        else:
            hitGG = jnp.zeros_like(live)
        # if a Striker is hit by several Guards in the same step, only the first one is consumed
        first_hit = hitSG & (jnp.cumsum(hitSG, axis=1) == 1)
        striker_hit = jnp.any(hitSG, axis=1)
        aG_new = aG & ~first_hit & ~(hitGG[:, None] & ~striker_hit[:, None])
        aS_new = aS & ~striker_hit
        pS_new, pG_new = pS + dS, pG + dG
        # arrival: segment enters port (check end point and closest approach to origin)
        tau = jnp.clip(-jnp.sum(pS * dS, -1) / (jnp.sum(dS * dS, -1) + 1e-12), 0, 1)
        arrived = (jnp.linalg.norm(pS + tau[:, None] * dS, axis=-1) <= r_port) & aS_new & live
        striker_lost = live & ~aS_new
        timeout = live & (t >= n_steps - 1)
        new_done = done | arrived | striker_lost | timeout
        outcome = jnp.where(live & arrived, 1, jnp.where(live & (striker_lost | timeout), -1, outcome))
        t_end = jnp.where(live & new_done, (t + 1) * dt, t_end)
        return (pS_new, pG_new, aS_new, aG_new, new_done, outcome, t_end), (pS_new, pG_new, aG_new)

    def rollout_inner(x0, V1, V2):
        B = x0.shape[0]
        pS = x0[:, 0:2]
        pG = x0[:, 2:].reshape(B, k, 2)
        carry = (pS, pG, jnp.ones(B, bool), jnp.ones((B, k), bool), jnp.zeros(B, bool),
                 jnp.zeros(B, jnp.int32), jnp.full(B, T_max))
        carry, traj = lax.scan(lambda c, t: step(c, t, V1, V2), carry, jnp.arange(n_steps))
        _, _, aS, aG, done, outcome, t_end = carry
        trS, trG, trA = traj
        return dict(outcome=outcome, t_end=t_end, aG=aG,
                    trajS=trS[::record_every], trajG=trG[::record_every], trajAG=trA[::record_every])

    inner = jax.jit(rollout_inner)
    V2 = hv2.V if hv2 is not None else jnp.zeros((1, 1), jnp.float32)
    return lambda x0: inner(x0, hv1.V, V2)


def sample_states(n, k, rng, half=5.0, r_port=1.0, dc=0.25, margin=0.0):
    """Uniform valid initial states: Striker outside port, all pairwise distances > dc + margin."""
    out = []
    while sum(len(o) for o in out) < n:
        x = rng.uniform(-half * 0.98, half * 0.98, size=(4 * n, 2 * (k + 1)))
        P = x.reshape(-1, k + 1, 2)
        ok = np.linalg.norm(P[:, 0], axis=-1) > r_port
        for i in range(k + 1):
            for j in range(i + 1, k + 1):
                ok &= np.linalg.norm(P[:, i] - P[:, j], axis=-1) > dc + margin
        out.append(x[ok])
    return np.concatenate(out)[:n].astype(np.float32)
