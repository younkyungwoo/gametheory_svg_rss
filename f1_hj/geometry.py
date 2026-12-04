"""Prop. 1 dominance geometry for the planar T0 game (vectorized JAX).

Omega_G(pS, pG) = { p : |p - pG| - dc <= rho |p - pS| }   (Cartesian oval for dc > 0)
A state is ARRIVES-FIRST if some point p* on the port boundary is reachable from pS by a straight
segment that avoids the union of all Guards' dominance regions (Prop. 1(i): then the Striker wins by
flying that segment at full speed). Sufficient, not necessary.
"""
from __future__ import annotations

import numpy as np


def make_geometry(r_port=1.0, rho=5.0 / 6.0, dc=0.25, n_targets=180, n_seg=120):
    import jax
    import jax.numpy as jnp

    th = jnp.linspace(0, 2 * jnp.pi, n_targets, endpoint=False)
    targets = r_port * jnp.stack([jnp.cos(th), jnp.sin(th)], -1)          # (M,2)
    s = jnp.linspace(0.0, 1.0, n_seg)                                       # (K,)

    def analyze(pS, pG):
        """pS (B,2), pG (B,k,2). Returns dict of boolean arrays (B,):
        arrives_first : exists a clear straight segment to a port boundary point
        target_free   : exists a port boundary point outside every Omega_Gi
        blocked_free  : target_free and not arrives_first ("behind the Guard" type blocks)
        """
        seg = pS[:, None, None, :] + s[None, None, :, None] * (targets[None, :, None, :] - pS[:, None, None, :])
        # seg: (B, M, K, 2)
        dS = jnp.linalg.norm(seg - pS[:, None, None, :], axis=-1)            # (B,M,K)
        inside_any = jnp.zeros(dS.shape, bool)
        tfree = jnp.ones((pS.shape[0], targets.shape[0]), bool)
        for i in range(pG.shape[1]):
            dG = jnp.linalg.norm(seg - pG[:, i, None, None, :], axis=-1)
            inside = dG - dc <= rho * dS
            inside_any = inside_any | inside
            tfree = tfree & (~inside[:, :, -1])
        clear = ~jnp.any(inside_any, axis=-1)                                 # (B,M)
        af = jnp.any(clear, axis=-1)
        tf = jnp.any(tfree, axis=-1)
        return dict(arrives_first=af, target_free=tf, blocked_free=tf & ~af,
                    clear_targets=clear)

    return jax.jit(analyze)


def omega_mask(P, pS, pG, rho=5.0 / 6.0, dc=0.25):
    """Boolean mask of plane points P (...,2) inside Omega_G(pS, pG) (numpy)."""
    return np.linalg.norm(P - pG, axis=-1) - dc <= rho * np.linalg.norm(P - pS, axis=-1)


def apollonius_disk(pS, pG, rho=5.0 / 6.0):
    """Closed form for dc = 0: centre (pG - rho^2 pS)/(1 - rho^2), radius rho|pG-pS|/(1-rho^2)."""
    pS, pG = np.asarray(pS, float), np.asarray(pG, float)
    c = (pG - rho ** 2 * pS) / (1 - rho ** 2)
    r = rho * np.linalg.norm(pG - pS) / (1 - rho ** 2)
    return c, r
