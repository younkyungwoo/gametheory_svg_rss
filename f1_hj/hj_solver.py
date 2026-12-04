"""Grid HJI reach-avoid solver for the planar Strike-vs-Guard game (T0 single integrators).

State x = (xS, yS, xG1, yG1, ..., xGk, yGk), k in {1, 2}; one Striker (minimizer), k Guards
(maximizers). Dynamics p_dot = u, |u_S| <= vS, |u_Gi| <= vG.

Reach-avoid value (Striker perspective, Fisac et al. 2015):
    V(x) = inf_Striker sup_Guards min_tau max{ l(xi(tau)), max_{s<=tau} g(xi(s)) }
Striker wins iff V(x) <= 0.

  l(x) = min( |pS| - r_port,                            # Striker inside the port
              |pG1 - pG2| - dc,                         # (k=2) Guard-Guard interdiction: both Guards
                                                        #   are removed, the lone Striker then wins
              guard-out-of-arena term,                  # see note (A)
              guard-inside-port term )                  # only if guards_in_port=False, see note (B)
  g(x) = max( dc - min_i |pS - pGi|,                    # Striker interdicted (1-for-1)
              max(|xS|, |yS|) - half_arena )            # Striker outside the arena = loss

(A) Guard leaving the arena removes that Guard. Removing a Guard can only help the Striker, so a
    Guard never exits voluntarily; we encode "Guard outside arena => Striker win" in l. The grid
    covers exactly the arena, so this term is never active at grid nodes; the arena wall is
    enforced for the Guards by a state-constraint (edge-replicate / Neumann) boundary condition,
    under which a Guard gains nothing by pushing outward.
(B) If Guards may not enter the port, a Guard inside the port is a rule violation; encoded as
    Striker win.

(C) Positive rescaling of l or g leaves the zero sublevel set of V (the winning region) unchanged.
    With g = dc - |pS-pG| the value inside the Guard-win region is at most dc = 0.25 m, i.e. about
    one grid cell, and Lax-Friedrichs dissipation erodes it. We therefore use
    g = g_scale * (dc - min_i |pS - pGi|) (default g_scale = 16, so max g = 4 m) so that Guard-win
    values are O(1) and robust to grid diffusion. V is then a "margin" in mixed units: metres of port
    depth on the Striker side, g_scale-weighted interdiction depth on the Guard side.

Numerics: first-order monotone scheme, forward Euler in (backward) time,
    V <- max(g, min(l, V + dt * Hnum))
with H(p) = -vS |p_S| + vG sum_i |p_Gi|. Default Hnum = Godunov upwind flux (exact for the
separable norm Hamiltonian, little numerical dissipation); scheme="lf" uses Lax-Friedrichs
H(avg grad) + sum_d alpha_d (p+_d - p-_d)/2 (alpha_d = vS / vG), which on coarse grids diffuses the
thin interdiction set and inflates the Guards' capture radius.
Iterated to convergence (no time limit). The update is chunked along axis 0 (one xS-slice at a
time, Jacobi, single in-place buffer) so the 6-D grid fits on the GPU.

(D) Margin options (added for n1_gap/, default off; with the defaults dv = ddc = 0 the solver performs the
    identical floating-point operations and reproduces the published grids bit-for-bit):
      dv  : Guard speed margin. The Hamiltonian (and the LF dissipation coefficient) use vG - dv.
      ddc : capture-radius margin. The Striker-Guard avoid term uses dc - ddc; the Guard-Guard collision
            term in l keeps the true dc.
      dc_gg : Guard-Guard exclusion radius in l (k = 2). Default None = dc. Setting it to the team-CBF
            separation (GameConfig.cbf_d_safe = 0.55 m) gives the value of the game the deployed stack
            actually plays: the within-team CBF never lets the Guards come closer than that, so a Guard
            strategy that needs them closer is not available (state constraint on the maximizer, encoded
            as a Striker win, like the Guard-Guard collision itself).
    These model a Guard that cannot realize single-integrator manoeuvres exactly (velocity lag,
    acceleration limit): a slower effective Guard, or one that must come closer than d_c on the T0 model
    to be sure of the interdiction on the real plant.
    solve(..., query=X) additionally returns the multilinear interpolant of V at the points X (B, nd)
    in info["query_values"] (evaluated on the device), and return_array=False skips the host copy of
    the full grid (used by n1_gap/margin_scan.py for the 19 GB 6-D grid).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, asdict

import numpy as np


@dataclass
class HJConfig:
    k_guards: int = 1
    N: int = 101
    half_arena: float = 5.0
    r_port: float = 1.0
    vS: float = 6.0
    vG: float = 5.0
    dc: float = 0.25
    guards_in_port: bool = True
    cfl: float = 0.8
    tol: float = 1e-4          # stop when max|dV| per unit time < tol * (something), see solve()
    max_time: float = 12.0     # safety cap on backward horizon [s]
    check_every: int = 20
    g_scale: float = 16.0      # positive rescaling of the avoid function (see note C)
    scheme: str = "godunov"    # "godunov" (upwind, low dissipation) or "lf" (Lax-Friedrichs)
    dv: float = 0.0            # Guard speed margin: effective Guard speed vG - dv (see note D)
    ddc: float = 0.0           # capture-radius margin: Striker-Guard avoid term uses dc - ddc (note D)
    dc_gg: float | None = None # Guard-Guard exclusion radius in l (None = dc), e.g. the team-CBF distance (note D)

    @property
    def ndim(self):
        return 2 * (self.k_guards + 1)

    @property
    def dx(self):
        return 2 * self.half_arena / (self.N - 1)


def _interp_nd(V, x, lo, dx, N):
    """Multilinear interpolant of the full grid V (shape (N,)*nd, on the device) at x (B, nd); same
    clamping as hj_value.HJValue.interp."""
    import jax.numpy as jnp
    nd = V.ndim
    s = jnp.clip((x - lo) / dx, 0.0, N - 1 - 1e-4)
    i0 = jnp.floor(s).astype(jnp.int32)
    f = s - i0
    out = jnp.zeros(x.shape[0], jnp.float32)
    for c in np.array(np.meshgrid(*[[0, 1]] * nd, indexing="ij")).reshape(nd, -1).T:
        w = jnp.ones(x.shape[0], jnp.float32)
        for d in range(nd):
            w = w * (f[:, d] if c[d] else (1.0 - f[:, d]))
        out = out + w * V[tuple(i0[:, d] + int(c[d]) for d in range(nd))].astype(jnp.float32)
    return out


def solve(cfg: HJConfig, out_path: str | None = None, verbose=True, query=None, return_array=True,
          out_dtype="float32"):
    import jax
    import jax.numpy as jnp
    from jax import lax

    jax.config.update("jax_enable_x64", False)
    N, nd, dx = cfg.N, cfg.ndim, cfg.dx
    xs = jnp.linspace(-cfg.half_arena, cfg.half_arena, N, dtype=jnp.float32)
    vG = cfg.vG - cfg.dv if cfg.dv else cfg.vG          # effective Guard speed (note D)
    dc_cap = cfg.dc - cfg.ddc if cfg.ddc else cfg.dc     # effective Striker-Guard capture radius (note D)
    alpha = np.array([cfg.vS, cfg.vS] + [vG, vG] * cfg.k_guards, dtype=np.float32)
    dt = cfg.cfl / float(np.sum(alpha / dx))
    BIG = 1e3

    def coords_slab(i0):
        """Broadcastable coordinate arrays for the slab with axis-0 index i0 (shape (1,N,...,N))."""
        cs = []
        for d in range(nd):
            shape = [1] * nd
            if d == 0:
                c = xs[i0].reshape([1] * nd)
            else:
                shape[d] = N
                c = xs.reshape(shape)
            cs.append(c)
        return cs

    def lg_slab(i0):
        c = coords_slab(i0)
        xS, yS = c[0], c[1]
        rS = jnp.sqrt(xS ** 2 + yS ** 2)
        l = rS - cfg.r_port
        gmin = None
        for i in range(cfg.k_guards):
            xG, yG = c[2 + 2 * i], c[3 + 2 * i]
            dSG = jnp.sqrt((xS - xG) ** 2 + (yS - yG) ** 2)
            gmin = dSG if gmin is None else jnp.minimum(gmin, dSG)
            out_G = jnp.maximum(jnp.abs(xG), jnp.abs(yG)) - cfg.half_arena
            l = jnp.minimum(l, jnp.where(out_G > 0, -out_G, BIG))
            if not cfg.guards_in_port:
                rG = jnp.sqrt(xG ** 2 + yG ** 2)
                l = jnp.minimum(l, jnp.where(rG < cfg.r_port, rG - cfg.r_port, BIG))
        if cfg.k_guards == 2:
            dGG = jnp.sqrt((c[2] - c[4]) ** 2 + (c[3] - c[5]) ** 2)
            l = jnp.minimum(l, dGG - (cfg.dc if cfg.dc_gg is None else cfg.dc_gg))
        g = jnp.maximum(cfg.g_scale * (dc_cap - gmin),
                        jnp.maximum(jnp.abs(xS), jnp.abs(yS)) - cfg.half_arena)
        full = (1,) + (N,) * (nd - 1)
        return jnp.broadcast_to(l, full), jnp.broadcast_to(g, full)

    def diffs(A, axis):
        """Backward/forward differences along axis with edge-replicate ghosts (state constraint)."""
        n = A.shape[axis]
        first = lax.slice_in_dim(A, 0, 1, axis=axis)
        last = lax.slice_in_dim(A, n - 1, n, axis=axis)
        Am = jnp.concatenate([first, lax.slice_in_dim(A, 0, n - 1, axis=axis)], axis=axis)
        Ap = jnp.concatenate([lax.slice_in_dim(A, 1, n, axis=axis), last], axis=axis)
        return (A - Am) / dx, (Ap - A) / dx

    def slab_update(core, lo, hi, i0):
        """New values for the axis-0 slice i0 from the OLD slices i0-1 (lo), i0 (core), i0+1 (hi)."""
        lo = jnp.where(i0 == 0, core, lo)          # edge-replicate ghost
        hi = jnp.where(i0 == N - 1, core, hi)
        pm0 = (core - lo) / dx
        pp0 = (hi - core) / dx
        PM, PP = [pm0], [pp0]
        for d in range(1, nd):
            pm, pp = diffs(core, d)
            PM.append(pm)
            PP.append(pp)
        if cfg.scheme == "lf":
            avg = [0.5 * (a + b) for a, b in zip(PM, PP)]
            diss = sum(float(alpha[d]) * 0.5 * (PP[d] - PM[d]) for d in range(nd))
            H = -cfg.vS * jnp.sqrt(avg[0] ** 2 + avg[1] ** 2)
            for i in range(cfg.k_guards):
                H = H + vG * jnp.sqrt(avg[2 + 2 * i] ** 2 + avg[3 + 2 * i] ** 2)
            rate = H + diss
        else:
            # Godunov upwind for the separable Hamiltonian. In forward (time-to-go) form
            #   dV/dtau + vS |grad_S V| - vG sum_i |grad_Gi V| = 0,
            # the Striker block is "F>0" (information flows along +grad: upwind
            # max(max(D-,0)^2, min(D+,0)^2)) and each Guard block is "F<0"
            # (max(min(D-,0)^2, max(D+,0)^2)) - Osher-Sethian / Godunov eikonal fluxes.
            def up_pos(d):
                return jnp.maximum(jnp.maximum(PM[d], 0.0) ** 2, jnp.minimum(PP[d], 0.0) ** 2)

            def up_neg(d):
                return jnp.maximum(jnp.minimum(PM[d], 0.0) ** 2, jnp.maximum(PP[d], 0.0) ** 2)
            rate = -cfg.vS * jnp.sqrt(up_pos(0) + up_pos(1))
            for i in range(cfg.k_guards):
                rate = rate + vG * jnp.sqrt(up_neg(2 + 2 * i) + up_neg(3 + 2 * i))
        l, g = lg_slab(i0)
        Vn = jnp.maximum(g, jnp.minimum(l, core + dt * rate))
        return Vn, jnp.max(jnp.abs(Vn - core))

    @jax.jit
    def init_V():
        def body(i, V):
            l, g = lg_slab(i)
            return lax.dynamic_update_slice_in_dim(V, jnp.maximum(l, g), i, axis=0)
        return lax.fori_loop(0, N, body, jnp.zeros((N,) * nd, jnp.float32))

    def iterate(V):
        """One Jacobi step done in place with a single full buffer: the old copy of slice i-1 is
        carried along, so every slice is updated from old values only."""
        def body(i, carry):
            V, prev_old, m = carry
            core = lax.dynamic_slice_in_dim(V, i, 1, axis=0)
            hi = lax.dynamic_slice_in_dim(V, jnp.minimum(i + 1, N - 1), 1, axis=0)
            Vn, dm = slab_update(core, prev_old, hi, i)
            V = lax.dynamic_update_slice_in_dim(V, Vn, i, axis=0)
            return V, core, jnp.maximum(m, dm)
        first = lax.dynamic_slice_in_dim(V, 0, 1, axis=0)
        V, _, m = lax.fori_loop(0, N, body, (V, first, jnp.float32(0.0)))
        return V, m

    iterate_d = jax.jit(iterate, donate_argnums=(0,))

    t0 = time.time()
    V = init_V()
    n_it, t_sim, hist = 0, 0.0, []
    max_it = int(cfg.max_time / dt)
    while n_it < max_it:
        V, dm = iterate_d(V)
        n_it += 1
        t_sim += dt
        if n_it % cfg.check_every == 0:
            dmf = float(dm)
            rate = dmf / dt
            hist.append((t_sim, rate))
            if verbose:
                print(f"[hj k={cfg.k_guards} N={N}] it={n_it} t={t_sim:.3f}s  max|dV|/dt={rate:.3e}  "
                      f"wall={time.time()-t0:.1f}s", flush=True)
            if rate < cfg.tol:
                break
    V.block_until_ready()
    wall = time.time() - t0
    info = dict(cfg=asdict(cfg), dt=dt, iterations=n_it, horizon=t_sim, wall_s=wall,
                final_rate=hist[-1][1] if hist else None, ndim=nd, dx=dx,
                axes=["xS", "yS"] + sum([[f"xG{i+1}", f"yG{i+1}"] for i in range(cfg.k_guards)], []),
                lo=-cfg.half_arena, hi=cfg.half_arena)
    if query is not None:
        q = jnp.asarray(np.asarray(query, np.float32))
        info["query_values"] = np.concatenate(
            [np.asarray(_interp_nd(V, q[i:i + 8192], -cfg.half_arena, dx, N)) for i in range(0, len(q), 8192)])
    if out_dtype != "float32":
        # write a reduced-precision .npy slice by slice from the device (no full host copy of the grid)
        assert out_path and out_path.endswith(".npy") and not return_array
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        mm = np.lib.format.open_memmap(out_path, mode="w+", dtype=out_dtype, shape=V.shape)
        for i in range(N):
            mm[i] = np.asarray(V[i].astype(out_dtype))
        mm.flush()
        del mm
        with open(os.path.splitext(out_path)[0] + "_grid.json", "w") as f:
            json.dump({k: v for k, v in info.items() if k != "query_values"}, f, indent=2)
        return None, info
    if not return_array:
        if out_path:
            raise ValueError("return_array=False cannot be combined with out_path (unless out_dtype != float32)")
        del V
        return None, info
    Vnp = np.asarray(V)
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        if out_path.endswith(".npz"):
            np.savez_compressed(out_path, V=Vnp, info=json.dumps(info))
        else:
            np.save(out_path, Vnp)
        with open(os.path.splitext(out_path)[0] + "_grid.json", "w") as f:
            json.dump({k: v for k, v in info.items() if k != "query_values"}, f, indent=2)
    return Vnp, info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--N", type=int, default=101)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--max_time", type=float, default=12.0)
    ap.add_argument("--no_guards_in_port", action="store_true")
    ap.add_argument("--g_scale", type=float, default=16.0)
    ap.add_argument("--scheme", type=str, default="godunov")
    ap.add_argument("--dv", type=float, default=0.0, help="Guard speed margin (effective vG - dv), note D")
    ap.add_argument("--ddc", type=float, default=0.0, help="capture-radius margin (effective dc - ddc), note D")
    ap.add_argument("--dc_gg", type=float, default=None, help="Guard-Guard exclusion radius (default dc), note D")
    ap.add_argument("--fp16", action="store_true", help="save the .npy grid in float16 (slice-wise from the GPU)")
    a = ap.parse_args()
    cfg = HJConfig(k_guards=a.k, N=a.N, tol=a.tol, max_time=a.max_time,
                   guards_in_port=not a.no_guards_in_port, g_scale=a.g_scale, scheme=a.scheme,
                   dv=a.dv, ddc=a.ddc, dc_gg=a.dc_gg)
    if a.fp16:
        V, info = solve(cfg, a.out, return_array=False, out_dtype="float16")
        print(json.dumps({k: v for k, v in info.items() if k != "cfg"}, indent=1))
        raise SystemExit
    V, info = solve(cfg, a.out)
    print(json.dumps({k: v for k, v in info.items() if k != "cfg"}, indent=1))
    print("frac V<=0:", float((V <= 0).mean()))
