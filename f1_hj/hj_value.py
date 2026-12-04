"""Load and query the F1 HJI reach-avoid value functions (planar Strike-vs-Guard, T0 dynamics).

FILES (in ~/svg_sim/f1_hj/out/)
  V_1v1.npz        np.savez_compressed with keys
                     V    : float32 array, shape (N,)*4, axes (xS, yS, xG, yG)
                     info : JSON string (same content as V_1v1_grid.json)
  V_2v1.npy        float32 array, shape (41,)*6, axes (xS, yS, xG1, yG1, xG2, yG2)  (19 GB; Godunov, g_scale 5)
  V_2v1_fp16.npy   same values in float16 (9.5 GB) - recommended copy; load with dtype="float16"
  (V_1v1.npz: N=151, Lax-Friedrichs, g_scale 16.  Check cfg.scheme / cfg.g_scale in the grid json.)
  V_*_grid.json    grid spec: {"lo": -5.0, "hi": 5.0, "cfg": {"N": N, "half_arena", "r_port", "vS",
                   "vG", "dc", "g_scale", "k_guards", ...}, "axes": [...], "dx", "dt", "horizon", ...}
  Every axis is the same uniform grid np.linspace(lo, hi, N) in metres, arena frame, port centred
  at the origin.

CONVENTION
  Striker minimizes V, Guards maximize; Striker wins iff V(x) <= 0. Positions only (T0 game:
  p_dot = u, |u_S| <= vS = 6, |u_G| <= vG = 5). V is a margin in mixed units: on the Striker-win side
  it is metres (bounded below by -r_port); on the Guard-win side the avoid term is scaled by
  g_scale (16 for V_1v1, 5 for V_2v1), so Guard-win values are O(1..4). Only the sign is unit-free.
  The two Guards are interchangeable: V(xS, G1, G2) = V(xS, G2, G1) up to grid error.

USAGE
  from hj_value import HJValue
  hv = HJValue.load("out/V_1v1.npz")               # or HJValue.load("out/V_2v1.npy", dtype="float16")
  v = hv.value(x)          # x: (B, nd) array -> (B,) values  (multilinear interpolation, clamped)
  v, g = hv.value_and_grad(x)   # g: (B, nd) central-difference gradient of the interpolant
  uS, uG = hv.hj_controls(x)    # gradient feedback T0 velocities: uS (B,2), uG (B,k,2)
  NOTE: gradient feedback chatters (14-20 % misclassification in F1). For "HJ-optimal play" use the
  one-step minimax lookahead rollout_t0.make_lookahead(hv, n_head, tau=0.05)(x, hv.V) instead
  (4.3 % / 7.1 % misclassification for 1v1 / 2v1).
All methods are jitted JAX functions (GPU if available) and accept numpy arrays.
Inside your own jitted code use hv.interp_fn(x, V) / hv.value_and_grad_fn(x, V) / hv.hj_controls_fn(x, V)
and pass V = hv.V as an argument of your jitted function (closing over it duplicates it on the GPU).
"""
from __future__ import annotations

import json
import os

import numpy as np


class HJValue:
    def __init__(self, V, info, dtype="float32"):
        import jax.numpy as jnp
        self.info = info
        cfg = info["cfg"]
        self.N = int(cfg["N"])
        self.nd = V.ndim
        self.k = (self.nd - 2) // 2
        self.lo = float(info["lo"])
        self.hi = float(info["hi"])
        self.dx = (self.hi - self.lo) / (self.N - 1)
        self.vS = float(cfg["vS"])
        self.vG = float(cfg["vG"])
        self.dc = float(cfg["dc"])
        self.r_port = float(cfg["r_port"])
        self.g_scale = float(cfg.get("g_scale", 1.0))
        h = self.nd // 2
        # 2-D view so that gather indices stay within int32 even for the ~2.6e9-cell 6-D grid
        # dtype="float16" halves GPU memory (the 2v1 grid is 19 GB in float32); values are O(1),
        # so fp16 (~1e-3 relative) is ample for signs, gradients and lookahead differences.
        self.V = jnp.asarray(np.asarray(V).reshape(self.N ** h, self.N ** (self.nd - h)).astype(dtype, copy=False))
        self._build()

    @classmethod
    def load(cls, path, dtype="float32"):
        if path.endswith(".npz"):
            z = np.load(path)
            V = z["V"]
            info = json.loads(str(z["info"]))
        else:
            V = np.load(path, mmap_mode="r")
            with open(os.path.splitext(path)[0] + "_grid.json") as f:
                info = json.load(f)
            if dtype != "float32":          # convert chunk-wise to avoid a second full fp32 copy
                out = np.empty(V.shape, dtype=dtype)
                for i in range(V.shape[0]):
                    out[i] = V[i]
                V = out
            else:
                V = np.ascontiguousarray(V)
        return cls(V, info, dtype=dtype)

    def _build(self):
        import jax
        import jax.numpy as jnp

        N, nd, lo, dx = self.N, self.nd, self.lo, self.dx
        h = nd // 2
        strides = np.array([N ** (h - 1 - d) for d in range(h)] + [N ** (nd - 1 - d) for d in range(h, nd)],
                           dtype=np.int64)
        corners = np.array(np.meshgrid(*[[0, 1]] * nd, indexing="ij")).reshape(nd, -1).T  # (2^nd, nd)

        # NOTE: the value table is always passed as an argument (never closed over), otherwise XLA
        # embeds it as a constant and duplicates ~10 GB on the GPU.
        def interp(x, Vflat):
            s = (x - lo) / dx
            s = jnp.clip(s, 0.0, N - 1 - 1e-4)
            i0 = jnp.floor(s).astype(jnp.int32)
            f = s - i0
            out = jnp.zeros(x.shape[0], jnp.float32)
            for c in corners:
                ia = jnp.zeros(x.shape[0], jnp.int32)
                ib = jnp.zeros(x.shape[0], jnp.int32)
                w = jnp.ones(x.shape[0], jnp.float32)
                for d in range(nd):
                    term = (i0[:, d] + int(c[d])) * int(strides[d])
                    if d < h:
                        ia = ia + term
                    else:
                        ib = ib + term
                    w = w * (f[:, d] if c[d] else (1.0 - f[:, d]))
                out = out + w * Vflat[ia, ib].astype(jnp.float32)
            return out

        def value_and_grad(x, Vflat):
            x = x.astype(jnp.float32)
            v = interp(x, Vflat)
            h = dx
            grads = []
            for d in range(nd):
                e = jnp.zeros(nd, jnp.float32).at[d].set(h)
                grads.append((interp(x + e, Vflat) - interp(x - e, Vflat)) / (2 * h))
            return v, jnp.stack(grads, axis=-1)

        def hj_controls(x, Vflat):
            _, g = value_and_grad(x, Vflat)
            gS = g[:, 0:2]
            uS = -self.vS * gS / (jnp.linalg.norm(gS, axis=-1, keepdims=True) + 1e-9)
            gG = g[:, 2:].reshape(x.shape[0], self.k, 2)
            uG = self.vG * gG / (jnp.linalg.norm(gG, axis=-1, keepdims=True) + 1e-9)
            return uS, uG

        self._interp = jax.jit(interp)
        self._vg = jax.jit(value_and_grad)
        self._ctrl = jax.jit(hj_controls)
        # un-jitted versions for use inside other jitted code; signature f(x, V) - pass hv.V as an
        # ARGUMENT of the outer jitted function (see rollout_t0.make_rollout)
        self.interp_fn = interp
        self.value_and_grad_fn = value_and_grad
        self.hj_controls_fn = hj_controls

    def value(self, x):
        import jax.numpy as jnp
        return self._interp(jnp.asarray(x, jnp.float32), self.V)

    def value_and_grad(self, x):
        import jax.numpy as jnp
        return self._vg(jnp.asarray(x, jnp.float32), self.V)

    def hj_controls(self, x):
        import jax.numpy as jnp
        return self._ctrl(jnp.asarray(x, jnp.float32), self.V)
