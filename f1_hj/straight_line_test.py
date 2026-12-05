"""Straight-line test of Prop. 1 on the analyze.py sample states.

For every state the geometry certifies ("arrives first"), the Striker flies the certified straight
segment at full speed to the nearest clear port point, and the Guards play the HJ one-step minimax
lookahead (same policy as analyze.py). Prop. 1 says the Striker must win.

A loss is classified as a "port-entry tie" when the interdiction happens in the same 0.01 s step in
which the Striker crosses into the port (the discrete-time rules give such ties to the Guard).

    python straight_line_test.py        # -> out/straight_line.json (needs out/samples_{1v1,2v1}.npz)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
sys.path.insert(0, HERE)

DT, T_STEPS, VS, VG, RHO, DC, RP = 0.01, 300, 6.0, 5.0, 5 / 6, 0.25, 1.0


def run(tag, k):
    import jax
    import jax.numpy as jnp
    from geometry import make_geometry
    from hj_value import HJValue
    from rollout_t0 import make_lookahead, seg_min_dist

    z = np.load(os.path.join(OUT, f"samples_{tag}.npz"))
    x0, v0, af = z["x0"], z["v0"], z["arrives_first"]
    sel = np.where(af)[0]
    B = len(sel)
    hv = (HJValue.load(os.path.join(OUT, "V_1v1.npz")) if k == 1
          else HJValue.load(os.path.join(OUT, "V_2v1_fp16.npy"), dtype="float16"))

    # certified target: the nearest port point with a clear straight segment (same geometry as analyze.py)
    geo = make_geometry(r_port=RP, rho=RHO, dc=DC)
    th = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    T = RP * np.stack([np.cos(th), np.sin(th)], -1)
    tgt = []
    for i in range(0, B, 250):
        b = sel[i:i + 250]
        cl = np.asarray(geo(jnp.asarray(x0[b, :2]), jnp.asarray(x0[b, 2:].reshape(-1, k, 2)))["clear_targets"])
        d = np.linalg.norm(T[None] - x0[b, None, :2], axis=-1)
        d[~cl] = np.inf
        tgt.append(T[d.argmin(1)])
    tgt = jnp.asarray(np.concatenate(tgt))

    la = make_lookahead(hv, n_head=32 if k == 1 else 12, tau=0.05, vS=VS, vG=VG)
    pS = jnp.asarray(x0[sel, :2])
    pG = jnp.asarray(x0[sel, 2:].reshape(B, k, 2))
    u = VS * (tgt - pS) / jnp.linalg.norm(tgt - pS, axis=-1, keepdims=True)

    @jax.jit
    def step(pS, pG, aG, alive, won, tie):
        live = alive & ~won
        _, uG = la(jnp.concatenate([pS, pG.reshape(B, 2 * k)], -1), hv.V)
        dG = jnp.where((aG & live[:, None])[..., None], uG, 0.0) * DT
        dS = jnp.where(live[:, None], u * DT, 0.0)
        hit = (seg_min_dist(pS[:, None], pG, dS[:, None], dG) <= DC) & aG & live[:, None]
        if k == 2:   # Guard-Guard contact removes both
            gg = (seg_min_dist(pG[:, 0], pG[:, 1], dG[:, 0], dG[:, 1]) <= DC) & aG[:, 0] & aG[:, 1] & live
            aG = aG & ~(gg[:, None] & ~jnp.any(hit, 1, keepdims=True))
        struck = jnp.any(hit, 1)
        pS2 = pS + dS
        entered = jnp.linalg.norm(pS2, axis=-1) <= RP + 1e-6
        tie = tie | (struck & entered)
        return pS2, pG + dG, aG, alive & ~struck, won | (entered & ~struck & live), tie

    aG = jnp.ones((B, k), bool)
    alive = jnp.ones(B, bool)
    won = jnp.zeros(B, bool)
    tie = jnp.zeros(B, bool)
    for _ in range(T_STEPS):
        pS, pG, aG, alive, won, tie = step(pS, pG, aG, alive, won, tie)
    won, tie, alive = np.asarray(won), np.asarray(tie), np.asarray(alive)
    viol = v0[sel] > 0
    res = dict(n_certified=int(B), striker_wins=float(won.mean()), losses=int((~won).sum()),
               losses_port_entry_tie=int((~won & tie).sum()), losses_other=int((~won & ~tie).sum()),
               wins_excluding_ties=float(won[~tie].mean()),
               n_V_positive=int(viol.sum()), striker_wins_on_V_positive=float(won[viol].mean()) if viol.any() else None,
               V_positive_losses_port_entry_tie=int((viol & ~won & tie).sum()))
    print(tag, json.dumps(res), flush=True)
    return res


if __name__ == "__main__":
    out = {tag: run(tag, k) for tag, k in [("1v1", 1), ("2v1", 2)]}
    json.dump(out, open(os.path.join(OUT, "straight_line.json"), "w"), indent=2)
