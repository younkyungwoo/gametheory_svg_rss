"""1v1 grid study: how grid resolution, scheme and the (theoretically sign-neutral) avoid-function
scale g_scale affect the computed BRT. Used to choose the numerics of the 6-D 2v1 solve, whose
grid spacing (0.25 m = dc) cannot be refined on one GPU.

    python grid_study.py file1.npy file2.npz ...      # prints a table, writes out/grid_study.json
Reference = out/V_1v1.npz (N=151, dx=0.067 m).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def load_any(p):
    from hj_value import HJValue
    if p.endswith(".npz"):
        return HJValue.load(p)
    V = np.load(p)
    info = json.load(open(p[:-4] + "_grid.json"))
    return HJValue(V, info)


def main(paths, n=4000, seed=0):
    import jax.numpy as jnp
    from geometry import make_geometry
    from rollout_t0 import sample_states, make_rollout
    rng = np.random.default_rng(seed)
    x0 = sample_states(n, 1, rng)
    geo = make_geometry()
    af = np.concatenate([np.asarray(geo(jnp.asarray(x0[i:i + 500, :2]),
                                        jnp.asarray(x0[i:i + 500, 2:].reshape(-1, 1, 2)))["arrives_first"])
                         for i in range(0, n, 500)])
    ref = load_any(os.path.join(HERE, "out", "V_1v1.npz"))
    vref = np.asarray(ref.value(x0))
    rows = []
    for p in paths:
        hv = load_any(p)
        v = np.asarray(hv.value(x0))
        tau = 0.05 if hv.N > 100 else 0.15
        ro = make_rollout(hv, None, policy="lookahead", n_head=32, tau=tau)
        out = np.asarray(ro(jnp.asarray(x0))["outcome"])
        pred = np.where(v <= 0, 1, -1)
        mis = pred != out
        cfg = hv.info["cfg"]
        row = dict(file=os.path.basename(p), N=hv.N, dx=hv.dx, scheme=cfg.get("scheme", "lf"),
                   g_scale=cfg.get("g_scale"), frac_striker_win=float((v <= 0).mean()),
                   sign_agreement_with_ref=float(((v <= 0) == (vref <= 0)).mean()),
                   containment_violation=float((v[af] > 0).mean()),
                   misclassification=float(mis.mean()),
                   mis_pred_guard_striker_won=int(((pred == -1) & mis).sum()),
                   mis_pred_striker_guard_won=int(((pred == 1) & mis).sum()))
        rows.append(row)
        print(f"{row['file']:34s} N={row['N']:3d} {row['scheme']:7s} g={row['g_scale']:>4} "
              f"win={row['frac_striker_win']:.3f} agree={row['sign_agreement_with_ref']:.3f} "
              f"viol={row['containment_violation']:.4f} mis={row['misclassification']:.3f} "
              f"(G->S {row['mis_pred_guard_striker_won']}, S->G {row['mis_pred_striker_guard_won']})", flush=True)
    return rows


if __name__ == "__main__":
    rows = main(sys.argv[1:])
    p = os.path.join(HERE, "out", "grid_study.json")
    old = json.load(open(p)) if os.path.exists(p) else []
    seen = {r["file"] for r in rows}
    json.dump([r for r in old if r["file"] not in seen] + rows, open(p, "w"), indent=2)
