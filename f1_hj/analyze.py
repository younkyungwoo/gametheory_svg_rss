"""F1 analysis: HJ value vs Prop. 1 geometry vs closed-loop rollouts.

    python analyze.py --k 1 --n 4000      # 1 Striker vs 1 Guard (4-D value)
    python analyze.py --k 2 --n 4000      # 1 Striker vs 2 Guards (6-D value)

Writes out/results_{1v1,2v1}.json and out/samples_{1v1,2v1}.npz (initial states, values,
geometry flags, outcomes for each policy, and a subset of trajectories for figures).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BINS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 100.0]


def binned(v0, mis):
    rows = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (np.abs(v0) >= lo) & (np.abs(v0) < hi)
        rows.append(dict(lo=lo, hi=hi, n=int(m.sum()), mis=float(mis[m].mean()) if m.any() else None))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--policies", type=str, default="lookahead,grad")
    ap.add_argument("--tau", type=float, default=0.05, help="lookahead horizon on the 1v1 (fine) value")
    ap.add_argument("--tau2", type=float, default=0.05, help="lookahead horizon on the 2v1 (coarse) value")
    ap.add_argument("--n_head", type=int, default=32)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--T_max", type=float, default=20.0)
    ap.add_argument("--n_keep", type=int, default=200)
    a = ap.parse_args()

    import jax.numpy as jnp
    from hj_value import HJValue
    from geometry import make_geometry
    from rollout_t0 import make_rollout, sample_states

    tag = f"{a.k}v1" if a.k == 1 else "2v1"
    tag = "1v1" if a.k == 1 else "2v1"
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(here, "out")
    # load the big 6-D table first (its host->device transfer peaks at ~2x its size)
    hv2 = HJValue.load(os.path.join(out_dir, "V_2v1.npy"), dtype="float16") if a.k == 2 else None
    hv1 = HJValue.load(os.path.join(out_dir, "V_1v1.npz"))
    hv = hv1 if a.k == 1 else hv2
    rho = hv1.vG / hv1.vS

    rng = np.random.default_rng(a.seed)
    x0 = sample_states(a.n, a.k, rng)
    v0 = np.asarray(hv.value(x0))

    # ---------------- geometry (Prop. 1)
    geo = make_geometry(r_port=hv1.r_port, rho=rho, dc=hv1.dc)
    AF, TF = [], []
    for i in range(0, a.n, 250):
        g = geo(jnp.asarray(x0[i:i + 250, 0:2]), jnp.asarray(x0[i:i + 250, 2:].reshape(-1, a.k, 2)))
        AF.append(np.asarray(g["arrives_first"]))
        TF.append(np.asarray(g["target_free"]))
    af, tf = np.concatenate(AF), np.concatenate(TF)
    bf = tf & ~af
    win_V = v0 <= 0

    res = dict(game=tag, n=int(a.n), seed=a.seed, grid=hv.info, rho=rho,
               frac_V_striker_win=float(win_V.mean()),
               geometry=dict(
                   frac_arrives_first=float(af.mean()),
                   containment_violation=float((~win_V[af]).mean()) if af.any() else None,
                   n_containment_violation=int((af & ~win_V).sum()),
                   frac_Vwin_not_arrives_first=float((win_V & ~af).sum() / max(win_V.sum(), 1)),
                   frac_target_free_but_blocked=float(bf.mean()),
                   blocked_frac_V_guard_win=float((~win_V[bf]).mean()) if bf.any() else None,
               ),
               rollouts={})

    keep = np.arange(min(a.n_keep, a.n))
    saved = dict(x0=x0, v0=v0, arrives_first=af, target_free=tf)
    for pol in a.policies.split(","):
        ro = make_rollout(hv1, hv2, dt=a.dt, T_max=a.T_max, r_port=hv1.r_port, dc=hv1.dc, vS=hv1.vS,
                          record_every=5, policy=pol, n_head=a.n_head, tau=a.tau, tau2=a.tau2)
        t0 = time.time()
        outs, tends, trS, trG, trA = [], [], [], [], []
        bs = 4000 if a.k == 1 else 1000
        for i in range(0, a.n, bs):
            r = ro(jnp.asarray(x0[i:i + bs]))
            outs.append(np.asarray(r["outcome"]))
            tends.append(np.asarray(r["t_end"]))
            if i == 0:
                trS = np.asarray(r["trajS"])[:, keep]
                trG = np.asarray(r["trajG"])[:, keep]
                trA = np.asarray(r["trajAG"])[:, keep]
        wall = time.time() - t0
        out, tend = np.concatenate(outs), np.concatenate(tends)
        pred = np.where(win_V, 1, -1)
        mis = pred != out
        timeout = tend >= a.T_max - 1e-6
        res["rollouts"][pol] = dict(
            wall_s=wall, frac_striker_win=float((out == 1).mean()),
            misclassification=float(mis.mean()),
            mis_pred_striker_but_guard_won=int(((pred == 1) & mis).sum()),
            mis_pred_guard_but_striker_won=int(((pred == -1) & mis).sum()),
            mis_excluding_abs_V_below_0p2=float(mis[np.abs(v0) >= 0.2].mean()),
            frac_states_abs_V_below_0p2=float((np.abs(v0) < 0.2).mean()),
            binned=binned(v0, mis),
            guard_wins_by_timeout=int((timeout & (out == -1)).sum()),
            arrives_first_striker_win_rate=float((out[af] == 1).mean()) if af.any() else None,
            detour_states_striker_win_rate=float((out[win_V & ~af] == 1).mean()) if (win_V & ~af).any() else None,
            blocked_states_guard_win_rate=float((out[bf] == -1).mean()) if bf.any() else None,
        )
        saved[f"outcome_{pol}"] = out
        saved[f"tend_{pol}"] = tend
        saved[f"trajS_{pol}"] = trS
        saved[f"trajG_{pol}"] = trG
        saved[f"trajAG_{pol}"] = trA
        print(pol, json.dumps(res["rollouts"][pol], indent=1), flush=True)

    print(json.dumps({k: v for k, v in res.items() if k not in ("rollouts", "grid")}, indent=1))
    with open(os.path.join(out_dir, f"results_{tag}.json"), "w") as f:
        json.dump(res, f, indent=2)
    np.savez_compressed(os.path.join(out_dir, f"samples_{tag}.npz"), **saved)


if __name__ == "__main__":
    main()
