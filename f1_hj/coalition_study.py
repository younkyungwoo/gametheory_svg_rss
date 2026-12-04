"""Coalition vs pairwise assignment (paper Sec. III-B, Eq. coalition), 1 Striker vs 2 Guards.

The question: for what fraction of configurations does each assignment rule certify a Guard win?
- Pairwise (singletons only): it certifies a Guard win iff some single Guard stops the Striker
  alone, i.e. V_1v1(p_S, p_Gi) > 0 for some i.
- Coalition (singletons + the pair): it also certifies when the pair stops the Striker,
  i.e. V_2v1(p_S, p_G1, p_G2) > 0.
"Coalition-only" states are those where the pair wins but neither Guard alone does.
"Inconsistent" states are those where a single Guard wins but the 2-Guard value says the Striker
wins. These should not exist up to grid error, so they measure the numerical noise floor.

    python coalition_study.py --n 200000            # writes out/coalition_study.json

The pairwise test is evaluated with two 1v1 values:
- the N=151 reference (out/V_1v1.npz);
- a 1v1 value solved at the 2v1 resolution and scheme (N=41, Godunov, g_scale 5), so both sides of
  the comparison share the same discretization. It is solved on the fly (a few seconds) into
  out/V_1v1_N41_god5.npz.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    from hj_value import HJValue
    from rollout_t0 import sample_states

    out = os.path.join(HERE, "out")
    v41 = os.path.join(out, "V_1v1_N41_god5.npz")
    if not os.path.exists(v41):
        subprocess.run([sys.executable, os.path.join(HERE, "hj_solver.py"), "--k", "1", "--N", "41", "--tol", "3e-4",
                        "--max_time", "14", "--scheme", "godunov", "--g_scale", "5", "--out", v41], check=True)

    rng = np.random.default_rng(a.seed)
    x = sample_states(a.n, 2, rng)                                   # (n, 6): S, G1, G2
    pS, g1, g2 = x[:, 0:2], x[:, 2:4], x[:, 4:6]

    def batched(hv, X, bs=50_000):
        return np.concatenate([np.asarray(hv.value(X[i:i + bs])) for i in range(0, len(X), bs)])

    hv2 = HJValue.load(os.path.join(out, "V_2v1.npy"), dtype="float16")
    V2 = batched(hv2, x)
    del hv2
    res = dict(n=int(a.n), seed=a.seed, sampler="uniform valid states (rollout_t0.sample_states, k=2)",
               value_2v1="V_2v1.npy (N=41, Godunov, g_scale 5)")
    far = np.linalg.norm(pS, axis=1) >= 3.5
    for tag, path in (("ref_N151", "V_1v1.npz"), ("matched_N41", "V_1v1_N41_god5.npz")):
        hv1 = HJValue.load(os.path.join(out, path))
        V1a = batched(hv1, np.concatenate([pS, g1], 1))
        V1b = batched(hv1, np.concatenate([pS, g2], 1))
        del hv1
        single = (V1a > 0) | (V1b > 0)
        pair = V2 > 0
        coal = single | pair

        def stats(m):
            n = int(m.sum())
            return dict(n=n,
                        pairwise_certified=float(single[m].mean()),
                        coalition_certified=float(coal[m].mean()),
                        coalition_only=float((pair & ~single)[m].mean()),
                        inconsistent_single_but_V2le0=float((single & ~pair)[m].mean()),
                        guard_win_V2=float(pair[m].mean()),
                        gain_share_of_guard_wins=float((pair & ~single)[m].sum() / max(1, pair[m].sum())))
        res[tag] = dict(value_1v1=path, all=stats(np.ones(len(x), bool)), striker_far_ge_3p5m=stats(far))
        print(tag, json.dumps(res[tag], indent=1))
    with open(os.path.join(out, "coalition_study.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
