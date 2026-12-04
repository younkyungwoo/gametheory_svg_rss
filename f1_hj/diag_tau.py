"""Diagnostic: 2v1 lookahead parameters (tau2, headings, Guard rule) vs misclassification.
python diag_tau.py  -> out/diag_tau_2v1.json"""
import json, os, sys, time, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jax.numpy as jnp
from hj_value import HJValue
from rollout_t0 import make_rollout, sample_states
OUT = os.path.join(HERE, "out")
n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
hv2 = HJValue.load(os.path.join(OUT, "V_2v1.npy"), dtype="float16")
hv1 = HJValue.load(os.path.join(OUT, "V_1v1.npz"))
x0 = sample_states(n, 2, np.random.default_rng(0))
v0 = np.asarray(hv2.value(x0)); pred = np.where(v0 <= 0, 1, -1)
rows = []
for tau2, nh2, rule in [(0.15, 13, "maxmin"), (0.05, 13, "maxmin"), (0.1, 13, "maxmin"), (0.25, 13, "maxmin"),
                        (0.15, 13, "respond"), (0.05, 13, "respond"), (0.1, 17, "respond"), (0.1, 17, "maxmin")]:
    ro = make_rollout(hv1, hv2, dt=0.01, T_max=20.0, record_every=50, policy="lookahead", n_head=32, tau=0.05,
                      tau2=tau2, n_head2=nh2, guard_rule2=rule)
    t0 = time.time(); r = ro(jnp.asarray(x0)); out = np.asarray(r["outcome"]); aG = np.asarray(r["aG"])
    mis = pred != out
    row = dict(tau2=tau2, n_head2=nh2, rule=rule, wall=time.time() - t0, striker_win=float((out == 1).mean()),
               mis=float(mis.mean()), mis_G_pred=int(((pred == -1) & mis).sum()), mis_S_pred=int(((pred == 1) & mis).sum()),
               mis_absV_ge_0p2=float(mis[np.abs(v0) >= 0.2].mean()), gg_collisions=int((~aG.any(1)).sum()))
    print(row, flush=True); rows.append(row)
json.dump(dict(n=n, frac_V_striker_win=float((v0 <= 0).mean()), rows=rows), open(os.path.join(OUT, "diag_tau_2v1.json"), "w"), indent=1)
