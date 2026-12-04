"""Measure the closed-loop velocity response of the MuJoCo quadrotor (svg.quad.QuadSim, planar mode) and of
the T1 point mass (svg.kin.KinSim, mode t1) to velocity-command steps, and derive first-principles margins.

    python step_response.py  -> out/step_response.json, out/fig_step_response.{pdf,png}

Manoeuvres (Guard speed v = 5 m/s): start (0 -> v), 90-degree turn (v x -> v y), reversal (v -> -v).
For each we report the 10-90 % rise time, the first-order time constant fitted to the speed error, the
lag distance L = integral |v_cmd - v| dt (how far the drone ends up from where a single integrator would be),
the peak altitude deviation (quad only), and the simple models L_sat = |dv|^2 / (2 a_max) and L_lin = |dv| / kv.
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from svg.config import GameConfig
from svg.quad import QuadSim
from svg.kin import KinSim
from quad_alt import QuadSimAlt

OUT = os.path.join(HERE, "out")
v = 5.0
cases = {"start": (np.zeros(2), np.array([v, 0.0])),
         "turn90": (np.array([v, 0.0]), np.array([0.0, v])),
         "reverse": (np.array([v, 0.0]), np.array([-v, 0.0]))}


def run(plant, v0, v1, T_pre=1.5, T=1.5):
    cfg = GameConfig(n_s=1, n_g=0, M=1, planar=True, t_max=10.0, arena_xy=200.0)
    cfg.port_center = (90.0, 90.0, 2.5)
    p0 = np.array([[0.0, 0.0, 2.5]]) - np.r_[v0 * T_pre, 0.0]
    sim = QuadSim(cfg) if plant == "quad" else (QuadSimAlt(cfg) if plant == "quad_alt" else KinSim(cfg, E=1, mode="t1"))
    obs = sim.reset(p0[None])
    ts, vs, zs, ps = [], [], [], []
    for k in range(int((T_pre + T) / cfg.dt_ctrl)):
        t = k * cfg.dt_ctrl
        cmd = v0 if t < T_pre - 1e-9 else v1
        u = np.zeros((1, 1, 3)); u[0, 0, :2] = cmd
        obs = sim.step(u)
        ts.append(obs["t"] - T_pre); vs.append(obs["vel"][0, 0, :2].copy()); zs.append(obs["pos"][0, 0, 2]); ps.append(obs["pos"][0, 0, :2].copy())
    ts, vs, zs, ps = map(np.asarray, (ts, vs, zs, ps))
    return ts, vs, zs, ps, cfg


res, curves = {}, {}
for plant in ("quad", "quad_alt", "t1"):
    for name, (v0, v1) in cases.items():
        ts, vs, zs, ps, cfg = run(plant, v0, v1)
        m = ts > 0
        err = np.linalg.norm(vs - v1, axis=1)
        e0 = np.linalg.norm(v1 - v0)
        frac = 1 - err / e0
        t10 = float(ts[m][np.argmax(frac[m] >= 0.1)]); t90 = float(ts[m][np.argmax(frac[m] >= 0.9)])
        t63 = float(ts[m][np.argmax(frac[m] >= 1 - np.exp(-1))])
        dt = np.diff(np.r_[0.0, ts[m]])
        lag = float(np.sum(err[m] * dt))  # == |p_SI(T) - p(T)| for a monotone response
        res[f"{plant}/{name}"] = dict(dv=float(e0), t10=t10, t90=t90, t63=t63, lag_dist=lag,
                                      lag_model_sat=float(e0 ** 2 / (2 * cfg.a_g)), lag_model_lin=float(e0 / 6.0),
                                      max_dz=float(np.abs(zs - 2.5).max()) if plant != "t1" else 0.0)
        curves[f"{plant}/{name}"] = (ts, err / e0, zs - 2.5)
        print(plant, name, json.dumps({k: round(v, 3) for k, v in res[f"{plant}/{name}"].items()}))

json.dump(res, open(os.path.join(OUT, "step_response.json"), "w"), indent=1)

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.size": 8, "mathtext.fontset": "cm", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5))
cols = {"start": "#257de0", "turn90": "#f47230", "reverse": "#00b894"}
for key, (ts, e, dz) in curves.items():
    plant, name = key.split("/")
    ls = {"quad": "-", "quad_alt": ":", "t1": "--"}[plant]
    if plant != "quad_alt":
        ax[0].plot(ts, e, ls, color=cols[name], lw=1.2, label=f"{name} ({'quad' if plant=='quad' else 'T1'})")
    if plant != "t1":
        ax[1].plot(ts, dz * 100, ls, color=cols[name], lw=1.2,
                   label=f"{name} ({'original' if plant == 'quad' else 'alt. priority'})")
ax[0].set_xlim(-0.1, 0.8); ax[0].set_xlabel("time after command step [s]"); ax[0].set_ylabel(r"$|v_{cmd}-v|\,/\,|\Delta v|$")
ax[0].legend(fontsize=6.5, ncol=2); ax[0].grid(alpha=0.3)
ax[1].set_xlim(-0.1, 1.5); ax[1].set_xlabel("time after command step [s]"); ax[1].set_ylabel("altitude deviation [cm]")
ax[1].legend(fontsize=6.5, ncol=2); ax[1].grid(alpha=0.3)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_step_response.{ext}"), dpi=200)
