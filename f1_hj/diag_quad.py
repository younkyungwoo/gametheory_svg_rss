"""Diagnostic for the 2v1 quad-vs-T0 gap: altitude deviation and near misses (planar distance <= d_c but
3-D distance > d_c) in the quadrotor runs.  python diag_quad.py -> out/diag_quad_2v1.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from quad_transfer import make_policies, run_quad
OUT = os.path.join(HERE, "out")
z = np.load(os.path.join(OUT, "samples_2v1.npz"))
n = 400
x0, v0, o_t0 = z["x0"][:n], z["v0"][:n], z["outcome_lookahead"][:n]
hv1, hv2, la1, la2 = make_policies(2)
s_win, t_end, sims, cfg = run_quad(x0, 2, la1, la2, 20.0, record=range(n), verbose=False)
rows = []
for e in range(n):
    tr = sims[e].trajectory()
    P, A = tr["pos"], tr["alive"]                     # (T,3,3), (T,3)
    live = A[:, 0] & A[:, 1] & A[:, 2]
    d3 = np.linalg.norm(P[:, 1:] - P[:, :1], axis=-1).min(1)
    d2 = np.linalg.norm(P[:, 1:, :2] - P[:, :1, :2], axis=-1).min(1)
    dz = np.abs(P[:, :, 2] - cfg.z_plane).max(1)
    V = np.diff(P[:, :, :2], axis=0) / cfg.dt_ctrl
    sp = np.linalg.norm(V, axis=-1)
    m = live[1:]
    rows.append(dict(min_d2=float(d2[live].min()) if live.any() else np.nan,
                     min_d3=float(d3[live].min()) if live.any() else np.nan,
                     max_dz=float(dz[live].max()) if live.any() else np.nan,
                     mean_speed_S=float(sp[m, 0].mean()) if m.any() else np.nan,
                     mean_speed_G=float(sp[m, 1:].mean()) if m.any() else np.nan))
d2 = np.array([r["min_d2"] for r in rows]); d3 = np.array([r["min_d3"] for r in rows])
dz = np.array([r["max_dz"] for r in rows])
o_q = np.where(s_win, 1, -1)
flip = (o_q == 1) & (o_t0 == -1)
res = dict(n=n, frac_striker_win_quad=float((o_q == 1).mean()), n_quadS_t0G=int(flip.sum()),
           near_miss_planar_le_dc_3d_gt_dc=int(((d2 <= 0.25) & (d3 > 0.25) & (o_q == 1)).sum()),
           flips_min_planar_dist_median=float(np.nanmedian(d2[flip])) if flip.any() else None,
           flips_min_planar_dist_q=[float(np.nanquantile(d2[flip], q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)] if flip.any() else None,
           max_altitude_dev_median=float(np.nanmedian(dz)), max_altitude_dev_p90=float(np.nanquantile(dz, 0.9)),
           mean_speed_S=float(np.nanmean([r["mean_speed_S"] for r in rows])),
           mean_speed_G=float(np.nanmean([r["mean_speed_G"] for r in rows])))
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(OUT, "diag_quad_2v1.json"), "w"), indent=1)
