"""n2_brake copy of f1_hj/quad_transfer.py: replay F1 initial states on the MuJoCo quadrotor plant
(svg.quad.QuadSim, planar mode) with HJ minimax-lookahead velocity commands at 50 Hz, and compare
outcomes with the T0 rollouts and with sign(V(x0)).

Changes against the original (everything else is identical, so --tag old reproduces f1_hj/out/quad_*.json):
  --brake [--a A --tau TAU]   GameConfig.cbf_brake=True (braking-distance wall constraint in svg/cbf.py)
  boundary exits (per episode, by kind), minimum clearance to the walls and the altitude excursion are
  recorded; outputs go to n2_brake/out/f1_quad_{1v1,2v1}_{tag}.json / _outcomes.npz.
  The 2v1 value is read from V_2v1_fp16.npy (the same grid cast to fp16, as the original does on load).

    python n2_brake/f1_quad_transfer.py --k 1 --n 400 --tag old
    python n2_brake/f1_quad_transfer.py --k 1 --n 400 --tag brake --brake

Stack per control step (as in svg.runner.run_match): HJ lookahead (P0 model) -> within-team CBF
(teammates + walls; no CBF between teams) -> cascaded quadrotor controller -> MuJoCo -> referee.
Many matches are run in lockstep so the HJ lookahead is one batched GPU call per control step.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

N2 = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(N2)
HERE = os.path.join(ROOT, "f1_hj")          # the F1 modules and value grids
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

TAU1, TAU2 = 0.05, 0.05     # lookahead horizons (1v1 fine grid dx 0.067; 2v1 coarse grid dx 0.25 - tau2 chosen by diag_tau.py)


def make_policies(k, n_head=32, tau1=TAU1, tau2=TAU2):
    import jax
    from hj_value import HJValue
    from rollout_t0 import make_lookahead
    out_dir = os.path.join(HERE, "out")
    hv2 = HJValue.load(os.path.join(out_dir, "V_2v1_fp16.npy"), dtype="float16") if k == 2 else None
    hv1 = HJValue.load(os.path.join(out_dir, "V_1v1.npz"))
    la1_ = jax.jit(make_lookahead(hv1, n_head=n_head, tau=tau1))
    la1 = lambda x: la1_(x, hv1.V)
    la2 = None
    if k == 2:
        la2_ = jax.jit(make_lookahead(hv2, n_head=max(8, n_head * 3 // 8), tau=tau2))
        la2 = lambda x: la2_(x, hv2.V)
    return hv1, hv2, la1, la2


def _padded(fn, n_pad):
    """Call a jitted batch policy with the batch padded to a fixed size (avoids one XLA recompile per
    distinct number of live episodes)."""
    import jax.numpy as jnp

    def call(x):
        n = len(x)
        m = max(n_pad, n)
        xp = np.concatenate([x, np.repeat(x[-1:], m - n, 0)], 0) if m > n else x
        s, g = fn(jnp.asarray(xp))
        return np.asarray(s)[:n], np.asarray(g)[:n]
    return call


def run_quad(x0, k, la1, la2, t_max=20.0, record=(), use_cbf=True, verbose=True, t_pred=0.0, cfg_kw=None):
    """x0: (E, 2+2k) planar initial states. Returns s_win (E,), t_end (E,), sims (list of QuadSim).
    t_pred > 0: the policy is evaluated at the velocity-extrapolated state pos + t_pred * vel
    (compensates the quadrotor's velocity-tracking lag)."""
    import jax.numpy as jnp
    from svg.config import GameConfig
    from svg.quad import QuadSim
    from svg.cbf import team_filter
    from svg.referee import outcome

    E = len(x0)
    la1 = _padded(la1, E)
    la2 = _padded(la2, E) if la2 is not None else None
    cfg = GameConfig(n_s=1, n_g=k, M=1, planar=True, t_max=t_max, **(cfg_kw or {}))
    rec = set(int(r) for r in record)
    sims = [QuadSim(cfg, record=(e in rec)) for e in range(E)]
    obs = []
    for e in range(E):
        P = np.zeros((1 + k, 3))
        P[:, :2] = np.asarray(x0[e]).reshape(1 + k, 2)
        P[:, 2] = cfg.z_plane
        obs.append(sims[e].reset(P))
    done = np.zeros(E, bool)
    s_win = np.zeros(E, bool)
    t_end = np.full(E, t_max)
    n_steps = int(round(t_max / cfg.dt_ctrl))
    t0 = time.time()
    min_wall = np.full(E, np.inf)          # min over live drones of (half - |x|, half - |y|)
    max_dz = np.zeros(E)                   # max |z - z_plane| of live drones
    for step in range(n_steps):
        live = np.nonzero(~done)[0]
        if len(live) == 0:
            break
        pos = np.stack([obs[e]["pos"][0] for e in live])               # (L, 1+k, 3)
        alive = np.stack([obs[e]["alive"][0] for e in live])           # (L, 1+k)
        arrived = np.stack([obs[e]["arrived"][0] for e in live])
        xy = pos[:, :, :2]
        if t_pred > 0:
            vel = np.stack([obs[e]["vel"][0] for e in live])
            xy = np.clip(xy + t_pred * vel[:, :, :2], -cfg.half, cfg.half)
        xy = xy.reshape(len(live), -1).astype(np.float32)
        uS = np.zeros((len(live), 2), np.float32)
        uG = np.zeros((len(live), k, 2), np.float32)
        aG = alive[:, 1:]
        straight = -cfg.v_s * xy[:, 0:2] / (np.linalg.norm(xy[:, 0:2], axis=1, keepdims=True) + 1e-9)
        if k == 2:
            both = aG[:, 0] & aG[:, 1]
            if both.any():
                s, g = la2(xy[both])
                uS[both], uG[both] = np.asarray(s), np.asarray(g)
            for gi in range(2):
                only = aG[:, gi] & ~aG[:, 1 - gi]
                if only.any():
                    x1 = np.concatenate([xy[only, 0:2], xy[only, 2 + 2 * gi:4 + 2 * gi]], 1)
                    s, g = la1(x1)
                    uS[only], uG[only, gi] = np.asarray(s), np.asarray(g)[:, 0]
            none = ~aG.any(1)
            uS[none] = straight[none]
        else:
            one = aG[:, 0]
            if one.any():
                s, g = la1(xy[one])
                uS[one], uG[one] = np.asarray(s), np.asarray(g)
            uS[~one] = straight[~one]
        u_s = np.zeros((len(live), 1, 3)); u_s[:, 0, :2] = uS
        u_g = np.zeros((len(live), k, 3)); u_g[:, :, :2] = uG
        active = alive & ~arrived
        if use_cbf:
            u_s = team_filter(u_s, pos[:, :1], active[:, :1], cfg, cfg.v_s, False)
            u_g = team_filter(u_g, pos[:, 1:], active[:, 1:], cfg, cfg.v_g, True)
        u = np.concatenate([u_s, u_g], 1)
        u[~active] = 0.0
        for j, e in enumerate(live):
            obs[e] = sims[e].step(u[j][None])
            a_ = obs[e]["alive"][0] & ~obs[e]["arrived"][0]
            if a_.any():
                pp = obs[e]["pos"][0][a_]
                min_wall[e] = min(min_wall[e], float((cfg.half - np.abs(pp[:, :2])).min()))
                max_dz[e] = max(max_dz[e], float(np.abs(pp[:, 2] - cfg.z_plane).max()))
            d, w = outcome(obs[e]["alive"], obs[e]["arrived"], obs[e]["t"], cfg, 1)
            if d[0]:
                done[e] = True
                s_win[e] = bool(w[0])
                t_end[e] = obs[e]["t"]
        if verbose and step % 100 == 0:
            print(f"[quad k={k}] t={step*cfg.dt_ctrl:.1f}s live={len(live)} wall={time.time()-t0:.0f}s", flush=True)
    run_quad.extra = dict(min_wall=min_wall, max_dz=max_dz)
    return s_win, t_end, sims, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--n_rec", type=int, default=0)
    ap.add_argument("--n_head", type=int, default=32)
    ap.add_argument("--t_max", type=float, default=20.0)
    ap.add_argument("--no_cbf", action="store_true")
    ap.add_argument("--t_pred", type=float, default=0.0)
    ap.add_argument("--suffix", type=str, default="")
    ap.add_argument("--tag", type=str, default="old")
    ap.add_argument("--brake", action="store_true")
    ap.add_argument("--a", type=float, default=4.0)
    ap.add_argument("--tau", type=float, default=0.2)
    a = ap.parse_args()
    cfg_kw = dict(cbf_brake=True, cbf_brake_a=a.a, cbf_brake_tau=a.tau) if a.brake else {}
    from svg.runner import save_traj

    tag = "1v1" if a.k == 1 else "2v1"
    out_dir = os.path.join(HERE, "out")                   # read-only: samples and values
    res_dir = os.path.join(N2, "out")
    os.makedirs(os.path.join(res_dir, "traj"), exist_ok=True)
    z = np.load(os.path.join(out_dir, f"samples_{tag}.npz"))
    x0 = z["x0"][:a.n]
    v0 = z["v0"][:a.n]
    o_t0 = z["outcome_lookahead"][:a.n]
    hv1, hv2, la1, la2 = make_policies(a.k, a.n_head)
    t0 = time.time()
    s_win, t_end, sims, cfg = run_quad(x0, a.k, la1, la2, a.t_max, record=range(a.n_rec), use_cbf=not a.no_cbf,
                                       t_pred=a.t_pred, cfg_kw=cfg_kw)
    wall = time.time() - t0
    bnd_s = np.array([int(sm.counters.boundary_s[0]) for sm in sims])
    bnd_g = np.array([int(sm.counters.boundary_g[0]) for sm in sims])
    cross = np.array([int(sm.counters.cross[0]) for sm in sims])
    ff = np.array([int(sm.counters.friendly_g[0] + sm.counters.friendly_s[0]) for sm in sims])
    min_wall, max_dz = run_quad.extra["min_wall"], run_quad.extra["max_dz"]

    o_q = np.where(s_win, 1, -1)
    pred = np.where(v0 <= 0, 1, -1)
    ok = np.abs(v0) >= 0.2
    res = dict(game=tag, n=int(len(x0)), wall_s=wall, cbf=not a.no_cbf, t_pred=a.t_pred, tau=TAU1 if a.k == 1 else TAU2,
               n_head=a.n_head,
               frac_striker_win_quad=float((o_q == 1).mean()),
               frac_striker_win_t0=float((o_t0 == 1).mean()),
               agreement_quad_vs_t0=float((o_q == o_t0).mean()),
               misclassification_quad_vs_V=float((o_q != pred).mean()),
               misclassification_t0_vs_V=float((o_t0 != pred).mean()),
               agreement_quad_vs_t0_absV_ge_0p2=float((o_q == o_t0)[ok].mean()),
               misclassification_quad_vs_V_absV_ge_0p2=float((o_q != pred)[ok].mean()),
               quad_striker_won_t0_guard_won=int(((o_q == 1) & (o_t0 == -1)).sum()),
               quad_guard_won_t0_striker_won=int(((o_q == -1) & (o_t0 == 1)).sum()),
               tag=a.tag, cfg_kw=cfg_kw,
               boundary_exits_per_match=float((bnd_s + bnd_g).mean()),
               boundary_exits_striker=int(bnd_s.sum()), boundary_exits_guard=int(bnd_g.sum()),
               matches_with_exit=int(((bnd_s + bnd_g) > 0).sum()),
               exchanges_per_match=float(cross.mean()), friendly_fire_per_match=float(ff.mean()),
               min_wall_clearance_min=float(min_wall.min()), min_wall_clearance_p01=float(np.quantile(min_wall, 0.01)),
               max_altitude_dev_median=float(np.median(max_dz)), max_altitude_dev_max=float(max_dz.max()))
    print(json.dumps(res, indent=1))
    sfx = ("_nocbf" if a.no_cbf else "") + a.suffix
    with open(os.path.join(res_dir, f"f1_quad_{tag}_{a.tag}{sfx}.json"), "w") as f:
        json.dump(res, f, indent=2)
    np.savez_compressed(os.path.join(res_dir, f"f1_quad_{tag}_{a.tag}{sfx}_outcomes.npz"), x0=x0, v0=v0, o_t0=o_t0,
                        o_quad=o_q, t_end=t_end, bnd_s=bnd_s, bnd_g=bnd_g, cross=cross, min_wall=min_wall, max_dz=max_dz)
    for e in range(min(a.n_rec, len(x0))):
        meta = dict(formulation="F1", game=tag, V0=float(v0[e]), outcome_quad=int(o_q[e]), outcome_t0=int(o_t0[e]),
                    tag=a.tag)
        save_traj(os.path.join(res_dir, "traj", f"f1_{tag}_{a.tag}_{e:03d}.npz"), sims[e].trajectory(), cfg, meta)


if __name__ == "__main__":
    main()
