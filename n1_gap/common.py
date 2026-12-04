"""Shared machinery for the N1 gap study (HJ/T0 predictions vs MuJoCo quadrotor outcomes, Formulation 1).

* load_policy(k)       : the F1 HJ minimax-lookahead policy (same settings as f1_hj/quad_transfer.py:
                         n_head 32 (1v1) / 12 (2v1), tau 0.05 s), on the original value grids.
* make_guidance(...)   : the acceleration-aware Guard terminal guidance (model-predictive intercept, JAX).
* run_batch(...)       : one batched runner for three plants on the same initial states:
                           "t0kin" svg.kin.KinSim mode t0 (single integrator, 50 Hz, same CBF/referee),
                           "t1"    svg.kin.KinSim mode t1 (velocity loop kv 5.5, |a| <= 20 m/s^2),
                           "quad"  svg.quad.QuadSim (MuJoCo 6-DoF quadrotors) or the n1_gap.quad_alt variant.
                         Stack per 50 Hz step, as in quad_transfer.run_quad: HJ lookahead -> [Guard terminal
                         guidance] -> within-team CBF -> plant -> referee.
Nothing in svg/ or f1_hj/ is modified; both are imported read-only.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
F1 = os.path.join(ROOT, "f1_hj")
OUT = os.path.join(HERE, "out")
for p in (ROOT, F1):
    if p not in sys.path:
        sys.path.insert(0, p)

V1_PATH = os.path.join(F1, "out", "V_1v1.npz")
V2_PATH = os.path.join(F1, "out", "V_2v1_fp16.npy")
TAU = 0.05


def load_samples(k, n=400, offset=0):
    """The 400 states per game used by f1_hj/quad_transfer.py (offset 0, the TEST set), with V(x0), the T0
    outcome and the original quad outcome (f1_hj/out/quad_{tag}_outcomes.npz). offset 400 gives the next
    states of the same T0 sample (the CALIBRATION set used to pick the lag-compensation horizon); they have
    no original quad outcome (o_quad_orig = 0)."""
    tag = "1v1" if k == 1 else "2v1"
    z = np.load(os.path.join(F1, "out", f"samples_{tag}.npz"))
    sl = slice(offset, offset + n)
    if offset == 0:
        q = np.load(os.path.join(F1, "out", f"quad_{tag}_outcomes.npz"))
        assert np.allclose(z["x0"][:n], q["x0"][:n])
        oq = q["o_quad"][:n]
    else:
        oq = np.zeros(n, int)
    return dict(x0=z["x0"][sl], v0=z["v0"][sl], o_t0=z["outcome_lookahead"][sl], o_quad_orig=oq)


# ------------------------------------------------------------------------------------------- policy
@dataclass
class Policy:
    k: int
    hv1: object
    hv2: object
    la1: callable
    la2: callable
    E_pad: int = 0


def _padded(fn, V):
    import jax.numpy as jnp
    cache = {}

    def call(x):
        n = len(x)
        m = max(64, int(2 ** np.ceil(np.log2(max(n, 1)))))
        xp = np.concatenate([x, np.repeat(x[-1:], m - n, 0)], 0) if m > n else x
        s, g = fn(jnp.asarray(xp, jnp.float32), V)
        return np.asarray(s)[:n], np.asarray(g)[:n]
    return call


def load_policy(k, n_head=32, tau=TAU, v1_path=V1_PATH, v2_path=V2_PATH):
    import jax
    from hj_value import HJValue
    from rollout_t0 import make_lookahead
    hv2 = HJValue.load(v2_path, dtype="float16") if k == 2 else None
    hv1 = HJValue.load(v1_path)
    la1 = _padded(jax.jit(make_lookahead(hv1, n_head=n_head, tau=tau)), hv1.V)
    la2 = _padded(jax.jit(make_lookahead(hv2, n_head=max(8, n_head * 3 // 8), tau=tau)), hv2.V) if k == 2 else None
    return Policy(k, hv1, hv2, la1, la2)


def hj_commands(xy, aG, pol: Policy, v_s=6.0):
    """Exactly the command logic of f1_hj/quad_transfer.run_quad. xy (L, 2+2k), aG (L, k)."""
    k = pol.k
    L = len(xy)
    uS = np.zeros((L, 2), np.float32)
    uG = np.zeros((L, k, 2), np.float32)
    straight = -v_s * xy[:, 0:2] / (np.linalg.norm(xy[:, 0:2], axis=1, keepdims=True) + 1e-9)
    if k == 2:
        both = aG[:, 0] & aG[:, 1]
        if both.any():
            uS[both], uG[both] = pol.la2(xy[both])
        for gi in range(2):
            only = aG[:, gi] & ~aG[:, 1 - gi]
            if only.any():
                x1 = np.concatenate([xy[only, 0:2], xy[only, 2 + 2 * gi:4 + 2 * gi]], 1)
                s, g = pol.la1(x1)
                uS[only], uG[only, gi] = s, g[:, 0]
        none = ~aG.any(1)
        uS[none] = straight[none]
    else:
        one = aG[:, 0]
        if one.any():
            uS[one], uG[one] = pol.la1(xy[one])
        uS[~one] = straight[~one]
    return uS, uG


# ---------------------------------------------------------------------------- terminal guidance
@dataclass
class Guidance:
    """Acceleration-aware terminal guidance for the Guards (model-predictive intercept).

    Engages Guard i when the Striker is within r_engage of it. Candidate commands: n_head headings at full
    speed v_g. Each candidate is held for the horizon and both drones are predicted with the T1 velocity-loop
    model (v' = sat(kv (u - v), a_max), from the MEASURED velocities, after a pure delay `delay` during which
    the current velocity is held). The Striker is predicted either with constant velocity (robust=False) or
    with every one of n_evade constant evasive commands at speed v_s plus constant velocity (robust=True,
    the Guard minimizes the worst-case miss). Cost = predicted closest approach (min over the horizon),
    + w_time * time of closest approach. The command of the best candidate replaces the HJ command."""
    r_engage: float = 1.5
    horizon: float = 0.6
    dt: float = 0.02
    n_head: int = 48
    robust: bool = False
    n_evade: int = 8
    kv: float = 6.0
    a_max: float = 20.0
    delay: float = 0.0
    v_g: float = 5.0
    v_s: float = 6.0
    w_time: float = 0.05
    gate_V: bool = False          # engage only if V(x) > 0 (Guards predicted to win)
    z_match: bool = False         # (quad_alt only) Guards track the Striker's altitude while engaged

    def tag(self):
        s = f"tg_r{self.r_engage:g}_h{self.horizon:g}" + ("_rob" if self.robust else "")
        if self.delay:
            s += f"_d{self.delay:g}"
        if self.gate_V:
            s += "_gV"
        return s


def make_guidance(g: Guidance):
    import jax
    import jax.numpy as jnp

    n_t = int(round(g.horizon / g.dt))
    ang = np.linspace(0, 2 * np.pi, g.n_head, endpoint=False)
    UC = jnp.asarray(g.v_g * np.stack([np.cos(ang), np.sin(ang)], -1), jnp.float32)          # (C,2)
    if g.robust:
        a2 = np.linspace(0, 2 * np.pi, g.n_evade, endpoint=False)
        W = np.stack([np.cos(a2), np.sin(a2)], -1) * g.v_s
    else:
        W = np.zeros((0, 2))
    W = jnp.asarray(W, jnp.float32)                                                          # (Wn,2)
    n_delay = int(round(g.delay / g.dt))

    def roll(p, v, u):
        """p, v: (..., 2); u: (..., 2) constant command -> positions (n_t, ..., 2)."""
        def step(c, i):
            p, v = c
            a = g.kv * (u - v)
            an = jnp.linalg.norm(a, axis=-1, keepdims=True)
            a = a * jnp.minimum(1.0, g.a_max / jnp.maximum(an, 1e-9))
            a = jnp.where(i < n_delay, 0.0, a)
            v = v + a * g.dt
            vn = jnp.linalg.norm(v, axis=-1, keepdims=True)
            v = v * jnp.minimum(1.0, 7.0 / jnp.maximum(vn, 1e-9))
            p = p + v * g.dt
            return (p, v), p
        _, P = jax.lax.scan(step, (p, v), jnp.arange(n_t))
        return P

    @jax.jit
    def guide(pS, vS, pG, vG):
        """pS, vS, pG, vG: (B, 2). Returns u (B,2), predicted miss (B,), time of closest approach (B,)."""
        B = pS.shape[0]
        C = UC.shape[0]
        PG = roll(jnp.broadcast_to(pG[:, None], (B, C, 2)), jnp.broadcast_to(vG[:, None], (B, C, 2)),
                  jnp.broadcast_to(UC[None], (B, C, 2)))                                     # (T,B,C,2)
        PS0 = roll(pS, vS, vS)                                                               # constant velocity
        PS = PS0[:, :, None]                                                                 # (T,B,1,2)
        if g.robust:
            PSw = roll(jnp.broadcast_to(pS[:, None], (B, W.shape[0], 2)), jnp.broadcast_to(vS[:, None], (B, W.shape[0], 2)),
                       jnp.broadcast_to(W[None], (B, W.shape[0], 2)))                        # (T,B,Wn,2)
            PS = jnp.concatenate([PS, PSw], 2)                                               # (T,B,1+Wn,2)
        # distance (T,B,C,Ws)
        D = jnp.linalg.norm(PG[:, :, :, None, :] - PS[:, :, None, :, :], axis=-1)
        tt = (jnp.arange(n_t) + 1.0) * g.dt
        dmin = D.min(0)                                                                      # (B,C,Ws)
        tmin = tt[jnp.argmin(D, 0)]
        J = dmin + g.w_time * tmin
        Jw = J.max(-1)                                                                       # worst case over Striker
        c = jnp.argmin(Jw, -1)
        miss = jnp.take_along_axis(dmin.max(-1), c[:, None], 1)[:, 0]
        tbest = jnp.take_along_axis(tmin.max(-1), c[:, None], 1)[:, 0]
        return UC[c], miss, tbest

    return guide


def apply_guidance(guide, g: Guidance, pos, vel, alive_g, uG, V=None):
    """pos, vel (L, 1+k, 2); alive_g (L, k); uG (L, k, 2) HJ commands -> (uG', engaged (L, k))."""
    k = pos.shape[1] - 1
    L = pos.shape[0]
    d = np.linalg.norm(pos[:, 1:] - pos[:, :1], axis=-1)                                     # (L,k)
    eng = alive_g & (d < g.r_engage)
    if g.gate_V and V is not None:
        eng &= (V > 0)[:, None]
    if not eng.any():
        return uG, eng
    li, gi = np.nonzero(eng)
    m = len(li)
    mp = max(64, int(2 ** np.ceil(np.log2(m))))
    def pad(a):
        return np.concatenate([a, np.repeat(a[-1:], mp - m, 0)], 0).astype(np.float32)
    u, miss, tb = guide(pad(pos[li, 0]), pad(vel[li, 0]), pad(pos[li, 1 + gi]), pad(vel[li, 1 + gi]))
    uG = uG.copy()
    uG[li, gi] = np.asarray(u)[:m]
    return uG, eng


# -------------------------------------------------------------------------------------- runner
def seg_min(r0, r1):
    """min distance from the origin along segments r0 -> r1 (..., 2 or 3)."""
    dv = r1 - r0
    t = np.clip(-np.sum(r0 * dv, -1) / (np.sum(dv * dv, -1) + 1e-12), 0.0, 1.0)
    return np.linalg.norm(r0 + t[..., None] * dv, axis=-1)


def run_batch(x0, pol: Policy, plant="quad", t_max=20.0, use_cbf=True, guidance: Guidance | None = None,
              record=(), quad_cls=None, quad_kw=None, kv_kin=5.5, verbose=False, value_fn=None, dt_ctrl=0.02,
              guard_pred=0.0, guard_pred_self=False, pol_guard: Policy | None = None, striker_pred=0.0,
              cbf_alpha=None):
    """Run len(x0) planar matches in lockstep. Returns dict of per-episode arrays:
    s_win, t_end, min_d2 / min_d3 (closest Striker-Guard approach, planar / 3-D, while the Striker is in play),
    max_dz (max altitude deviation of any drone while in play), n_cross, n_friendly_g, n_boundary,
    eng_frac (fraction of steps with an engaged Guard) and the sims (for trajectories).
    guard_pred > 0: the Guards' lookahead is evaluated at the state with the Striker's position extrapolated
    by guard_pred * (measured Striker velocity) (and their own positions too if guard_pred_self): anticipation
    of the Striker under the velocity lag. The Striker's command is always computed at the measured state.
    pol_guard: optional separate policy (value) for the Guards' commands (the Striker keeps `pol`).
    striker_pred > 0: the same lag compensation for the Striker (all positions extrapolated by striker_pred * vel)."""
    from svg.config import GameConfig
    from svg.cbf import team_filter
    from svg.referee import outcome
    k = pol.k
    E = len(x0)
    cfg = GameConfig(n_s=1, n_g=k, M=1, planar=True, t_max=t_max, dt_ctrl=dt_ctrl)
    if cbf_alpha is not None:          # diagnostic only: a different class-K gain for the team CBF instance
        cfg.cbf_alpha = float(cbf_alpha)
    P0 = np.zeros((E, 1 + k, 3))
    P0[:, :, :2] = np.asarray(x0).reshape(E, 1 + k, 2)
    P0[:, :, 2] = cfg.z_plane
    rec = set(int(r) for r in record)
    if plant == "quad":
        if quad_cls is None:
            from svg.quad import QuadSim as quad_cls
        sims = [quad_cls(cfg, record=(e in rec), **(quad_kw or {})) for e in range(E)]
        obs = [sims[e].reset(P0[e]) for e in range(E)]

        def get(key):
            return np.stack([o[key][0] for o in obs])
    else:
        from svg.kin import KinSim
        mode = "t0" if plant == "t0kin" else "t1"
        sim = KinSim(cfg, E=E, mode=mode, kv=kv_kin, record_envs=tuple(sorted(rec)))
        ob = sim.reset(P0)

        def get(key):
            return ob[key] if key != "t" else ob["t"]
    guide = make_guidance(guidance) if guidance is not None else None
    done = np.zeros(E, bool)
    s_win = np.zeros(E, bool)
    t_end = np.full(E, t_max)
    min_d2 = np.full(E, np.inf)
    min_d3 = np.full(E, np.inf)
    max_dz = np.zeros(E)
    eng_steps = np.zeros(E)
    n_steps_live = np.zeros(E)
    prev_rel = None
    n_steps = int(round(t_max / cfg.dt_ctrl))
    t0 = time.time()
    for step in range(n_steps):
        live = np.nonzero(~done)[0]
        if len(live) == 0:
            break
        pos_all, vel_all = get("pos"), get("vel")
        alive_all, arr_all = get("alive"), get("arrived")
        pos, vel = pos_all[live], vel_all[live]
        alive, arrived = alive_all[live], arr_all[live]
        # --- diagnostics on the current state (Striker in play, Guard alive)
        inplay = alive[:, 0] & ~arrived[:, 0]
        rel = pos[:, 1:] - pos[:, :1]                                                   # (L,k,3)
        if prev_rel is not None:
            pr = prev_rel[live]
            okG = alive[:, 1:] & inplay[:, None] & prev_alive[live][:, 1:]
            d2 = np.where(okG, seg_min(pr[..., :2], rel[..., :2]), np.inf).min(1)
            d3 = np.where(okG, seg_min(pr, rel), np.inf).min(1)
            min_d2[live] = np.minimum(min_d2[live], d2)
            min_d3[live] = np.minimum(min_d3[live], d3)
        act = alive & ~arrived
        dz = np.where(act, np.abs(pos[..., 2] - cfg.z_plane), 0.0).max(1)
        max_dz[live] = np.maximum(max_dz[live], np.where(inplay, dz, 0.0))
        prev_rel = np.zeros((E, k, 3)); prev_rel[live] = rel
        prev_alive = np.zeros((E, 1 + k), bool); prev_alive[live] = alive
        # --- strategy layer
        xy = pos[:, :, :2].reshape(len(live), -1).astype(np.float32)
        aG = alive[:, 1:]
        uS, uG = hj_commands(xy, aG, pol, cfg.v_s)
        if striker_pred > 0:
            xys = np.clip(pos[:, :, :2] + striker_pred * vel[:, :, :2], -cfg.half + 1e-3, cfg.half - 1e-3)
            uS, _ = hj_commands(xys.reshape(len(live), -1).astype(np.float32), aG, pol, cfg.v_s)
        if guard_pred > 0 or pol_guard is not None:
            xyp = pos[:, :, :2].copy()
            if guard_pred > 0:
                xyp[:, 0] += guard_pred * vel[:, 0, :2]
                if guard_pred_self:
                    xyp[:, 1:] += guard_pred * vel[:, 1:, :2]
                xyp = np.clip(xyp, -cfg.half + 1e-3, cfg.half - 1e-3)
            _, uG = hj_commands(xyp.reshape(len(live), -1).astype(np.float32), aG,
                                pol if pol_guard is None else pol_guard, cfg.v_s)
        if guide is not None:
            V = value_fn(xy, aG) if (guidance.gate_V and value_fn is not None) else None
            uG, eng = apply_guidance(guide, guidance, pos[:, :, :2], vel[:, :, :2], aG & inplay[:, None], uG, V)
            eng_steps[live] += eng.any(1)
            if guidance.z_match and plant == "quad":
                for j, e in enumerate(live):
                    sims[e].z_ref_override = {1 + i: float(pos[j, 0, 2]) for i in range(k) if eng[j, i]}
        n_steps_live[live] += 1
        u_s = np.zeros((len(live), 1, 3)); u_s[:, 0, :2] = uS
        u_g = np.zeros((len(live), k, 3)); u_g[:, :, :2] = uG
        active = alive & ~arrived
        if use_cbf:
            u_s = team_filter(u_s, pos[:, :1], active[:, :1], cfg, cfg.v_s, False)
            u_g = team_filter(u_g, pos[:, 1:], active[:, 1:], cfg, cfg.v_g, True)
        u = np.concatenate([u_s, u_g], 1)
        u[~active] = 0.0
        if plant == "quad":
            for j, e in enumerate(live):
                obs[e] = sims[e].step(u[j][None])
                d, w = outcome(obs[e]["alive"], obs[e]["arrived"], obs[e]["t"], cfg, 1)
                if d[0]:
                    done[e] = True
                    s_win[e] = bool(w[0])
                    t_end[e] = obs[e]["t"]
        else:
            ufull = np.zeros((E, 1 + k, 3)); ufull[live] = u
            ob = sim.step(ufull)
            d, w = outcome(ob["alive"], ob["arrived"], ob["t"], cfg, 1)
            newly = d & ~done
            s_win[newly] = w[newly]
            t_end[newly] = ob["t"]
            done |= d
            # freeze finished episodes (KinSim keeps stepping all envs)
            if newly.any():
                sim.alive[newly] = False
        if verbose and step % 100 == 0:
            print(f"[{plant} k={k}] t={step*cfg.dt_ctrl:.1f}s live={len(live)} wall={time.time()-t0:.0f}s", flush=True)
    if plant == "quad":
        cross = np.array([s.counters.cross[0] for s in sims])
        fg = np.array([s.counters.friendly_g[0] for s in sims])
        bd = np.array([s.counters.boundary_s[0] + s.counters.boundary_g[0] for s in sims])
    else:
        cross, fg = sim.counters.cross.copy(), sim.counters.friendly_g.copy()
        bd = sim.counters.boundary_s + sim.counters.boundary_g
        sims = sim
    return dict(s_win=s_win, t_end=t_end, min_d2=min_d2, min_d3=min_d3, max_dz=max_dz, n_cross=cross,
                n_friendly_g=fg, n_boundary=bd, eng_frac=eng_steps / np.maximum(n_steps_live, 1),
                sims=sims, cfg=cfg, wall=time.time() - t0)


def summarize(o, v0, o_t0, o_ref=None):
    """Agreement / win-rate summary of outcomes o (+1 Striker win, -1 Guard win) against sign V and T0."""
    pred = np.where(v0 <= 0, 1, -1)
    gV = pred == -1
    sV = pred == 1
    big = np.abs(v0) >= 0.2
    r = dict(n=int(len(o)),
             striker_win=float((o == 1).mean()),
             agree_t0=float((o == o_t0).mean()),
             agree_t0_absV_ge_0p2=float((o == o_t0)[big].mean()),
             agree_signV=float((o == pred).mean()),
             guard_win_given_V_guard=float((o[gV] == -1).mean()),
             striker_win_given_V_striker=float((o[sV] == 1).mean()),
             guard_win_given_T0_guard=float((o[o_t0 == -1] == -1).mean()),
             striker_win_given_T0_striker=float((o[o_t0 == 1] == 1).mean()),
             flips_GtoS=int(((o == 1) & (o_t0 == -1)).sum()),
             flips_StoG=int(((o == -1) & (o_t0 == 1)).sum()))
    if o_ref is not None:
        r["agree_ref"] = float((o == o_ref).mean())
    return r
