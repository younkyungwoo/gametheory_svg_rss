"""Robust opponent constraints for the safety layer (abstract Sec. "Safety Layer for
Adversarial Swarms": Table of collision types, Eq. robust, engagement mask).

The within-team filter (svg/cbf.py::team_filter) protects teammates, walls and the
speed limit. This module adds one robust constraint per NON-ENGAGED own--opponent
edge (eps_ik = 0); engaged edges (eps_ik = 1, terminal guidance authorized by the
strategy layer) carry no constraint. The constraints enter the same Dykstra QP
through team_filter(..., extra=(A, b)) as halfspaces a . u_i >= b in the agent's own
velocity command u_i.

Robustness follows Eq. robust: for a control-affine opponent x_k' = f(x_k) + g(x_k) d_k
with ||d_k|| <= dbar,
    inf_d grad_{x_k} h (f + g d_k) = grad_{x_k} h f - dbar ||g^T grad_{x_k} h^T||,
so the robust condition stays linear in our own control with a constant offset.
kappa in [0, 1] scales the capability set D (trust-based CBF style):

(a) T0 form (opponent = single integrator, d_k = its velocity, dbar = kappa * v_opp)
        h_ik = ||p_i - p_k|| - D,  n = (p_i - p_k)/||p_i - p_k||
        h' = n.(u_i - d_k)  ->  inf = n.u_i - kappa v_opp
        constraint:  n . u_i >= kappa v_opp - alpha_0 h_ik
    kappa = 0: opponents treated as static obstacles.

(b) T1 form (opponent = double integrator with MEASURED velocity v_k, d_k = its
    acceleration, dbar = kappa * a_opp; own acceleration from the velocity-tracking
    loop a_i = kv (u_i - v_i)). Braking-distance barrier (Wang, Ames, Egerstedt 2017):
        s = n.(v_i - v_k)  (separation rate, < 0 when closing)
        h_ik = s + sqrt(2 abar (||p_i - p_k|| - D)),  abar = max(beta a_own - kappa a_opp, abar_min)
    i.e. the closing speed must be one we can cancel before reaching D while the
    opponent pushes at kappa a_opp. With f = (v_k, 0), g = (0, I) and
    grad_{v_k} h = -n, ||g^T grad h|| = 1, so the worst case of -n.d_k is -kappa a_opp:
        h' = n.(a_i - d_k) + (|w|^2 - s^2)/rho + abar s / sqrt(2 abar (rho - D))
        constraint: kv n.u_i >= kv n.v_i + kappa a_opp - (|w|^2 - s^2)/rho
                                  - abar s / sqrt(2 abar (rho - D)) - alpha_1 h_ik
    kappa = 0: opponents keep their current velocity (velocity-obstacle-like).
    On h = 0 the condition asks for n.a_i >= kappa a_opp + abar - (centripetal term), so the
    barrier is robustly invariant (for this accel-only model) iff kappa a_opp + abar <= a_own;
    beta = 0.9 keeps a 10 % acceleration margin. The opponent's speed cap is NOT in the
    control-affine model (conservative); our own speed cap is (speed ball), and it is what
    empties the set for a slower agent fleeing a faster one. When kappa a_opp > beta a_own -
    abar_min the set is empty in the head-on direction (reported as infeasibility, below).

Infeasibility handling (walls have priority over opponents, Table of collision types:
boundary exits are pure losses). Each robust right-hand side is clipped to what a single
constraint can reach inside the admissible command set: speed ball, wall box (P0 wall
CBF bounds of team_filter intersected with the momentum-aware braking governor used by
all F2 policies) and, for T1, the acceleration limit n.u_i <= n.v_i + a_own/kv; minus a
margin. After the QP, agents with a binding robust constraint are clipped to the wall
box. A clipped constraint means "this edge alone has no robust solution": the
filter then flees at the best achievable rate. Joint infeasibility (several
opponents, walls, teammates) shows up as residual violation after the Dykstra
iterations. Both are counted by RobustFilter (slack / infeasibility rates).
`robust_set_empty` is an offline exact-enough check (Dykstra to convergence on the
robust halfspaces + speed ball [+ acceleration ball]).

RobustFilter is a drop-in svg.runner.run_match filter_fn:
    filt = RobustFilter(cfg, team="G", form="t1", kappa=0.5, eng_G=fn)
    run_match(sim, pol_s, pol_g, cfg, p0, filter_fn=filt)
eng_G(obs) -> (E, n_g, n_s) bool and eng_S(obs) -> (E, n_s, n_g) bool give the
engagement flags eps (True = engaged = no constraint). kappa=None computes the
flags and diagnostics but adds no constraint (baseline).
"""
from __future__ import annotations

import numpy as np

from .cbf import team_filter
from .config import GameConfig

BIG = 1e9


def _edges(p_own, p_opp):
    r = p_own[:, :, None, :] - p_opp[:, None, :, :]            # (E,n,m,3) opponent -> own
    rho = np.linalg.norm(r, axis=-1)
    nvec = r / np.maximum(rho, 1e-9)[..., None]
    return r, rho, nvec


def robust_t0(p_own, p_opp, kappa, v_opp, D=0.6, alpha=4.0):
    """T0 form. Returns (A (E,n,m,3), b (E,n,m), h (E,n,m)); constraint A.u >= b."""
    _, rho, nvec = _edges(p_own, p_opp)
    h = rho - D
    b = kappa * v_opp - alpha * h
    return nvec, b, h


def robust_t1(p_own, v_own, p_opp, v_opp, kappa, a_opp, a_own=20.0, D=0.6, alpha=4.0, kv=5.5,
              abar_min=1.0, beta=0.9, eps_d=0.02):
    """T1 braking-distance form. Returns (A, b, h, abar); constraint A.u >= b."""
    _, rho, nvec = _edges(p_own, p_opp)
    w = v_own[:, :, None, :] - v_opp[:, None, :, :]
    s = np.einsum("enmk,enmk->enm", nvec, w)
    w2 = np.einsum("enmk,enmk->enm", w, w)
    abar = max(beta * a_own - kappa * a_opp, abar_min)
    dd = np.maximum(rho - D, eps_d)
    root = np.sqrt(2.0 * abar * dd)
    h = s + np.sqrt(2.0 * abar * np.maximum(rho - D, 0.0))
    tang = (w2 - s * s) / np.maximum(rho, 1e-3)               # centripetal term (>= 0)
    req_acc = kappa * a_opp - tang - abar * s / root - alpha * h   # required n . a_i
    nv = np.einsum("enmk,enk->enm", nvec, v_own)
    b = nv + req_acc / kv
    return nvec, b, h, abar


# Momentum-aware wall governor (same profile and, for the default arena, the same bounds as
# f2_psro.policies.governor, which every F2 policy applies to its nominal command): the speed
# toward a bound is limited to sqrt(2 a d + (a tau)^2) - a tau. Bounds: 0.5 m inside the side
# walls, 0.7 m from floor and ceiling.
GOV_A, GOV_TAU, GOV_SIDE, GOV_ZM = 4.0, 0.2, 0.5, 0.7


def wall_box(pos, cfg: GameConfig):
    """Per-axis admissible velocity box (lo, hi), each (E,n,3): the P0 wall CBF bounds of
    team_filter intersected with the braking governor. Walls have priority over opponents."""
    h_ = cfg.half - cfg.cbf_wall_margin
    lo_p = np.array([-h_, -h_, cfg.cbf_wall_margin])
    hi_p = np.array([h_, h_, cfg.arena_h - cfg.cbf_wall_margin])
    lo = -cfg.cbf_alpha * (pos - lo_p)
    hi = cfg.cbf_alpha * (hi_p - pos)
    g_lo = np.array([-cfg.half + GOV_SIDE, -cfg.half + GOV_SIDE, GOV_ZM])
    g_hi = np.array([cfg.half - GOV_SIDE, cfg.half - GOV_SIDE, cfg.arena_h - GOV_ZM])
    at = GOV_A * GOV_TAU
    vlo = np.maximum(np.sqrt(2 * GOV_A * np.maximum(pos - g_lo, 0.0) + at * at) - at, 0.0)
    vhi = np.maximum(np.sqrt(2 * GOV_A * np.maximum(g_hi - pos, 0.0) + at * at) - at, 0.0)
    lo = np.maximum(lo, -vlo)
    hi = np.minimum(hi, vhi)
    if cfg.planar:
        lo[..., 2] = 0.0; hi[..., 2] = 0.0
    return np.minimum(lo, hi), hi


def reach_bound(nvec, v_own, vmax, form, box=None, a_own=20.0, kv=5.5, n_bis=30):
    """max n.u over {|u| <= vmax} [ & box lo <= u <= hi ] [ & n.u <= n.v + a_own/kv for T1 ]
    per edge (E,n,m). With the box the maximizer is u = clip(lam n, lo, hi) (KKT), lam by bisection."""
    if box is None:
        r = np.full(nvec.shape[:-1], float(vmax))
    else:
        lo, hi = box[0][:, :, None, :], box[1][:, :, None, :]
        u_inf = np.where(nvec > 0, hi, np.where(nvec < 0, lo, np.clip(0.0, lo, hi)))
        lam_lo = np.zeros(nvec.shape[:-1]); lam_hi = np.full(nvec.shape[:-1], 2.0 * vmax)
        for _ in range(n_bis):
            mid = 0.5 * (lam_lo + lam_hi)
            nrm = np.linalg.norm(np.clip(mid[..., None] * nvec, lo, hi), axis=-1)
            big = nrm > vmax
            lam_hi = np.where(big, mid, lam_hi); lam_lo = np.where(big, lam_lo, mid)
        u_b = np.clip(lam_lo[..., None] * nvec, lo, hi)
        ball_ok = np.linalg.norm(u_inf, axis=-1) <= vmax
        r = np.where(ball_ok, np.einsum("enmk,enmk->enm", nvec, u_inf), np.einsum("enmk,enmk->enm", nvec, u_b))
    if form == "t0":
        return r
    nv = np.einsum("enmk,enk->enm", nvec, v_own)
    return np.minimum(r, nv + a_own / kv)


def robust_set_empty(A, b, valid, vmax, v_now=None, r_acc=None, iters=400, tol=2e-3):
    """Offline feasibility of {u : A_k.u >= b_k (valid k), |u| <= vmax [, |u - v_now| <= r_acc]}.
    A (B,K,3) unit rows, b (B,K), valid (B,K). Returns (empty (B,) bool, max violation (B,)).
    Dykstra's projection of 0 onto the intersection; a nonzero residual after convergence
    means the intersection is empty."""
    B, K, _ = A.shape
    b = np.where(valid, b, -BIG)
    sets = K + 1 + (1 if r_acc is not None else 0)
    u = np.zeros((B, 3))
    y = np.zeros((B, sets, 3))
    for _ in range(iters):
        for k in range(sets):
            wv = u + y[:, k]
            if k < K:
                viol = b[:, k] - np.einsum("bd,bd->b", A[:, k], wv)
                p = wv + np.maximum(viol, 0.0)[:, None] * A[:, k]
            elif k == K:
                nrm = np.linalg.norm(wv, axis=-1, keepdims=True)
                p = wv * np.minimum(1.0, vmax / np.maximum(nrm, 1e-9))
            else:
                d = wv - v_now
                nrm = np.linalg.norm(d, axis=-1, keepdims=True)
                p = v_now + d * np.minimum(1.0, r_acc / np.maximum(nrm, 1e-9))
            y[:, k] = wv - p
            u = p
    viol = np.max(np.where(valid, b - np.einsum("bkd,bd->bk", A, u), -BIG), axis=1) if K else np.zeros(B)
    viol = np.maximum(viol, 0.0)
    over = np.linalg.norm(u, axis=-1) - vmax
    if r_acc is not None:
        over = np.maximum(over, np.linalg.norm(u - v_now, axis=-1) - r_acc)
    viol = np.maximum(viol, np.maximum(over, 0.0))
    return viol > tol, viol


# ------------------------------------------------------------------ engagement flags
def guard_family_engagement(pol, n_s):
    """F2 GuardFamily: Guard g is engaged with Striker i iff it is ramming it
    (pol.engaged[g] and pol.prev[g] == i). Read-only use of the policy's state."""
    def fn(obs):
        E = obs["pos"].shape[0]
        eng = getattr(pol, "engaged", None)
        if eng is None:
            return np.zeros((E, obs["pos"].shape[1] - n_s, n_s), bool)
        return eng[:, :, None] & (pol.prev[:, :, None] == np.arange(n_s)[None, None])
    return fn


def guard_family_assignment(pol, n_s):
    """F2 GuardFamily, strategic-layer flags: Guard g is engaged with the Striker it is
    assigned to by the coalition assignment (pol.prev[g] == i), or ramming it."""
    def fn(obs):
        E = obs["pos"].shape[0]
        prev = getattr(pol, "prev", None)
        if prev is None:
            return np.zeros((E, obs["pos"].shape[1] - n_s, n_s), bool)
        return prev[:, :, None] == np.arange(n_s)[None, None]
    return fn


def striker_family_engagement(pol, n_g):
    """F2 StrikerFamily: Striker i is engaged with Guard k iff it is sweeping (ramming) it."""
    def fn(obs):
        E, N = obs["pos"].shape[:2]
        n_s = N - n_g
        mode = getattr(pol, "mode", None)
        if mode is None or not hasattr(pol, "ram_tgt"):
            return np.zeros((E, n_s, n_g), bool)
        return ((mode == 3) & (pol.ram_tgt >= 0))[:, :, None] & (pol.ram_tgt[:, :, None] == np.arange(n_g)[None, None])
    return fn


# ------------------------------------------------------------------ filter
class RobustFilter:
    """filter_fn for svg.runner.run_match: team filter + robust constraints on the
    non-engaged opponent edges of `team` ("G", "S" or "both").

    Diagnostics (per env, accumulated over active agent-steps of the filtered team):
      steps      active agent-steps
      n_edges    constrained (non-engaged) edges summed over agent-steps
      clipped    agent-steps with >= 1 robust constraint unreachable on its own
      slack      agent-steps whose filtered command violates a robust constraint by > 0.05 m/s
      active     agent-steps with >= 1 robust constraint binding/violated at the nominal command
      dv_rob     sum of |f - u_nom| over agent-steps that had a binding robust constraint
    and the per-step engagement masks (for classifying collisions afterwards)."""

    def __init__(self, cfg: GameConfig, team="G", form="t1", kappa=0.5, eng_G=None, eng_S=None,
                 D=0.6, alpha0=4.0, alpha1=4.0, kv=5.5, abar_min=1.0, beta=0.9, margin=0.05, iters=25,
                 record_masks=True):
        self.cfg, self.team, self.form, self.kappa = cfg, team, form, kappa
        self.eng_G, self.eng_S = eng_G, eng_S
        self.D, self.alpha0, self.alpha1, self.kv, self.abar_min, self.beta = D, alpha0, alpha1, kv, abar_min, beta
        self.margin, self.iters, self.record_masks = margin, iters, record_masks
        self.masks_G, self.masks_S, self.t = [], [], []
        self.diag = None

    def _init_diag(self, E):
        self.diag = {f"{t}_{k}": np.zeros(E) for t in ("G", "S")
                     for k in ("steps", "n_edges", "clipped", "slack", "active", "dv_rob")}

    def _constraints(self, own, opp, obs, active, eps, vmax_own, v_opp_max, a_opp, a_own):
        cfg, n_s = self.cfg, self.cfg.n_s
        pos, vel = obs["pos"], obs["vel"]
        p_own, v_own = pos[:, own], vel[:, own]
        p_opp, v_opp = pos[:, opp], vel[:, opp]
        if self.form == "t0":
            A, b, h = robust_t0(p_own, p_opp, self.kappa, v_opp_max, self.D, self.alpha0)
        else:
            A, b, h, _ = robust_t1(p_own, v_own, p_opp, v_opp, self.kappa, a_opp, a_own, self.D,
                                   self.alpha1, self.kv, self.abar_min, self.beta)
        act_own, act_opp = active[:, own], active[:, opp]
        valid = act_own[:, :, None] & act_opp[:, None, :] & ~eps
        box = wall_box(p_own, cfg)
        reach = reach_bound(A, v_own, vmax_own, self.form, box, a_own, self.kv) - self.margin
        clipped = valid & (b > reach)
        b = np.minimum(b, reach)
        A = np.where(valid[..., None], A, 0.0)
        b = np.where(valid, b, -BIG)
        return A, b, valid, clipped, box

    def _apply(self, tag, u, p, act, vmax, is_guard, cons):
        if cons is None:
            return team_filter(u, p, act, self.cfg, vmax, is_guard, iters=self.iters)
        A, b, valid, clipped, box = cons
        f = team_filter(u, p, act, self.cfg, vmax, is_guard, iters=self.iters, extra=(A, b))
        res_u = np.where(valid, b - np.einsum("enmk,enk->enm", A, u), -BIG).max(2)
        bind = (res_u > 0.0) & act
        # walls keep priority: agents with a binding robust constraint are clipped to the
        # momentum-aware wall box (a pinned agent then violates the robust constraint = slack)
        f = np.where(bind[..., None], np.clip(f, box[0], box[1]), f)
        d = self.diag
        live = act
        d[f"{tag}_steps"] += live.sum(1)
        d[f"{tag}_n_edges"] += (valid.sum(2) * live).sum(1)
        d[f"{tag}_clipped"] += (clipped.any(2) & live).sum(1)
        res_f = np.where(valid, b - np.einsum("enmk,enk->enm", A, f), -BIG).max(2)
        d[f"{tag}_slack"] += ((res_f > 0.05) & live).sum(1)
        d[f"{tag}_active"] += bind.sum(1)
        d[f"{tag}_dv_rob"] += (np.linalg.norm(f - u, axis=-1) * bind).sum(1)
        return f

    def __call__(self, u_s, u_g, obs, active, cfg):
        E, N = active.shape
        n_s = cfg.n_s
        if self.diag is None:
            self._init_diag(E)
        S, G = slice(0, n_s), slice(n_s, N)
        epsG = self.eng_G(obs) if self.eng_G else np.zeros((E, N - n_s, n_s), bool)
        epsS = self.eng_S(obs) if self.eng_S else np.zeros((E, n_s, N - n_s), bool)
        if self.record_masks:
            self.masks_G.append(epsG.copy()); self.masks_S.append(epsS.copy()); self.t.append(obs["t"])
        on = self.kappa is not None
        consG = consS = None
        if on and self.team in ("G", "both"):
            consG = self._constraints(G, S, obs, active, epsG, cfg.v_g, cfg.v_s, cfg.a_s, cfg.a_g)
        if on and self.team in ("S", "both"):
            consS = self._constraints(S, G, obs, active, epsS, cfg.v_s, cfg.v_g, cfg.a_g, cfg.a_s)
        f_s = self._apply("S", u_s, obs["pos"][:, S], active[:, S], cfg.v_s, False, consS)
        f_g = self._apply("G", u_g, obs["pos"][:, G], active[:, G], cfg.v_g, True, consG)
        return f_s, f_g

    def engaged_at(self, t, e, team, own, opp, window=5):
        """Was edge (own, opp) of `team` engaged at time t (any of the last `window` control steps)?"""
        k = int(np.ceil(t / self.cfg.dt_ctrl - 1e-6)) - 1
        k = min(max(k, 0), len(self.t) - 1)
        M = self.masks_G if team == "G" else self.masks_S
        return bool(any(M[j][e, own, opp] for j in range(max(0, k - window + 1), k + 1)))
