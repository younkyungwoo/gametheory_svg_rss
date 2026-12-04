"""Parameterized, stochastic scripted policy families for Strike vs Guard (F2).

Each family maps a normalized parameter vector theta in [0,1]^d to a policy.
Parameters may be given PER ENV (theta of shape (E, d)), so one batched
KinSim call can play a heterogeneous opponent *mixture* (PSRO meta-strategy):
each env samples a population member and gets that member's theta.

Striker family (Sec. III-A / V seeds of the abstract, Stage 0 of the report):
  split / concentrated penetration over entry axes (random axis = mixed strategy),
  feints (axis switch at a random time), dominance-bubble skirting (dash only
  along a straight path to a port point that avoids the union of Guard
  dominance regions Omega_G = {p : |p-pG| - dc - margin <= rho |p-pS|}, else
  stage + orbit to probe for gaps), critical-Guard sweeps (ram a Guard that is
  the sole blocker of a path, within budget B_S = N_S - M), evasion.
Guard family: layered interposition (inner/outer radii), coalition assignment
  (greedy singles + pair coalitions, with hysteresis), engagement only when the
  intercept is feasible and (optionally) head-on, redundancy-aware ramming
  (critical Guards are protected), leash (no pursuit), lead/prediction.
"""
from __future__ import annotations

import os

import numpy as np

from svg.config import GameConfig
from svg.policies_basic import intercept_point

F = np.float64


def unit(v, eps=1e-9):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def _lin(x, lo, hi):
    return lo + (hi - lo) * x


# Policy-level soft interior box. The within-team CBF acts on velocity commands
# (P0 level) and cannot absorb the quadrotor's momentum / attitude transients
# near walls, floor and ceiling, so the scripted layer keeps its own way-points
# inside this box and pushes back toward it (no game-rule change).
BOX_LO = np.array([-3.9, -3.9, 1.0])
BOX_HI = np.array([3.9, 3.9, 4.0])


def clip_box(q):
    return np.clip(q, BOX_LO, BOX_HI)


def keep_in(u, pos, gain=4.0):
    lo = gain * (BOX_LO - pos)          # positive where below the box
    hi = gain * (BOX_HI - pos)          # negative where above the box
    u = np.where(pos < BOX_LO, np.maximum(u, lo), u)
    u = np.where(pos > BOX_HI, np.minimum(u, hi), u)
    return u


# Momentum-aware boundary governor (local complement to the P0-level wall CBF,
# which lets a drone approach the floor at alpha*(z - margin) m/s, more than a
# maneuvering quadrotor can stop): per axis, the speed toward a bound is limited
# to the braking-with-delay profile v <= sqrt(2 a d + (a tau)^2) - a tau.
GOV_LO = np.array([-4.5, -4.5, 0.7])
GOV_HI = np.array([4.5, 4.5, 4.3])
GOV_A, GOV_TAU = 4.0, 0.2
# Switch (default on = original behavior). Off is meant for use with the braking constraint inside the
# shared filter (GameConfig.cbf_brake=True, svg/cbf.py), see n2_brake/. Set the module flag
# (policies.GOVERNOR_ON = False, read at call time, so MAPPO wrappers follow it too) or the
# environment variable SVG_F2_GOVERNOR=0 before import.
GOVERNOR_ON = os.environ.get("SVG_F2_GOVERNOR", "1") != "0"


def governor(u, pos):
    if not GOVERNOR_ON:
        return u
    at = GOV_A * GOV_TAU
    dlo = np.maximum(pos - GOV_LO, 0.0)
    dhi = np.maximum(GOV_HI - pos, 0.0)
    vlo = np.maximum(np.sqrt(2 * GOV_A * dlo + at * at) - at, 0.0)
    vhi = np.maximum(np.sqrt(2 * GOV_A * dhi + at * at) - at, 0.0)
    return np.minimum(np.maximum(u, -vlo), vhi)


# ------------------------------------------------------------------ Striker
S_PARAMS = [
    # name,        lo,    hi
    ("conc",       0.0,   1.0),    # 0 = split over own axes, 1 = all strikers on one axis
    ("axis_noise", 0.0,   np.pi),  # std of random azimuth offset (mixed strategy)
    ("elev",       0.0,   0.9),    # max |elevation| of entry axis (rad)
    ("p_feint",    0.0,   1.0),    # prob. each striker's first axis is a feint
    ("t_feint",    0.3,   3.0),    # feint switch time (s)
    ("feint_ang",  0.8,   3.14),   # feint switch angle (rad)
    ("r_stage",    1.8,   3.6),    # staging radius around the port (m)
    ("margin",    -0.2,   0.9),    # dominance-region safety margin (m)
    ("d_evade",    0.3,   3.0),    # evasion radius vs approaching Guards (m)
    ("p_ram",      0.0,   1.0),    # prob. the team uses critical-Guard sweeps
    ("orbit",      0.2,   1.0),    # orbit speed fraction while probing
    ("p_skirt",    0.0,   1.0),    # prob. a striker skirts bubbles (else direct penetration)
    ("patience",   0.3,  12.0),    # skirting strikers give up waiting and dash after this time (s)
]
G_PARAMS = [
    ("r_in",       0.3,   2.0),    # inner layer radius (m) (< r_port: inside the port)
    ("r_out",      2.0,   4.2),    # outer layer radius (m)
    ("frac_out",   0.0,   1.0),    # fraction of guards on the outer layer
    ("engage",     0.5,   4.0),    # engagement range (m)
    ("headon",    -1.0,   0.9),    # engage only if striker heading toward guard: cos >= headon
    ("p_pair",     0.0,   1.0),    # prob. of forming pair coalitions with spare guards
    ("hyst",       0.0,   2.0),    # assignment hysteresis (m)
    ("leash",      2.5,   6.5),    # max distance from port when not engaged (m)
    ("noise",      0.0,   1.0),    # zone azimuth randomization (mixed strategy)
    ("protect",    0.0,   1.0),    # prob. critical guards are protected (don't ram early)
    ("lead",       0.0,   0.8),    # prediction lead time for interposition (s)
    ("anticip",    0.0,   1.0),    # blend striker velocity with "heading to port at v_S" prediction
]
DS, DG = len(S_PARAMS), len(G_PARAMS)


def decode(theta, spec):
    theta = np.clip(np.atleast_2d(np.asarray(theta, F)), 0, 1)
    return {name: _lin(theta[:, k], lo, hi) for k, (name, lo, hi) in enumerate(spec)}


def _cand_dirs():
    d = []
    for el in (-0.45, 0.0, 0.45):
        for k in range(8):
            az = 2 * np.pi * k / 8 + (np.pi / 8 if el != 0 else 0)
            d.append([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    return np.array(d)


CAND = _cand_dirs()   # (24, 3)


def clearance(pS, pG, g_act, q, cfg: GameConfig, margin, K=8):
    """pS (E,n,3), pG (E,m,3), g_act (E,m), q (E,n,C,3) target points.
    Returns blockers (E,n,C,m) bool: guard m's dominance region intersects the
    straight segment pS -> q (Prop. 1 test with margin)."""
    lam = np.linspace(1.0 / K, 1.0, K)
    seg = q - pS[:, :, None, :]                                    # (E,n,C,3)
    L = np.linalg.norm(seg, axis=-1)                                # (E,n,C)
    pts = pS[:, :, None, None, :] + lam[None, None, None, :, None] * seg[:, :, :, None, :]  # (E,n,C,K,3)
    d = np.linalg.norm(pts[:, :, :, :, None, :] - pG[:, None, None, None, :, :], axis=-1)  # (E,n,C,K,m)
    rhs = cfg.rho * (lam[None, None, None, :] * L[..., None])     # (E,n,C,K)
    blk = (d - cfg.d_c - margin[:, None, None, None, None]) <= rhs[..., None]
    blk = blk.any(3) & g_act[:, None, None, :]
    return blk


class StrikerFamily:
    team = "S"

    def __init__(self, theta):
        self.theta = np.asarray(theta, F)

    def reset(self, E, rng):
        self.E, self.rng = E, rng
        th = self.theta if self.theta.ndim == 2 else np.broadcast_to(self.theta, (E, DS))
        self.p = decode(th, S_PARAMS)
        self.init = False

    def _first(self, obs, cfg):
        E, n = self.E, cfg.n_s
        rng, p = self.rng, self.p
        pc = cfg.port()
        rel = obs["pos"][:, :n] - pc
        az_own = np.arctan2(rel[..., 1], rel[..., 0])                    # (E,n)
        az_mean = np.arctan2(np.sin(az_own).mean(1), np.cos(az_own).mean(1))[:, None]
        dphi = np.angle(np.exp(1j * (az_mean - az_own)))
        az = az_own + p["conc"][:, None] * dphi + p["axis_noise"][:, None] * rng.standard_normal((E, n))
        el = p["elev"][:, None] * rng.uniform(-1, 1, (E, n))
        self.axis = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)
        sgn = rng.choice([-1.0, 1.0], (E, n))
        az2 = az + sgn * p["feint_ang"][:, None]
        self.real_axis = np.stack([np.cos(el) * np.cos(az2), np.cos(el) * np.sin(az2), np.sin(el)], -1)
        self.feint = rng.uniform(size=(E, n)) < p["p_feint"][:, None]
        self.t_switch = p["t_feint"][:, None] * rng.uniform(0.6, 1.4, (E, n))
        self.switched = np.zeros((E, n), bool)
        self.skirt = rng.uniform(size=(E, n)) < p["p_skirt"][:, None]
        self.team_ram = rng.uniform(size=E) < p["p_ram"]
        self.orbit_sign = rng.choice([-1.0, 1.0], (E, n))
        self.committed = np.zeros((E, n), bool)
        self.target = np.zeros((E, n, 3))
        self.ram_tgt = np.full((E, n), -1)
        self.rams_used = np.zeros(E, int)
        self.prev_alive = obs["alive"][:, :n].copy()
        self.k = 0
        self.mode = np.zeros((E, n), int)    # 0 stage, 1 orbit, 2 dash, 3 ram, 4 direct
        self.init = True

    def __call__(self, obs, cfg: GameConfig):
        if not self.init:
            self._first(obs, cfg)
        E, n, m = self.E, cfg.n_s, cfg.n_g
        p = self.p
        pc = cfg.port()
        pos, vel = obs["pos"], obs["vel"]
        act = obs["alive"] & ~obs["arrived"]
        pS, vS, pG, vG = pos[:, :n], vel[:, :n], pos[:, n:], vel[:, n:]
        sa, ga = act[:, :n], act[:, n:]
        t = obs["t"]

        # budget bookkeeping: a rammer that died spent one unit of budget
        died = self.prev_alive & ~obs["alive"][:, :n] & (self.ram_tgt >= 0)
        self.rams_used += died.sum(1)
        self.ram_tgt[died] = -1
        self.prev_alive = obs["alive"][:, :n].copy()

        # feints
        sw = self.feint & ~self.switched & (t >= self.t_switch)
        if sw.any():
            self.switched |= sw
            self.axis = np.where(sw[..., None], self.real_axis, self.axis)
            self.committed &= ~sw

        # candidate port points (+ own axis) and Prop.-1 clearance
        rp = cfg.r_port - 0.05
        dirs = np.concatenate([np.broadcast_to(CAND, (E, n) + CAND.shape), self.axis[:, :, None, :]], 2)
        q = pc + rp * dirs                                             # (E,n,C,3)
        recompute = (self.k % 2 == 0) or not hasattr(self, "blk")
        if recompute:
            self.blk = clearance(pS, pG, ga, q, cfg, p["margin"])     # (E,n,C,m)
        blk = self.blk
        nblk = blk.sum(-1)                                             # (E,n,C)
        clear = nblk == 0
        align = np.einsum("enck,enk->enc", dirs, self.axis)
        dist_q = np.linalg.norm(q - pS[:, :, None], axis=-1)
        score = np.where(clear, align - 0.15 * dist_q, -np.inf)
        best = score.argmax(-1)
        any_clear = clear.any(-1)
        best_q = np.take_along_axis(q, best[..., None, None], 2)[:, :, 0]

        # commitment (dash): keep target while it stays clear
        tgt_idx_clear = np.take_along_axis(clear, best[..., None], 2)[..., 0]
        start = self.skirt & any_clear & ~self.committed
        self.target = np.where(start[..., None], best_q, self.target)
        self.committed |= start
        # re-validate committed target against current guards (cheap: is it still among clear cands?)
        if self.committed.any():
            still = clearance(pS, pG, ga, self.target[:, :, None, :], cfg, p["margin"] - 0.25)[:, :, 0].sum(-1) == 0
            lost = self.committed & ~still
            # if lost but another clear candidate exists, switch target; else uncommit
            sw2 = lost & any_clear
            self.target = np.where(sw2[..., None], best_q, self.target)
            self.committed &= ~(lost & ~any_clear)

        u = np.zeros((E, n, 3))
        mode = np.zeros((E, n), int)

        # ---- direct penetration: (feinting strikers first fly to the feint staging
        # point, then) dash straight at the aim point of the (real) axis
        aim = pc + 0.6 * self.axis
        st_f = clip_box(pc + p["r_stage"][:, None, None] * self.axis)
        pre = self.feint & ~self.switched
        u_direct = np.where(pre[..., None],
                            unit(st_f - pS) * np.minimum(cfg.v_s, 3.0 * np.linalg.norm(st_f - pS, axis=-1))[..., None],
                            cfg.v_s * unit(aim - pS))

        # ---- staging / orbit
        st = clip_box(pc + p["r_stage"][:, None, None] * self.axis)
        to_st = st - pS
        d_st = np.linalg.norm(to_st, axis=-1)
        radial = unit(pS - pc)
        ez = np.array([0.0, 0.0, 1.0])
        tang = unit(np.cross(ez, radial)) * self.orbit_sign[..., None]
        r_now = np.linalg.norm(pS - pc, axis=-1)
        orbit_u = cfg.v_s * (p["orbit"][:, None, None] * tang
                             + 0.8 * unit(-radial) * np.clip(r_now - p["r_stage"][:, None], -1, 1)[..., None])
        orbiting = d_st < 0.6
        u_stage = np.where(orbiting[..., None], orbit_u, unit(to_st) * np.minimum(cfg.v_s, 3.0 * d_st)[..., None])
        # while orbiting, the axis follows the current azimuth (keep elevation)
        if orbiting.any():
            new_ax = unit(np.concatenate([radial[..., :2], self.axis[..., 2:3]], -1))
            self.axis = np.where((orbiting & self.skirt)[..., None], new_ax, self.axis)

        # evasion vs approaching guards (staging/orbit only)
        rel = pS[:, :, None] - pG[:, None]                              # (E,n,m,3)
        dsg = np.linalg.norm(rel, axis=-1)
        closing = -np.einsum("enmk,enmk->enm", rel, (vS[:, :, None] - vG[:, None])) / np.maximum(dsg, 1e-6)
        w = np.clip((p["d_evade"][:, None, None] - dsg) / np.maximum(p["d_evade"][:, None, None], 1e-6), 0, 1)
        w = w * ga[:, None] * (closing > 0)
        rep = (w[..., None] * unit(rel)).sum(2)
        u_stage = cfg.v_s * unit(u_stage / cfg.v_s + 1.5 * rep)

        # ---- dash
        u_dash = cfg.v_s * unit(self.target - pS)

        # ---- critical-guard sweep
        # sole-blocker guard for the best single-blocked candidate
        single = nblk == 1
        sc1 = np.where(single, align - 0.15 * dist_q, -np.inf)
        b1 = sc1.argmax(-1)
        has1 = single.any(-1)
        blk_b1 = np.take_along_axis(blk, b1[..., None, None], 2)[:, :, 0]   # (E,n,m)
        crit = np.where(has1, blk_b1.argmax(-1), -1)                    # (E,n)
        n_act_s = sa.sum(1)
        can_ram = self.team_ram & (self.rams_used < cfg.B_s) & (n_act_s > cfg.M)
        # keep existing ram target if still a live guard
        cur = self.ram_tgt
        cur_ok = (cur >= 0) & np.take_along_axis(ga, np.maximum(cur, 0), 1) & sa
        self.ram_tgt = np.where(cur_ok, cur, -1)
        need = can_ram & ~(self.ram_tgt >= 0).any(1) & (~any_clear | ~self.skirt).all(1)
        if need.any():
            dcrit = np.where((crit >= 0) & sa & ~self.committed,
                             np.take_along_axis(dsg, np.maximum(crit, 0)[..., None], 2)[..., 0], np.inf)
            # never pick the last free striker: require at least M others not ramming
            who = dcrit.argmin(1)
            ok = need & np.isfinite(dcrit.min(1))
            ee = np.nonzero(ok)[0]
            self.ram_tgt[ee, who[ee]] = crit[ee, who[ee]]
        ramming = (self.ram_tgt >= 0) & sa
        if ramming.any():
            gi = np.maximum(self.ram_tgt, 0)
            pg_t = np.take_along_axis(pG, gi[..., None].repeat(3, -1), 1)
            vg_t = np.take_along_axis(vG, gi[..., None].repeat(3, -1), 1)
            ip, _ = intercept_point(pg_t, vg_t, pS, cfg.v_s)
            u_ram = cfg.v_s * unit(ip - pS)
        else:
            u_ram = np.zeros_like(u)

        dash = self.skirt & self.committed
        impatient = self.skirt & ~self.committed & (t >= p["patience"][:, None])
        u = np.where((self.skirt & ~impatient)[..., None], u_stage, u_direct)
        mode = np.where(self.skirt, np.where(orbiting, 1, 0), 4)
        u = np.where(dash[..., None], u_dash, u)
        mode = np.where(dash, 2, mode)
        u = np.where(ramming[..., None], u_ram, u)
        mode = np.where(ramming, 3, mode)
        self.mode = mode
        self.k += 1
        u = np.where(ramming[..., None], u, keep_in(u, pS))
        u = governor(u, pS)
        n_u = np.linalg.norm(u, axis=-1, keepdims=True)
        u = u * np.minimum(1.0, cfg.v_s / np.maximum(n_u, 1e-9))
        return np.where(sa[..., None], u, 0.0)


# ------------------------------------------------------------------ Guard
class GuardFamily:
    team = "G"

    def __init__(self, theta):
        self.theta = np.asarray(theta, F)

    def reset(self, E, rng):
        self.E, self.rng = E, rng
        th = self.theta if self.theta.ndim == 2 else np.broadcast_to(self.theta, (E, DG))
        self.p = decode(th, G_PARAMS)
        self.init = False

    def _first(self, obs, cfg):
        E, m, rng, p = self.E, cfg.n_g, self.rng, self.p
        n_out = np.round(p["frac_out"] * m).astype(int)
        perm = np.argsort(rng.uniform(size=(E, m)), 1)
        rank = np.argsort(perm, 1)
        self.outer = rank < n_out[:, None]
        self.az0 = rng.uniform(0, 2 * np.pi, E) * p["noise"]
        self.pair = rng.uniform(size=E) < p["p_pair"]
        self.protect = rng.uniform(size=E) < p["protect"]
        self.prev = np.full((E, m), -1)
        self.role = np.zeros((E, m), int)     # 0 zone, 1 primary(critical), 2 secondary(redundant)
        self.engaged = np.zeros((E, m), bool)
        self.init = True

    def __call__(self, obs, cfg: GameConfig):
        if not self.init:
            self._first(obs, cfg)
        E, n, m = self.E, cfg.n_s, cfg.n_g
        p = self.p
        pc = cfg.port()
        pos, vel = obs["pos"], obs["vel"]
        act = obs["alive"] & ~obs["arrived"]
        pS, vS, pG, vG = pos[:, :n], vel[:, :n], pos[:, n:], vel[:, n:]
        sa, ga = act[:, :n], act[:, n:]

        r_layer = np.where(self.outer, p["r_out"][:, None], p["r_in"][:, None])       # (E,m)
        b = p["anticip"][:, None, None]
        vS = (1 - b) * vS + b * cfg.v_s * unit(pc - pS)          # predicted striker velocity
        pSp = pS + p["lead"][:, None, None] * vS
        radS = unit(pSp - pc)                                                           # (E,n,3)
        dS = np.linalg.norm(pSp - pc, axis=-1)                                          # (E,n)
        # interposition point of guard g on striker i's ray at g's layer radius
        r_gi = np.minimum(r_layer[:, :, None], np.maximum(dS[:, None, :] - 0.5, 0.25))  # (E,m,n)
        r_gi = np.minimum(r_gi, p["leash"][:, None, None])
        q_gi = pc + r_gi[..., None] * radS[:, None]                                     # (E,m,n,3)
        cost = np.linalg.norm(q_gi - pG[:, :, None], axis=-1)                           # (E,m,n)
        cost = cost - p["hyst"][:, None, None] * (self.prev[..., None] == np.arange(n)[None, None])
        BIG = 1e6
        cost = np.where(ga[:, :, None] & sa[:, None, :], cost, BIG)

        assign = np.full((E, m), -1)
        role = np.zeros((E, m), int)
        free_g = ga.copy()
        need_s = sa.copy()
        ar = np.arange(E)
        # primary assignment: greedy global min (one guard per striker)
        for _ in range(n):
            c = np.where(free_g[:, :, None] & need_s[:, None, :], cost, BIG)
            flat = c.reshape(E, -1).argmin(1)
            gi, si = flat // n, flat % n
            ok = c.reshape(E, -1)[ar, flat] < BIG
            assign[ar[ok], gi[ok]] = si[ok]
            role[ar[ok], gi[ok]] = 1
            free_g[ar[ok], gi[ok]] = False
            need_s[ar[ok], si[ok]] = False
        # pair coalitions: spare guards join the most threatening strikers
        if self.pair.any():
            thr_order = np.argsort(np.where(sa, dS, np.inf), 1)                          # nearest first
            for r in range(n):
                si = thr_order[:, r]
                okS = np.take_along_axis(sa, si[:, None], 1)[:, 0] & self.pair
                c = np.where(free_g, np.take_along_axis(cost, si[:, None, None].repeat(m, 1), 2)[..., 0], BIG)
                gi = c.argmin(1)
                ok = okS & (c[ar, gi] < BIG)
                assign[ar[ok], gi[ok]] = si[ok]
                role[ar[ok], gi[ok]] = 2
                free_g[ar[ok], gi[ok]] = False
        self.prev = assign.copy()
        self.role = role

        # target points
        si = np.maximum(assign, 0)
        q = np.take_along_axis(q_gi, si[:, :, None, None].repeat(3, -1), 2)[:, :, 0]    # (E,m,3)
        # secondary guards form a lateral wall next to the primary's ray point
        ez = np.array([0.0, 0.0, 1.0])
        radA = np.take_along_axis(radS, si[..., None].repeat(3, -1), 1)
        perp = unit(np.cross(ez, radA) + 1e-6)
        side = np.where(np.arange(m)[None] % 2 == 0, 1.0, -1.0)[..., None]
        q = np.where((role == 2)[..., None], q + 0.55 * side * perp, q)
        # zone defense for unassigned guards: inner sphere points
        k_idx = np.cumsum(~(assign >= 0) & ga, 1) - 1
        n_free = np.maximum((~(assign >= 0) & ga).sum(1), 1)
        az = self.az0[:, None] + 2 * np.pi * k_idx / n_free[:, None]
        zone = pc + p["r_in"][:, None, None] * np.stack([np.cos(az), np.sin(az), np.zeros_like(az)], -1)
        q = np.where((assign >= 0)[..., None], q, zone)
        q = clip_box(q)
        dq = q - pG
        u = unit(dq) * np.minimum(cfg.v_g, 4.0 * np.linalg.norm(dq, axis=-1))[..., None]

        # engagement (ramming) decision
        pSa = np.take_along_axis(pS, si[..., None].repeat(3, -1), 1)
        vSa = np.take_along_axis(vS, si[..., None].repeat(3, -1), 1)
        rel = pG - pSa
        d = np.linalg.norm(rel, axis=-1)
        sp = np.linalg.norm(vSa, axis=-1)
        cosang = np.einsum("emk,emk->em", vSa, unit(rel)) / np.maximum(sp, 1e-6)
        headon = (cosang >= p["headon"][:, None]) | (sp < 0.5)
        ip, tint = intercept_point(pSa, vSa, pG, cfg.v_g)
        feasible = (tint > 0) & (np.linalg.norm(ip - pc, axis=-1) < p["leash"][:, None] + 1.0)
        dport = np.linalg.norm(pSa - pc, axis=-1)
        last_ditch = (dport < cfg.r_port + 1.2) & (d < 1.5 * p["engage"][:, None])
        eng = (assign >= 0) & (d < p["engage"][:, None]) & headon & feasible
        critical = (role == 1) & self.protect[:, None]
        # count guards on that striker: a primary with a secondary partner is redundant
        partner = np.zeros((E, m), bool)
        for g in range(m):
            partner[:, g] = ((assign == assign[:, g:g + 1]) & (assign >= 0)).sum(1) > 1
        critical &= ~partner
        eng = np.where(critical, eng & (d < 1.0), eng) | ((assign >= 0) & last_ditch)
        u_ram = cfg.v_g * unit(np.where(feasible[..., None], ip, pSa) - pG)
        u = np.where(eng[..., None], u_ram, u)
        self.engaged = eng
        # leash: never pursue beyond leash when not engaged
        rg = np.linalg.norm(pG - pc, axis=-1)
        over = ~eng & (rg > p["leash"][:, None])
        u = np.where(over[..., None], cfg.v_g * unit(pc - pG), u)
        u = np.where(eng[..., None], u, keep_in(u, pG))
        u = governor(u, pG)
        n_u = np.linalg.norm(u, axis=-1, keepdims=True)
        u = u * np.minimum(1.0, cfg.v_g / np.maximum(n_u, 1e-9))
        return np.where(ga[..., None], u, 0.0)


# ------------------------------------------------------------------ seeds
def _th(spec, **kw):
    th = np.full(len(spec), 0.5)
    names = [s[0] for s in spec]
    for k, v in kw.items():
        lo, hi = spec[names.index(k)][1:]
        th[names.index(k)] = (v - lo) / (hi - lo)
    return np.clip(th, 0, 1)


STRIKER_SEEDS = {
    "direct_split": _th(S_PARAMS, conc=0.0, axis_noise=0.3, elev=0.2, p_feint=0.0, p_ram=0.0, p_skirt=0.0),
    # (feint_split: fly to a staging point on a feint axis, switch axis, dash)
    "feint_split": _th(S_PARAMS, conc=0.0, axis_noise=0.5, elev=0.4, p_feint=0.9, t_feint=0.7, feint_ang=2.2,
                       r_stage=3.0, p_ram=0.0, p_skirt=0.0),
    "bubble_skirt": _th(S_PARAMS, conc=0.2, axis_noise=0.8, elev=0.4, p_feint=0.3, t_feint=1.5, r_stage=3.2,
                        margin=0.1, d_evade=1.5, p_ram=0.0, orbit=0.8, p_skirt=1.0,
                        patience=3.0),
    "sweeper": _th(S_PARAMS, conc=0.5, axis_noise=0.6, elev=0.3, p_feint=0.2, r_stage=3.0, margin=0.3,
                   d_evade=1.2, p_ram=1.0, orbit=0.7, p_skirt=1.0, patience=5.0),
}
GUARD_SEEDS = {
    "layered": _th(G_PARAMS, r_in=1.4, r_out=3.0, frac_out=0.4, engage=1.8, headon=0.3, p_pair=0.0, hyst=0.5,
                   leash=3.8, noise=0.5, protect=0.0, lead=0.2),
    "coalition": _th(G_PARAMS, r_in=1.5, r_out=2.6, frac_out=0.6, engage=2.2, headon=0.0, p_pair=1.0, hyst=0.8,
                     leash=4.0, noise=0.5, protect=1.0, lead=0.3),
    "interceptor": _th(G_PARAMS, r_in=2.0, r_out=3.8, frac_out=0.8, engage=3.5, headon=-0.5, p_pair=0.5,
                       hyst=0.3, leash=5.5, noise=0.5, protect=0.0, lead=0.5),
    "goal_tender": _th(G_PARAMS, r_in=0.6, r_out=2.2, frac_out=0.2, engage=1.4, headon=0.0, p_pair=1.0,
                       hyst=0.5, leash=3.0, noise=0.5, protect=1.0, lead=0.1),
}
