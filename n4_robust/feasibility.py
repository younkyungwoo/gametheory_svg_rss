"""Study 1: when can robust safety exist? (abstract, "When robust safety cannot exist").

Part A, pointwise: fraction of sampled agent-states whose robust constraint set is EMPTY,
  {u : robust opponent halfspaces (all opponent edges, no engagement)} & speed ball
  [& acceleration ball |u - v| <= a/kv for T1] [& wall box], for Guards (vs Strikers) and
  Strikers (vs Guards), T0 and T1 forms, kappa in [0, 1]. Samples:
   - single: one opponent in open space, rho - D ~ U[0, 3] m, velocities uniform in the
     speed balls (T1); plus the h = 0 slice (agent exactly on the boundary of its safe set),
     which decides robust control invariance of {h >= 0};
   - onpolicy: all agents of sigma_S* vs sigma_G* KinSim matches (every 4th control step).
  Exactness of the Dykstra emptiness test is checked against SLSQP on a subset.
Part B, closed loop (invariance): one filtered agent against 1 or several pursuers whose
  capability is exactly the modelled set D (T0: single integrators at speed kappa*v_opp;
  T1: speed v_opp, acceleration kappa*a_opp; intercept guidance), 10 s horizon:
   - open: 200 m cube (no walls in reach within 10 s), zero nominal command (the filter alone must
     keep the agent safe) -> tests robust invariance of {h >= 0} in open space;
   - arena: the 10x10x5 m arena, nominal = hold the start position -> walls and corners.
  Reports capture (interdiction) and boundary-exit rates.
Run: python -m n4_robust.feasibility --workers 8
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import multiprocessing as mp
import time
from dataclasses import replace

import numpy as np

from svg.config import GameConfig
from svg.kin import KinSim
from svg.cbf import team_filter
from svg.runner import sample_init
from svg.policies_basic import intercept_point
from svg.robust_cbf import robust_t0, robust_t1, robust_set_empty, wall_box, RobustFilter

from .common import OUT, sigma_specs, make_pol

KAPPAS = np.round(np.linspace(0, 1, 21), 3)
D, ALPHA, KV, ABAR_MIN, BETA = 0.6, 4.0, 5.5, 1.0, 0.9


# ---------------------------------------------------------------- samples
def sample_single(n, team, rng, cfg):
    """One own agent at the arena center, one opponent at rho = D + U[0,3] in a random direction."""
    v_own, v_opp = (cfg.v_g, cfg.v_s) if team == "G" else (cfg.v_s, cfg.v_g)
    def ball(r, k):
        x = rng.standard_normal((k, 3)); x /= np.linalg.norm(x, axis=1, keepdims=True)
        return x * (r * rng.uniform(size=(k, 1)) ** (1 / 3))
    p_own = np.tile(cfg.port(), (n, 1))
    d = rng.standard_normal((n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    rho = D + rng.uniform(0, 3.0, n)
    p_opp = p_own + rho[:, None] * d
    return p_own[:, None], ball(v_own, n)[:, None], p_opp[:, None], ball(v_opp, n)[:, None], np.ones((n, 1, 1), bool)


def onpolicy_states(seed, E=96, every=4):
    cfg = GameConfig()
    specS, specG, _ = sigma_specs()
    rng = np.random.default_rng(seed)
    p0 = sample_init(cfg, E, rng)
    sim = KinSim(cfg, E)
    obs = sim.reset(p0)
    polS = make_pol(specS, E, np.random.default_rng(seed + 1)); polG = make_pol(specG, E, np.random.default_rng(seed + 2))
    polS.reset(E, rng); polG.reset(E, rng)
    n_s = cfg.n_s
    P, V, A = [], [], []
    for k in range(int(cfg.t_max / cfg.dt_ctrl)):
        act = obs["alive"] & ~obs["arrived"]
        if k % every == 0:
            keep = act[:, :n_s].any(1) & act[:, n_s:].any(1)
            P.append(obs["pos"][keep]); V.append(obs["vel"][keep]); A.append(act[keep])
        us = polS(obs, cfg); ug = polG(obs, cfg)
        fs = team_filter(us, obs["pos"][:, :n_s], act[:, :n_s], cfg, cfg.v_s, False)
        fg = team_filter(ug, obs["pos"][:, n_s:], act[:, n_s:], cfg, cfg.v_g, True)
        u = np.concatenate([fs, fg], 1); u[~act] = 0
        obs = sim.step(u)
        if not (act[:, :n_s].any(1) & ~obs["arrived"][:, :n_s].any(1)).any():
            break
    return np.concatenate(P), np.concatenate(V), np.concatenate(A)


def split_team(P, V, Act, team, cfg):
    n_s = cfg.n_s
    own, opp = (slice(n_s, None), slice(0, n_s)) if team == "G" else (slice(0, n_s), slice(n_s, None))
    p_own, v_own, a_own = P[:, own], V[:, own], Act[:, own]
    p_opp, v_opp, a_opp = P[:, opp], V[:, opp], Act[:, opp]
    valid = a_own[:, :, None] & a_opp[:, None, :]
    return p_own, v_own, p_opp, v_opp, valid, a_own


# ---------------------------------------------------------------- emptiness
def empty_rate(p_own, v_own, p_opp, v_opp, valid, own_act, team, form, kappa, cfg, walls=False):
    """Returns (fraction of active own agents with an empty robust set, mean max-violation)."""
    vmax, vopp, a_opp, a_own = (cfg.v_g, cfg.v_s, cfg.a_s, cfg.a_g) if team == "G" else (cfg.v_s, cfg.v_g, cfg.a_g, cfg.a_s)
    if form == "t0":
        A, b, _ = robust_t0(p_own, p_opp, kappa, vopp, D, ALPHA)
    else:
        A, b, _, _ = robust_t1(p_own, v_own, p_opp, v_opp, kappa, a_opp, a_own, D, ALPHA, KV, ABAR_MIN, BETA)
    B, n, m = b.shape
    A = A.reshape(B * n, m, 3); b = b.reshape(B * n, m); vv = valid.reshape(B * n, m)
    if walls:
        lo, hi = wall_box(p_own, cfg)
        lo = lo.reshape(B * n, 3); hi = hi.reshape(B * n, 3)
        I = np.eye(3)
        Aw = np.concatenate([np.broadcast_to(I, (B * n, 3, 3)), np.broadcast_to(-I, (B * n, 3, 3))], 1)
        bw = np.concatenate([lo, -hi], 1)
        A = np.concatenate([A, Aw], 1); b = np.concatenate([b, bw], 1)
        vv = np.concatenate([vv, np.ones((B * n, 6), bool)], 1)
    act = own_act.reshape(B * n)
    kw = {}
    if form == "t1":
        kw = dict(v_now=v_own.reshape(B * n, 3), r_acc=a_own / KV)
    emp, viol = robust_set_empty(A[act], b[act], vv[act], vmax, **{k: v[act] if k == "v_now" else v for k, v in kw.items()})
    return float(emp.mean()), float(viol.mean()), emp


def slsqp_check(A, b, valid, vmax, v_now=None, r_acc=None):
    """Exact-ish max-slack t* = max_u min_k (a_k.u - b_k) s.t. balls; empty iff t* < 0."""
    from scipy.optimize import minimize
    out = []
    for i in range(len(b)):
        Ai, bi = A[i][valid[i]], b[i][valid[i]]
        cons = [{"type": "ineq", "fun": lambda x, Ai=Ai, bi=bi: Ai @ x[:3] - bi - x[3]},
                {"type": "ineq", "fun": lambda x: vmax ** 2 - x[:3] @ x[:3]}]
        if v_now is not None:
            cons.append({"type": "ineq", "fun": lambda x, c=v_now[i]: r_acc ** 2 - (x[:3] - c) @ (x[:3] - c)})
        best = -np.inf
        for x0 in (np.zeros(4), np.r_[0.5 * vmax * (Ai.mean(0) if len(Ai) else np.zeros(3)), 0.0]):
            r = minimize(lambda x: -x[3], x0, constraints=cons, method="SLSQP", options=dict(maxiter=200, ftol=1e-9))
            if r.success or True:
                ok = all(c["fun"](r.x).min() >= -1e-6 if np.ndim(c["fun"](r.x)) else c["fun"](r.x) >= -1e-6 for c in cons[1:])
                if ok:
                    best = max(best, r.x[3])
        out.append(best)
    return np.array(out)


def part_a_task(args):
    kind, team, form, walls, seed = args
    cfg = GameConfig()
    if kind == "single":
        rng = np.random.default_rng(seed)
        p_own, v_own, p_opp, v_opp, valid = sample_single(4000, team, rng, cfg)
        own_act = np.ones(p_own.shape[:2], bool)
    else:
        P, V, Act = onpolicy_states(seed)
        p_own, v_own, p_opp, v_opp, valid, own_act = split_team(P, V, Act, team, cfg)
    res = {}
    for kp in KAPPAS:
        r, viol, _ = empty_rate(p_own, v_own, p_opp, v_opp, valid, own_act, team, form, kp, cfg, walls)
        res[float(kp)] = r
    return dict(kind=kind, team=team, form=form, walls=walls, seed=seed, rate=res, n=int(own_act.sum()))


def boundary_task(args):
    """h = 0 slice, single opponent, open space: own agent exactly on the boundary of the safe
    set ({rho = D} for T0; closing at the maximal admissible speed for T1)."""
    team, form, seed = args
    cfg = GameConfig()
    rng = np.random.default_rng(seed)
    n = 4000
    p_own, v_own, p_opp, v_opp, valid = sample_single(n, team, rng, cfg)
    own_act = np.ones((n, 1), bool)
    vmax, vopp, a_opp, a_own = (cfg.v_g, cfg.v_s, cfg.a_s, cfg.a_g) if team == "G" else (cfg.v_s, cfg.v_g, cfg.a_g, cfg.a_s)
    res = {}
    for kp in KAPPAS:
        if form == "t0":
            dvec = p_opp - p_own
            p_opp2 = p_own + D * dvec / np.linalg.norm(dvec, axis=-1, keepdims=True)
            r, _, _ = empty_rate(p_own, v_own, p_opp2, v_opp, valid, own_act, team, form, kp, cfg)
        else:
            # rescale the relative velocity so that h = 0 (closing speed = sqrt(2 abar (rho - D)))
            abar = max(BETA * a_own - kp * a_opp, ABAR_MIN)
            nvec = (p_own - p_opp) / np.linalg.norm(p_own - p_opp, axis=-1, keepdims=True)
            rho = np.linalg.norm(p_own - p_opp, axis=-1)
            c_star = np.sqrt(2 * abar * (rho - D))                       # allowed closing speed
            s = np.einsum("bik,bik->bi", nvec, v_own - v_opp)
            # shift own radial velocity so s = -c_star (keep within speed ball where possible)
            v_new = v_own + ((-c_star - s)[..., None]) * nvec
            nrm = np.linalg.norm(v_new, axis=-1, keepdims=True)
            v_new = v_new * np.minimum(1.0, vmax / np.maximum(nrm, 1e-9))
            # the opponent absorbs the rest of the closing speed (within its own speed ball)
            s2 = np.einsum("bik,bik->bi", nvec, v_new - v_opp)
            v_opp2 = v_opp + ((s2 + c_star)[..., None]) * nvec
            okv = np.linalg.norm(v_opp2, axis=-1) <= vopp + 1e-9
            r, _, emp = empty_rate(p_own, v_new, p_opp, v_opp2, valid, own_act & okv, team, form, kp, cfg)
        res[float(kp)] = r
    return dict(team=team, form=form, rate=res)


# ---------------------------------------------------------------- part B: closed loop
class Pursuers:
    """Intercept guidance at full speed toward the evader (the single agent of the other team)."""
    def __init__(self, team, speed):
        self.team, self.speed = team, speed

    def reset(self, E, rng):
        pass

    def __call__(self, obs, cfg):
        n_s = cfg.n_s
        if self.team == "S":
            p, tgt_p, tgt_v = obs["pos"][:, :n_s], obs["pos"][:, n_s:n_s + 1], obs["vel"][:, n_s:n_s + 1]
        else:
            p, tgt_p, tgt_v = obs["pos"][:, n_s:], obs["pos"][:, :1], obs["vel"][:, :1]
        ip, t = intercept_point(np.broadcast_to(tgt_p, p.shape), np.broadcast_to(tgt_v, p.shape), p, self.speed)
        aim = np.where((t > 0)[..., None], ip, tgt_p)
        d = aim - p
        return self.speed * d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)


def chase_task(args):
    """(own_team, form, kappa, n_p, E, seed, horizon, env) -> capture / boundary rates.
    env 'open': 200 m cube (walls out of reach), zero nominal command for the filtered agent.
    env 'dodge': as 'open', but nominal = lateral sidestep at full speed (perpendicular to the
    line of sight) -- tests whether agility, not speed, can keep a slower agent safe in T1.
    env 'arena': the 10x10x5 m arena, nominal command = hold the start position (P-control)."""
    own, form, kappa, n_p, E, seed, horizon, env = args
    base = GameConfig(port_center=(1e3, 1e3, 1e3))          # no port: nobody can "arrive"
    if env in ("open", "dodge"):
        base = replace(base, arena_xy=200.0, arena_h=200.0)
    cfg = replace(base, n_s=n_p, n_g=1) if own == "G" else replace(base, n_s=1, n_g=n_p)
    # simulated capabilities: pursuers exactly inside D
    if form == "t0":
        simcfg = replace(cfg, v_s=max(kappa * base.v_s, 1e-3)) if own == "G" else replace(cfg, v_g=max(kappa * base.v_g, 1e-3))
        mode = "t0"
    else:
        simcfg = replace(cfg, a_s=kappa * base.a_s) if own == "G" else replace(cfg, a_g=kappa * base.a_g)
        mode = "t1"
    rng = np.random.default_rng(seed)
    N = cfg.n_s + cfg.n_g
    ev = 0 if own == "S" else cfg.n_s
    pos0 = np.zeros((E, N, 3))
    if env in ("open", "dodge"):
        lo, hi = np.array([-2.0, -2.0, 98.0]), np.array([2.0, 2.0, 102.0])    # center of the 200 m cube
    else:
        lo, hi = np.array([-3.8, -3.8, 1.2]), np.array([3.8, 3.8, 3.8])
    for e in range(E):
        while True:
            pad = 0 if env == "arena" else 3
            P = rng.uniform(lo - pad, hi + pad, size=(N, 3))
            P[ev] = rng.uniform(lo, hi)
            d = np.linalg.norm(P - P[ev], axis=1)
            dd = np.linalg.norm(P[:, None] - P[None], axis=-1) + 1e9 * np.eye(N)
            if np.all(np.delete(d, ev) >= 2.0) and np.all(np.delete(d, ev) <= 5.0) and dd.min() > 0.8:
                pos0[e] = P; break
    sim = KinSim(simcfg, E, mode=mode)
    obs = sim.reset(pos0)
    p_team = "S" if own == "G" else "G"
    pur = Pursuers(p_team, (kappa * base.v_s if own == "G" else kappa * base.v_g) if form == "t0"
                   else (base.v_s if own == "G" else base.v_g))
    filt = RobustFilter(cfg, team=own, form=form, kappa=kappa, D=D, alpha0=ALPHA, alpha1=ALPHA, kv=KV,
                        abar_min=ABAR_MIN, beta=BETA, record_masks=False)
    n_s = cfg.n_s
    v_own = cfg.v_g if own == "G" else cfg.v_s
    home = pos0[:, ev:ev + 1].copy()
    others = [j for j in range(N) if j != ev]
    min_d = np.full(E, np.inf)
    for k in range(int(horizon / cfg.dt_ctrl)):
        act = obs["alive"] & ~obs["arrived"]
        up = pur(obs, cfg)
        if env == "open":
            u_own = np.zeros((E, 1, 3))
        elif env == "dodge":
            # lateral sidestep at full speed (perpendicular to the line of sight to the nearest pursuer)
            rel = obs["pos"][:, others] - obs["pos"][:, ev:ev + 1]
            near = np.argmin(np.linalg.norm(rel, axis=-1), 1)
            los = rel[np.arange(E), near]
            perp = np.cross(los, np.array([0.0, 0.0, 1.0]))
            perp = perp / np.maximum(np.linalg.norm(perp, axis=-1, keepdims=True), 1e-9)
            u_own = v_own * perp[:, None]
        else:
            u_own = 2.0 * (home - obs["pos"][:, ev:ev + 1])
            nrm = np.linalg.norm(u_own, axis=-1, keepdims=True)
            u_own = u_own * np.minimum(1.0, v_own / np.maximum(nrm, 1e-9))
        u_s, u_g = (up, u_own) if own == "G" else (u_own, up)
        f_s, f_g = filt(u_s, u_g, obs, act, cfg)
        u = np.concatenate([f_s, f_g], 1); u[~act] = 0
        obs = sim.step(u)
        dmin = np.linalg.norm(obs["pos"][:, others] - obs["pos"][:, ev:ev + 1], axis=-1).min(1)
        min_d = np.where(act[:, ev], np.minimum(min_d, dmin), min_d)
    c = sim.counters.as_dict()
    if own == "G":
        captured = c["guards_lost_cross"] > 0; bnd = c["boundary_g"] > 0
    else:
        captured = c["strikers_lost_cross"] > 0; bnd = c["boundary_s"] > 0
    st = filt.diag
    return dict(own=own, form=form, kappa=float(kappa), n_p=n_p, env=env, capture=captured.tolist(), boundary=bnd.tolist(),
                min_d=min_d.tolist(), clip=float(st[f"{own}_clipped"].sum() / max(st[f"{own}_steps"].sum(), 1)),
                slack=float(st[f"{own}_slack"].sum() / max(st[f"{own}_steps"].sum(), 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--E", type=int, default=200)
    ap.add_argument("--horizon", type=float, default=10.0)
    ap.add_argument("--skip_a", action="store_true")
    ap.add_argument("--skip_b", action="store_true")
    ap.add_argument("--envs", default="open,arena")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "feasibility.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    logf = open(os.path.join(OUT, "feasibility_log.txt"), "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    ctx = mp.get_context("fork")
    with ctx.Pool(args.workers) as pool:
        if not args.skip_a:
            t0 = time.time()
            tasks = []
            for team in ("G", "S"):
                for form in ("t0", "t1"):
                    tasks.append(("single", team, form, False, 11))
                    for walls in (False, True):
                        for sd in (101, 202, 303):
                            tasks.append(("onpolicy", team, form, walls, sd))
            outs = pool.map(part_a_task, tasks, chunksize=1)
            agg = {}
            for o in outs:
                key = f"{o['kind']}|{o['team']}|{o['form']}|{'walls' if o['walls'] else 'open'}"
                a = agg.setdefault(key, dict(n=0, rate={str(k): 0.0 for k in KAPPAS}))
                for k, v in o["rate"].items():
                    a["rate"][str(k)] += v * o["n"]
                a["n"] += o["n"]
            for key, a in agg.items():
                a["rate"] = {k: v / a["n"] for k, v in a["rate"].items()}
                log(f"[A] {key:28s} n={a['n']:6d} empty: " + " ".join(f"{float(k):.2f}:{v:.3f}" for k, v in a["rate"].items() if float(k) in (0, 0.25, 0.5, 0.75, 0.8, 0.85, 0.9, 1.0)))
            bt = pool.map(boundary_task, [(team, form, 77) for team in ("G", "S") for form in ("t0", "t1")])
            for o in bt:
                key = f"boundary_h0|{o['team']}|{o['form']}|open"
                agg[key] = dict(rate={str(k): v for k, v in o["rate"].items()})
                log(f"[A] {key:28s} empty: " + " ".join(f"{float(k):.2f}:{v:.3f}" for k, v in o["rate"].items() if float(k) in (0, 0.25, 0.5, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0)))
            res["pointwise"] = agg
            # exactness check of the Dykstra test vs SLSQP (on-policy Guards, T1, kappa 0.5 and 1.0)
            cfg = GameConfig()
            P, V, Act = onpolicy_states(999, E=24)
            p_own, v_own, p_opp, v_opp, valid, own_act = split_team(P, V, Act, "G", cfg)
            chk = {}
            for form in ("t0", "t1"):
                for kp in (0.5, 0.9, 1.0):
                    if form == "t0":
                        A, b, _ = robust_t0(p_own, p_opp, kp, cfg.v_s, D, ALPHA)
                    else:
                        A, b, _, _ = robust_t1(p_own, v_own, p_opp, v_opp, kp, cfg.a_s, cfg.a_g, D, ALPHA, KV, ABAR_MIN, BETA)
                    B, n, m = b.shape
                    act = own_act.reshape(-1)
                    A2, b2, vv = A.reshape(B * n, m, 3)[act], b.reshape(B * n, m)[act], valid.reshape(B * n, m)[act]
                    vn = v_own.reshape(B * n, 3)[act]
                    sel = np.random.default_rng(1).choice(len(b2), size=min(300, len(b2)), replace=False)
                    kw = dict(v_now=vn[sel], r_acc=cfg.a_g / KV) if form == "t1" else {}
                    emp, _ = robust_set_empty(A2[sel], b2[sel], vv[sel], cfg.v_g, **kw)
                    tstar = slsqp_check(A2[sel], b2[sel], vv[sel], cfg.v_g, **kw)
                    ex = tstar < -1e-3
                    agree = float((emp == ex).mean())
                    chk[f"{form}|{kp}"] = dict(agree=agree, dykstra_empty=float(emp.mean()), slsqp_empty=float(ex.mean()), n=int(len(sel)))
                    log(f"[A-check] {form} kappa={kp}: Dykstra empty {emp.mean():.3f} vs SLSQP {ex.mean():.3f}, agreement {agree:.3f}")
            res["check"] = chk
            json.dump(res, open(path, "w"), indent=1)
            log(f"part A done in {time.time()-t0:.0f}s")
        if not args.skip_b:
            t0 = time.time()
            tasks = []
            ks = [0.0, 0.25, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
            for env in args.envs.split(","):
                for own, nps in ((("G", (1, 3)), ("S", (1, 5))) if env != "dodge" else (("G", (1,)), ("S", (1,)))):
                    for form in ("t0", "t1"):
                        for n_p in nps:
                            for kp in ks:
                                for c in range(args.E // 50):
                                    tasks.append((own, form, kp, n_p, 50, 5000 + 97 * c, args.horizon, env))
            outs = pool.map(chase_task, tasks, chunksize=1)
            agg = {}
            for o in outs:
                key = f"{o['env']}|{o['own']}|{o['form']}|{o['n_p']}|{o['kappa']}"
                a = agg.setdefault(key, dict(env=o["env"], own=o["own"], form=o["form"], n_p=o["n_p"], kappa=o["kappa"], capture=[], boundary=[],
                                             min_d=[], clip=[], slack=[]))
                a["capture"] += o["capture"]; a["boundary"] += o["boundary"]; a["min_d"] += o["min_d"]
                a["clip"].append(o["clip"]); a["slack"].append(o["slack"])
            chase = {}
            for key, a in agg.items():
                chase[key] = dict(env=a["env"], own=a["own"], form=a["form"], n_p=a["n_p"], kappa=a["kappa"], n=len(a["capture"]),
                                  capture=float(np.mean(a["capture"])), boundary=float(np.mean(a["boundary"])),
                                  loss=float(np.mean(np.array(a["capture"]) | np.array(a["boundary"]))),
                                  min_d_med=float(np.median(a["min_d"])), clip=float(np.mean(a["clip"])), slack=float(np.mean(a["slack"])))
                c = chase[key]
                log(f"[B] {c['env']:5s} own={c['own']} {c['form']} n_p={c['n_p']} kappa={c['kappa']:.2f}: capture {c['capture']:.3f} "
                    f"boundary {c['boundary']:.3f} min_d med {c['min_d_med']:.2f} clip {c['clip']:.3f} slack {c['slack']:.3f}")
            res.setdefault("chase", {}).update(chase)
            json.dump(res, open(path, "w"), indent=1)
            log(f"part B done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
