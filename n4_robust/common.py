"""Shared harness for the N4 robust-opponent-constraint studies.

- EvKinSim: svg.kin.KinSim that always records referee events (to classify collisions).
- Adversaries: RamStriker (B_S = 2 rammers that deliberately ram NON-engaged / yielding
  Guards, with omniscient access to the Guards' engagement flags, + 1 penetrator from
  sigma_S*), RamGuard (aggressive Guard family member: engages any assigned Striker
  within 4 m from any aspect, no critical-Guard protection, long leash).
- make_pol(spec, E, rng): F2 specs ("mix") plus {"kind": "ramS", ...}.
- build_filter(fspec, cfg, polS, polG): RobustFilter with the engagement mask.
- run_task(args): one batch of matches (kin or quad) -> metrics incl. unintended losses.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MUJOCO_GL", "egl")

import json
import numpy as np

from svg.config import GameConfig
from svg.kin import KinSim
from svg.runner import sample_init, run_match
from svg.policies_basic import intercept_point
from svg.robust_cbf import (RobustFilter, guard_family_engagement, guard_family_assignment,
                            striker_family_engagement)

from f2_psro.evalcore import make_policy, mix_spec
from f2_psro.policies import governor, G_PARAMS, DG

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
F2_OUT = os.path.join(os.path.dirname(HERE), "f2_psro", "out")


# ---------------------------------------------------------------- equilibrium specs
def sigma_specs():
    from f2_psro.psro import solve_zero_sum
    st = json.load(open(os.path.join(F2_OUT, "psro_state.json")))
    M = np.array(st["M"])
    sS, sG, v = solve_zero_sum(M)
    popS = np.array(st["popS"])[:M.shape[0]]
    popG = np.array(st["popG"])[:M.shape[1]]
    return mix_spec("S", popS, sS), mix_spec("G", popG, sG), dict(v=v, popS=popS, popG=popG, sS=sS, sG=sG,
                                                                  namesS=st["namesS"], namesG=st["namesG"])


def ram_guard_spec(specG):
    """Aggressive variant of the dominant sigma_G* member (largest weight): engage any
    assigned Striker within 4 m regardless of aspect, never protect critical Guards."""
    th = np.array(specG["thetas"][int(np.argmax(specG["sigma"]))], float)
    names = [p[0] for p in G_PARAMS]
    th[names.index("engage")] = 1.0     # 4.0 m
    th[names.index("headon")] = 0.0     # cos >= -1: any aspect
    th[names.index("protect")] = 0.0
    th[names.index("leash")] = 1.0      # 6.5 m
    return mix_spec("G", th[None])


# ---------------------------------------------------------------- simulator
class EvKinSim(KinSim):
    def reset(self, pos0, vel0=None):
        o = super().reset(pos0, vel0)
        if self.events is None:
            self.events = []
        return o


def _unit(v, eps=1e-9):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


class RamStriker:
    """n_ram Strikers (random per env) deliberately ram Guards whose edge to them is NOT
    engaged (the yielding ones); the others play the base spec (sigma_S*). Targets are
    re-chosen every step by intercept time with hysteresis; engaged (assigned) Guards are
    penalized, so the rammer prefers Guards that will not ram back. Exposes mode/ram_tgt
    like StrikerFamily so the Striker-side engagement flags are defined."""
    team = "S"

    def __init__(self, base_spec, n_ram=2):
        self.base_spec, self.n_ram = base_spec, n_ram
        self.opp = None        # Guard policy (set by the harness) for omniscient targeting

    def reset(self, E, rng):
        self.E, self.rng = E, rng
        self.base = make_policy(self.base_spec, E, rng)
        self.base.reset(E, rng)
        self.init = False

    def __call__(self, obs, cfg: GameConfig):
        E, n, m = self.E, cfg.n_s, cfg.n_g
        if not self.init:
            r = np.argsort(self.rng.uniform(size=(E, n)), 1)
            self.is_ram = r < self.n_ram
            self.ram_tgt = np.full((E, n), -1)
            self.mode = np.zeros((E, n), int)
            self.init = True
        u = np.array(self.base(obs, cfg), float)
        pos, vel = obs["pos"], obs["vel"]
        act = obs["alive"] & ~obs["arrived"]
        pS, pG, vG = pos[:, :n], pos[:, n:], vel[:, n:]
        sa, ga = act[:, :n], act[:, n:]
        # intercept time of striker i to guard g
        ip, tint = intercept_point(pG[:, None], vG[:, None], pS[:, :, None], cfg.v_s)     # (E,n,m,3),(E,n,m)
        dist = np.linalg.norm(pG[:, None] - pS[:, :, None], axis=-1)
        tcost = np.where(tint > 0, tint, dist / cfg.v_s + 1.0)
        if self.opp is not None and hasattr(self.opp, "prev"):
            engG = guard_family_assignment(self.opp, n)(obs)      # (E,m,n): guard g tasked with striker i
            tcost = tcost + 0.6 * np.swapaxes(engG, 1, 2)
        tcost = tcost - 0.2 * (self.ram_tgt[:, :, None] == np.arange(m)[None, None])
        tcost = np.where(ga[:, None, :], tcost, np.inf)
        tgt = np.where(np.isfinite(tcost).any(2), tcost.argmin(2), -1)
        rammer = self.is_ram & sa & (tgt >= 0)
        self.ram_tgt = np.where(rammer, tgt, -1)
        self.mode = np.where(rammer, 3, 0)
        if rammer.any():
            gi = np.maximum(tgt, 0)
            aim = np.take_along_axis(ip, gi[:, :, None, None].repeat(3, -1), 2)[:, :, 0]
            ok = np.take_along_axis(tint, gi[:, :, None], 2)[:, :, 0] > 0
            pg_t = np.take_along_axis(pG, gi[..., None].repeat(3, -1), 1)
            aim = np.where(ok[..., None], aim, pg_t)
            u_r = governor(cfg.v_s * _unit(aim - pS), pS)
            u = np.where(rammer[..., None], u_r, u)
        return np.where(sa[..., None], u, 0.0)


def make_pol(spec, E, rng):
    if spec["kind"] == "ramS":
        return RamStriker(spec["base"], spec.get("n_ram", 2))
    return make_policy(spec, E, rng)


# ---------------------------------------------------------------- filter
def build_filter(fspec, cfg, polS, polG):
    """fspec: None (team filter only, masks still recorded) or dict(team, form, kappa,
    mask='assign'|'ram', D, alpha0, alpha1, kv, abar_min)."""
    fs = dict(fspec or {})
    team = fs.pop("team", "G")
    mask = fs.pop("mask", "assign")
    form = fs.pop("form", "t1")
    kappa = fs.pop("kappa", None) if fspec else None
    engG = (guard_family_assignment if mask == "assign" else guard_family_engagement)(polG, cfg.n_s)
    engS = striker_family_engagement(polS, cfg.n_g)
    return RobustFilter(cfg, team=team, form=form, kappa=kappa, eng_G=engG, eng_S=engS, **fs)


# ---------------------------------------------------------------- metrics
def classify(events, filt, t_end, n_s, E):
    """Per env counts of cross collisions on engaged / non-engaged edges, both sides."""
    out = {k: np.zeros(E) for k in ("G_lost", "S_lost", "G_unint", "S_unint", "both_unint")}
    for ev in events:
        if ev["kind"] != "cross":
            continue
        e = ev["env"]
        if ev["t"] > t_end[e] + 1e-6:
            continue
        i, j = sorted([ev["i"], ev["j"]])
        g = j - n_s
        engG = filt.engaged_at(ev["t"], e, "G", g, i)
        engS = filt.engaged_at(ev["t"], e, "S", i, g)
        out["G_lost"][e] += 1; out["S_lost"][e] += 1
        out["G_unint"][e] += not engG
        out["S_unint"][e] += not engS
        out["both_unint"][e] += (not engG) and (not engS)
    return out


def _bnd_ff(events, t_end, n_s, E):
    bS, bG, ff = np.zeros(E), np.zeros(E), np.zeros(E)
    for ev in events:
        e = ev["env"]
        if ev["t"] > t_end[e] + 1e-6:
            continue
        if ev["kind"] == "boundary":
            (bS if ev["i"] < n_s else bG)[e] += 1
        elif ev["kind"] in ("friendly_s", "friendly_g"):
            ff[e] += 1
    return bS, bG, ff


def run_batch(sim, specS, specG, fspec, cfg, p0, seed):
    E = sim.E
    polS = make_pol(specS, E, np.random.default_rng(seed + 7919))
    polG = make_pol(specG, E, np.random.default_rng(seed + 104729))
    if isinstance(polS, RamStriker):
        polS.opp = polG
    filt = build_filter(fspec, cfg, polS, polG)
    res = run_match(sim, polS, polG, cfg, p0, rng=np.random.default_rng(seed + 31), filter_fn=filt)
    cls = classify(sim.events, filt, res["t_end"], cfg.n_s, E)
    bS, bG, ff = _bnd_ff(sim.events, res["t_end"], cfg.n_s, E)
    d = filt.diag or {}
    out = dict(win=res["striker_win"].astype(float), t_end=res["t_end"], dl=res["deadlocks"].astype(float),
               cbf=res["cbf_rate"], dv=res["cbf_mean_dv"], bnd_S=bS, bnd_G=bG, ff=ff, **cls)
    for k, v in d.items():
        out[k] = v
    return out


def run_task(args):
    """args = (specS, specG, fspec, E, seed, plant) -> dict of per-env arrays (lists)."""
    specS, specG, fspec, E, seed, plant = args
    cfg = GameConfig()
    rng = np.random.default_rng(seed)
    p0 = sample_init(cfg, E, rng)
    if plant == "kin":
        out = run_batch(EvKinSim(cfg, E), specS, specG, fspec, cfg, p0, seed)
    else:
        from svg.quad import QuadSim
        outs = [run_batch(QuadSim(cfg), specS, specG, fspec, cfg, p0[e:e + 1], seed + 10 * e) for e in range(E)]
        out = {k: np.concatenate([np.atleast_1d(o[k]) for o in outs]) for k in outs[0]}
    return {k: np.asarray(v, float).tolist() for k, v in out.items()}


def merge(outs):
    keys = outs[0].keys()
    return {k: np.concatenate([np.asarray(o[k], float) for o in outs]) for k in keys}


def summarize(m, team):
    """Scalar metrics. `team` = the filtered team ('G' or 'S')."""
    n = len(m["win"])
    w = m["win"]
    s = dict(n=n, win=float(w.mean()), win_se=float(w.std() / np.sqrt(n)), J=float(2 * w.mean() - 1),
             G_lost=float(m["G_lost"].mean()), S_lost=float(m["S_lost"].mean()),
             G_unint=float(m["G_unint"].mean()), S_unint=float(m["S_unint"].mean()),
             ff=float(m["ff"].mean()), bnd_S=float(m["bnd_S"].mean()), bnd_G=float(m["bnd_G"].mean()),
             deadlocks=float(m["dl"].mean()), cbf_rate=float(m["cbf"].mean()), t_end=float(m["t_end"].mean()))
    s["own_unint"] = s[f"{team}_unint"]
    s["p_any_unint"] = float((m[f"{team}_unint"] > 0).mean())
    st = m.get(f"{team}_steps")
    if st is not None and st.sum() > 0:
        tot = st.sum()
        s["clip_rate"] = float(m[f"{team}_clipped"].sum() / tot)
        s["slack_rate"] = float(m[f"{team}_slack"].sum() / tot)
        s["rob_active_rate"] = float(m[f"{team}_active"].sum() / tot)
        s["rob_dv"] = float(m[f"{team}_dv_rob"].sum() / max(m[f"{team}_active"].sum(), 1))
        s["edges_per_agent"] = float(m[f"{team}_n_edges"].sum() / tot)
    return s
