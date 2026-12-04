"""Instrumented matches: behavior checks vs the falsifiable predictions (Sec. VII)
and safety metrics, for KinSim (batched) or QuadSim (single).

Per interdiction ("cross") event we record: head-on vs tail-chase geometry,
whether >= 2 Guards were within 1 m of the Striker (pair interception), the
Guard's role (critical primary / redundant secondary / zone) and whether the
Striker was deliberately ramming (sweep mode). Per arrival: entry azimuth
relative to the Striker's spawn azimuth (attack-axis randomization).
Per step: mean Guard distance to the port (defense depth).
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from svg.config import GameConfig
from svg.cbf import team_filter
from svg.kin import KinSim
from svg.quad import QuadSim
from svg.referee import outcome
from svg.runner import sample_init

from .evalcore import make_policy


def instrumented_run(sim, polS, polG, cfg: GameConfig, pos0, rng, use_cbf=True):
    obs = sim.reset(pos0)
    E, n_s, N = sim.E, cfg.n_s, sim.N
    polS.reset(E, rng); polG.reset(E, rng)
    pc = cfg.port()
    spawn_az = np.arctan2(pos0[:, :n_s, 1] - pc[1], pos0[:, :n_s, 0] - pc[0])
    done = np.zeros(E, bool); s_win = np.zeros(E, bool); t_end = np.full(E, cfg.t_max)
    ev_seen = 0
    cross_ev, arr_ev = [], []
    depth_sum = np.zeros(E); depth_cnt = np.zeros(E)
    interv = []; deadlock = np.zeros(E, int); stall = np.zeros((E, N))
    feint_used = []
    n_steps = int(round(cfg.t_max / cfg.dt_ctrl))
    for k in range(n_steps):
        active = obs["alive"] & ~obs["arrived"]
        u_s = np.asarray(polS(obs, cfg)).reshape(E, n_s, 3)
        u_g = np.asarray(polG(obs, cfg)).reshape(E, N - n_s, 3)
        u_nom = np.concatenate([u_s, u_g], 1)
        if use_cbf:
            u = np.concatenate([
                team_filter(u_s, obs["pos"][:, :n_s], active[:, :n_s], cfg, cfg.v_s, False),
                team_filter(u_g, obs["pos"][:, n_s:], active[:, n_s:], cfg, cfg.v_g, True)], 1)
        else:
            u = u_nom
        live = active & ~done[:, None]
        dlt = np.linalg.norm(u - u_nom, axis=-1)
        interv.append(((dlt > 0.25) & live).sum() / max(live.sum(), 1))
        spd = np.linalg.norm(obs["vel"], axis=-1)
        stuck = live & (spd < 0.25) & (np.linalg.norm(u_nom, axis=-1) > 1.0) & (dlt > 0.5)
        stall = np.where(stuck, stall + cfg.dt_ctrl, 0.0)
        deadlock += ((stall >= 1.0) & (stall < 1.0 + cfg.dt_ctrl / 2)).sum(1)
        g_live = live[:, n_s:]
        dg = np.linalg.norm(obs["pos"][:, n_s:] - pc, axis=-1)
        depth_sum += (dg * g_live).sum(1); depth_cnt += g_live.sum(1)
        pre = obs
        u[~active] = 0.0
        obs = sim.step(u)
        evs = sim.events[ev_seen:]
        ev_seen = len(sim.events)
        for ev in evs:
            e = ev["env"]
            if done[e]:
                continue
            if ev["kind"] == "cross":
                i, j = sorted([ev["i"], ev["j"]])          # i striker, j guard
                ps, vs = pre["pos"][e, i], pre["vel"][e, i]
                pg, vg = pre["pos"][e, j], pre["vel"][e, j]
                to_g = pg - ps
                cos_s = float(vs @ to_g / (np.linalg.norm(vs) * np.linalg.norm(to_g) + 1e-9))
                gd = np.linalg.norm(pre["pos"][e, n_s:] - ps, axis=-1)
                near = int(((gd < 1.0) & active[e, n_s:]).sum())
                gi = j - n_s
                role = int(getattr(polG, "role", np.zeros((E, N - n_s), int))[e, gi]) if hasattr(polG, "role") else -1
                partner = False
                if hasattr(polG, "prev"):
                    a = polG.prev[e]
                    partner = bool(a[gi] >= 0 and (a == a[gi]).sum() > 1)
                s_mode = int(polS.mode[e, i]) if hasattr(polS, "mode") else -1
                s_tgt = int(polS.ram_tgt[e, i]) if hasattr(polS, "ram_tgt") else -1
                cross_ev.append(dict(env=e, t=ev["t"], headon=cos_s > 0.0, cos=cos_s, pair=near >= 2,
                                     guard_role=role, guard_partner=partner,
                                     striker_ram=(s_mode == 3 and s_tgt == gi),
                                     dist_port=float(np.linalg.norm(ps - pc))))
            elif ev["kind"] == "arrival":
                i = ev["i"]
                p = obs["pos"][e, i]
                az = np.arctan2(p[1] - pc[1], p[0] - pc[0])
                arr_ev.append(dict(env=e, t=ev["t"], daz=float(np.angle(np.exp(1j * (az - spawn_az[e, i])))),
                                   el=float(np.arcsin(np.clip((p[2] - pc[2]) / max(np.linalg.norm(p - pc), 1e-6), -1, 1)))))
        d, w = outcome(obs["alive"], obs["arrived"], obs["t"], cfg, n_s)
        newly = d & ~done
        s_win[newly] = w[newly]; t_end[newly] = obs["t"]; done |= newly
        if done.all():
            break
    if hasattr(polS, "feint"):
        feint_used = (polS.feint & polS.switched).mean()
    c = sim.counters.as_dict()
    return dict(striker_win=s_win, t_end=t_end, cross_ev=cross_ev, arr_ev=arr_ev,
                depth=depth_sum / np.maximum(depth_cnt, 1), cbf_rate=float(np.mean(interv)),
                deadlocks=deadlock, friendly=c["friendly_s"] + c["friendly_g"],
                boundary=c["boundary_s"] + c["boundary_g"], cross=c["cross"],
                feint_used=float(feint_used) if np.size(feint_used) else 0.0)


def behavior_task(args):
    """(specS, specG, E, seed, plant) -> summary dict (plant 'kin' or 'quad')."""
    specS, specG, E, seed, plant = args
    cfg = GameConfig()
    rng = np.random.default_rng(seed)
    p0 = sample_init(cfg, E, rng)
    polS = make_policy(specS, E if plant == "kin" else 1, np.random.default_rng(seed + 1))
    polG = make_policy(specG, E if plant == "kin" else 1, np.random.default_rng(seed + 2))
    if plant == "kin":
        sim = KinSim(cfg, E, record_envs=range(E))
        return instrumented_run(sim, polS, polG, cfg, p0, np.random.default_rng(seed + 3))
    outs = []
    for e in range(E):
        pS = make_policy(specS, 1, np.random.default_rng(seed + 10 * e + 1))
        pG = make_policy(specG, 1, np.random.default_rng(seed + 10 * e + 2))
        outs.append(instrumented_run(QuadSim(cfg), pS, pG, cfg, p0[e:e + 1], np.random.default_rng(seed + 10 * e + 3)))
    return merge(outs)


def merge(outs):
    m = {}
    for k in ("striker_win", "t_end", "depth", "deadlocks", "friendly", "boundary", "cross"):
        m[k] = np.concatenate([np.atleast_1d(o[k]) for o in outs])
    m["cross_ev"] = sum([o["cross_ev"] for o in outs], [])
    m["arr_ev"] = sum([o["arr_ev"] for o in outs], [])
    m["cbf_rate"] = float(np.mean([o["cbf_rate"] for o in outs]))
    m["feint_used"] = float(np.mean([o["feint_used"] for o in outs]))
    return m


def summarize_behavior(m):
    ce, ae = m["cross_ev"], m["arr_ev"]
    n = len(m["striker_win"])
    def frac(key, pred=lambda x: x):
        return float(np.mean([pred(e[key]) for e in ce])) if ce else float("nan")
    if ae:
        h, _ = np.histogram([e["daz"] for e in ae], bins=8, range=(-np.pi, np.pi))
        pr = h / h.sum()
        ent = float(-(pr[pr > 0] * np.log2(pr[pr > 0])).sum() / 3.0)
        daz_std = float(np.std([e["daz"] for e in ae]))
    else:
        ent, daz_std = float("nan"), float("nan")
    guards_lost = len(ce)
    return dict(
        n=n, striker_win=float(np.mean(m["striker_win"])),
        exchanges_per_match=float(np.mean(m["cross"])),
        friendly_fire_per_match=float(np.mean(m["friendly"])),
        boundary_exits_per_match=float(np.mean(m["boundary"])),
        deadlocks_per_match=float(np.mean(m["deadlocks"])),
        cbf_intervention_rate=float(m["cbf_rate"]),
        guard_depth_m=float(np.mean(m["depth"])),
        intercept_headon_frac=frac("headon"),
        intercept_pair_frac=frac("pair"),
        guard_lost_critical_frac=frac("guard_role", lambda r: r == 1) if guards_lost else float("nan"),
        guard_lost_redundant_frac=float(np.mean([(e["guard_role"] == 2) or e["guard_partner"] or (e["guard_role"] == 0)
                                                 for e in ce])) if ce else float("nan"),
        striker_initiated_ram_frac=frac("striker_ram"),
        intercept_dist_port_m=float(np.mean([e["dist_port"] for e in ce])) if ce else float("nan"),
        entry_axis_entropy=ent, entry_daz_std_rad=daz_std, feint_used=m["feint_used"],
        mean_t_end=float(np.mean(m["t_end"])),
    )
