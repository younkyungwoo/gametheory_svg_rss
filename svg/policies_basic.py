"""Minimal reference policies (sanity checks / smoke tests). Richer scripted
families live in the formulation workstreams (e.g. f2_psro/)."""
from __future__ import annotations

import numpy as np

from .config import GameConfig


def _unit(v, eps=1e-9):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def intercept_point(p_s, v_s, p_g, speed_g):
    """Earliest point where a pursuer at p_g (speed speed_g) can meet a target at
    p_s moving with constant velocity v_s. Falls back to p_s if no solution."""
    r = p_s - p_g
    a = np.einsum("...k,...k->...", v_s, v_s) - speed_g ** 2
    b = 2 * np.einsum("...k,...k->...", r, v_s)
    c = np.einsum("...k,...k->...", r, r)
    disc = b * b - 4 * a * c
    with np.errstate(invalid="ignore", divide="ignore"):
        sq = np.sqrt(np.maximum(disc, 0))
        t1 = (-b - sq) / (2 * a)
        t2 = (-b + sq) / (2 * a)
    t = np.where((t1 > 0), t1, t2)
    t = np.where((disc >= 0) & (t > 0) & np.isfinite(t), t, 0.0)
    return p_s + v_s * t[..., None], t


class StrikerDirect:
    """Every Striker flies straight at the port center at full speed."""
    team = "S"

    def reset(self, E, rng):
        pass

    def __call__(self, obs, cfg: GameConfig):
        p = obs["pos"][:, :cfg.n_s]
        return cfg.v_s * _unit(cfg.port()[None, None] - p)


class GuardInterposeRam:
    """Each Guard takes the nearest unassigned Striker, holds the point on the
    Striker->port segment at 1.6 m from the port, and rams (intercept course)
    once the Striker is within 2.5 m."""
    team = "G"

    def reset(self, E, rng):
        pass

    def __call__(self, obs, cfg: GameConfig):
        n_s = cfg.n_s
        pos, vel = obs["pos"], obs["vel"]
        act = obs["alive"] & ~obs["arrived"]
        ps, pg = pos[:, :n_s], pos[:, n_s:]
        E, n_g = pg.shape[:2]
        pc = cfg.port()[None]
        u = np.zeros((E, n_g, 3))
        for e in range(E):
            s_ids = [i for i in range(n_s) if act[e, i]]
            g_ids = [j for j in range(n_g) if act[e, n_s + j]]
            free = set(g_ids)
            assign = {}
            # greedy: closest (guard, striker) pairs, cycling strikers so extra guards double up
            while free and s_ids:
                for i in sorted(s_ids, key=lambda i: np.linalg.norm(ps[e, i] - pc[0])):
                    if not free:
                        break
                    j = min(free, key=lambda j: np.linalg.norm(pg[e, j] - ps[e, i]))
                    assign[j] = i
                    free.discard(j)
            for j in g_ids:
                if j not in assign:
                    u[e, j] = cfg.v_g * _unit(pc[0] - pg[e, j])
                    continue
                i = assign[j]
                d = np.linalg.norm(ps[e, i] - pg[e, j])
                if d < 2.5:
                    tgt, _ = intercept_point(ps[e, i], vel[e, i], pg[e, j], cfg.v_g)
                    u[e, j] = cfg.v_g * _unit(tgt - pg[e, j])
                else:
                    hold = pc[0] + 1.6 * _unit(ps[e, i] - pc[0])
                    dv = hold - pg[e, j]
                    u[e, j] = _unit(dv) * min(cfg.v_g, 3.0 * np.linalg.norm(dv))
        return u
