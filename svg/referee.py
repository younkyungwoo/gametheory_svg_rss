"""Batched game referee (interdiction, boundary, arrival) and outcome logic.

Arrays are batched: pos (E, N, 3), alive/arrived (E, N) bool. Drones are
ordered Strikers first (0..n_s-1) then Guards (n_s..N-1).

Rules (user-fixed):
  * Interdiction: two active drones with center distance <= d_c are both removed,
    within a team ("friendly") or between teams ("cross").
  * Boundary: leaving the arena box or touching the floor (z < r_drone) removes
    the drone.
  * Arrival: an active Striker within r_port of the port center registers an
    arrival and leaves the game (it is no longer interdictable).
Interdiction is resolved before arrival within the same check (conservative for
Strikers). Callers check at the physics rate (quad) or at 4 ms substeps
(kinematic), i.e. <= 0.05 m relative motion per check, well below d_c.
"""
from __future__ import annotations

import numpy as np

from .config import GameConfig


class Counters:
    """Per-env event counters accumulated over an episode."""

    KEYS = ("cross", "friendly_s", "friendly_g", "boundary_s", "boundary_g",
            "guards_lost_cross", "strikers_lost_cross")

    def __init__(self, E: int):
        for k in self.KEYS:
            setattr(self, k, np.zeros(E, np.int32))

    def as_dict(self, e: int | None = None) -> dict:
        if e is None:
            return {k: getattr(self, k).copy() for k in self.KEYS}
        return {k: int(getattr(self, k)[e]) for k in self.KEYS}


def referee_check(pos, alive, arrived, cfg: GameConfig, n_s: int, counters: Counters | None = None,
                  t: float = 0.0, events: list | None = None):
    """Apply interdiction, boundary and arrival rules in place. Returns (alive, arrived)."""
    E, N, _ = pos.shape
    active = alive & ~arrived
    team = np.r_[np.zeros(n_s, bool), np.ones(N - n_s, bool)]  # True = Guard

    # --- interdiction (pairwise, all active drones) ---
    diff = pos[:, :, None, :] - pos[:, None, :, :]
    d2 = np.einsum("enmk,enmk->enm", diff, diff)
    iu = np.triu(np.ones((N, N), bool), 1)
    hit = (d2 <= cfg.d_c ** 2) & active[:, :, None] & active[:, None, :] & iu[None]
    if hit.any():
        ee, ii, jj = np.nonzero(hit)
        for e, i, j in zip(ee, ii, jj):
            if not (alive[e, i] and alive[e, j]):
                continue  # already consumed by another pair this check
            alive[e, i] = False
            alive[e, j] = False
            if counters is not None:
                if team[i] != team[j]:
                    counters.cross[e] += 1
                    counters.guards_lost_cross[e] += 1
                    counters.strikers_lost_cross[e] += 1
                elif team[i]:
                    counters.friendly_g[e] += 1
                else:
                    counters.friendly_s[e] += 1
            if events is not None:
                kind = "cross" if team[i] != team[j] else ("friendly_g" if team[i] else "friendly_s")
                events.append(dict(t=float(t), env=int(e), i=int(i), j=int(j), kind=kind))
        active = alive & ~arrived

    # --- boundary / floor ---
    h, H = cfg.half, cfg.arena_h
    out = active & ((np.abs(pos[..., 0]) > h) | (np.abs(pos[..., 1]) > h) |
                    (pos[..., 2] > H) | (pos[..., 2] < cfg.r_drone))
    if out.any():
        if counters is not None:
            counters.boundary_s += out[:, :n_s].sum(1).astype(np.int32)
            counters.boundary_g += out[:, n_s:].sum(1).astype(np.int32)
        if events is not None:
            for e, i in zip(*np.nonzero(out)):
                events.append(dict(t=float(t), env=int(e), i=int(i), j=-1, kind="boundary"))
        alive &= ~out
        active = alive & ~arrived

    # --- arrival ---
    dp = pos[:, :n_s] - cfg.port()[None, None]
    arr = active[:, :n_s] & (np.einsum("enk,enk->en", dp, dp) <= cfg.r_port ** 2)
    if arr.any():
        if events is not None:
            for e, i in zip(*np.nonzero(arr)):
                events.append(dict(t=float(t), env=int(e), i=int(i), j=-1, kind="arrival"))
        arrived[:, :n_s] |= arr
    return alive, arrived


def outcome(alive, arrived, t, cfg: GameConfig, n_s: int):
    """Returns (done (E,), striker_win (E,)). Striker win iff arrivals >= M."""
    arrivals = arrived[:, :n_s].sum(1)
    s_win = arrivals >= cfg.M
    active_s = (alive[:, :n_s] & ~arrived[:, :n_s]).sum(1)
    impossible = arrivals + active_s < cfg.M
    done = s_win | impossible | (t >= cfg.t_max - 1e-9)
    return done, s_win
