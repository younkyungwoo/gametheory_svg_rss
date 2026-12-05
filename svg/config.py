"""Game and platform parameters for Strike vs Guard (SvG).

All values are SI units. Defaults are the user-fixed match rules:
  arena 10 x 10 x 5 m, vS = 6 m/s, vG = 5 m/s (Striker 1.2x faster),
  drone radius 0.15 m, interdiction (collision) distance dc = 0.25 m
  center-to-center (r <= dc <= 2r), port radius 1 m.

Interdiction rule: any two alive drones (same team or not) whose centers come
within dc are both removed. Leaving the arena (or touching the floor) removes
the drone. A Striker that enters the port registers an arrival and leaves the
game. Strikers win if arrivals >= M before T_max.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
import numpy as np


@dataclass
class GameConfig:
    # arena: x, y in [-L/2, L/2], z in [0, H]
    arena_xy: float = 10.0
    arena_h: float = 5.0
    # port (target region): sphere centered at port_center
    port_center: tuple = (0.0, 0.0, 2.5)
    r_port: float = 1.0
    guards_in_port: bool = True          # paper does not forbid Guards entering T
    # speeds (P0 / T0 command limits)
    v_s: float = 6.0
    v_g: float = 5.0
    # quadrotor tracking acceleration limits (horizontal accel the cascaded
    # controller may request; set by max tilt / thrust-to-weight)
    a_s: float = 20.0
    a_g: float = 20.0
    # geometry
    r_drone: float = 0.15
    d_c: float = 0.25
    # match rules
    n_s: int = int(os.environ.get("SVG_N_S", 3))   # SVG_N_S=2 for the 2-vs-5 runs
    n_g: int = 5
    M: int = 1                           # arrivals needed for a Striker win
    t_max: float = 15.0
    # timing
    dt_ctrl: float = 0.02                # strategy layer (50 Hz)
    dt_phys: float = 0.002               # MuJoCo / inner loop (500 Hz)
    # team CBF (within-team only; no CBF between teams)
    cbf_d_safe: float = 0.55             # teammate safety distance used by the CBF
    cbf_alpha: float = 4.0
    cbf_wall_margin: float = 0.45        # keep this far from arena walls/floor/ceiling
    # braking-distance wall/floor/ceiling constraint (svg/cbf.py; off by default = original behavior).
    # On: speed toward each bound <= min(alpha d, sqrt(2 a d + (a tau)^2) - a tau), d = distance to the
    # margin plane, i.e. the drone can always stop (decel a after a lag tau) before the margin plane.
    cbf_brake: bool = False
    cbf_brake_a: float = 4.0             # braking deceleration the plant can deliver (m/s^2)
    cbf_brake_tau: float = 0.2           # command-to-deceleration lag of the plant (s)
    cbf_brake_team: bool = False         # same braking profile on the teammate barrier (closing speed)
    # ceiling only (upward approach; the quad decelerates a climb worst, n2_brake/README.md).
    # None = same as cbf_brake_a / cbf_brake_tau. Used only when cbf_brake=True.
    cbf_brake_a_up: float | None = 2.0
    cbf_brake_tau_up: float | None = 0.3
    # planar mode (F1): all drones hold z = z_plane
    planar: bool = False
    z_plane: float = 2.5

    @property
    def rho(self) -> float:
        return self.v_g / self.v_s

    @property
    def half(self) -> float:
        return self.arena_xy / 2.0

    @property
    def B_s(self) -> int:
        return self.n_s - self.M

    @property
    def K_g(self) -> int:
        return self.n_s - self.M + 1

    def port(self) -> np.ndarray:
        return np.asarray(self.port_center, dtype=float)

    def vmax_vec(self) -> np.ndarray:
        """Per-drone speed limit, Strikers first then Guards."""
        return np.r_[np.full(self.n_s, self.v_s), np.full(self.n_g, self.v_g)]

    def amax_vec(self) -> np.ndarray:
        return np.r_[np.full(self.n_s, self.a_s), np.full(self.n_g, self.a_g)]

    def team_vec(self) -> np.ndarray:
        """0 = Striker, 1 = Guard."""
        return np.r_[np.zeros(self.n_s, int), np.ones(self.n_g, int)]

    def to_dict(self) -> dict:
        return asdict(self)
