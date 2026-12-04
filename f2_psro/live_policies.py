"""Zero-argument policy classes for the live MuJoCo viewer (svg/viewer.py live mode).

    DISPLAY=:0 python -m svg.viewer live --striker f2_psro.live_policies:PsroStriker \
                                         --guard   f2_psro.live_policies:PsroGuard
Each match samples a population member from the final PSRO meta-strategy.
Also: MappoStriker / MappoGuard and the scripted seeds (DirectSplit, FeintSplit,
BubbleSkirt, Sweeper, Layered, Coalition, Interceptor, GoalTender).
"""
from __future__ import annotations

import json
import os

import numpy as np

from .evalcore import make_policy, mix_spec
from .policies import STRIKER_SEEDS, GUARD_SEEDS

OUT = os.environ.get("F2_OUT", os.path.join(os.path.dirname(__file__), "out"))


def _final_specs():
    from .psro import solve_zero_sum
    st = json.load(open(os.path.join(OUT, "psro_state.json")))
    M = np.array(st["M"])
    sS, sG, _ = solve_zero_sum(M)
    return (mix_spec("S", np.array(st["popS"])[:M.shape[0]], sS),
            mix_spec("G", np.array(st["popG"])[:M.shape[1]], sG))


class _Wrap:
    spec = None

    def reset(self, E, rng):
        self.pol = make_policy(self.spec, E, rng)
        self.pol.reset(E, rng)

    def __call__(self, obs, cfg):
        return self.pol(obs, cfg)


class PsroStriker(_Wrap):
    team = "S"

    def __init__(self):
        self.spec = _final_specs()[0]


class PsroGuard(_Wrap):
    team = "G"

    def __init__(self):
        self.spec = _final_specs()[1]


class MappoStriker(_Wrap):
    team = "S"
    spec = {"kind": "mappo", "team": "S", "path": os.path.join(OUT, "mappo.pt")}


class MappoGuard(_Wrap):
    team = "G"
    spec = {"kind": "mappo", "team": "G", "path": os.path.join(OUT, "mappo.pt")}


def _seed_cls(team, theta, name):
    return type(name, (_Wrap,), {"team": team, "spec": mix_spec(team, np.asarray(theta)[None])})


DirectSplit = _seed_cls("S", STRIKER_SEEDS["direct_split"], "DirectSplit")
FeintSplit = _seed_cls("S", STRIKER_SEEDS["feint_split"], "FeintSplit")
BubbleSkirt = _seed_cls("S", STRIKER_SEEDS["bubble_skirt"], "BubbleSkirt")
Sweeper = _seed_cls("S", STRIKER_SEEDS["sweeper"], "Sweeper")
Layered = _seed_cls("G", GUARD_SEEDS["layered"], "Layered")
Coalition = _seed_cls("G", GUARD_SEEDS["coalition"], "Coalition")
Interceptor = _seed_cls("G", GUARD_SEEDS["interceptor"], "Interceptor")
GoalTender = _seed_cls("G", GUARD_SEEDS["goal_tender"], "GoalTender")
