"""Evaluation primitives shared by PSRO, MAPPO evaluation and validation.

An agent *spec* is a picklable dict:
  {"kind": "mix", "team": "S"|"G", "thetas": (K,d) list, "sigma": (K,) list}
      -> per-env member sampled from sigma (PSRO meta-strategy / pure policy if K=1)
  {"kind": "mappo", "team": "S"|"G", "path": checkpoint}
Payoff J = E[outcome] in [-1, 1] from the Striker's perspective.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from svg.config import GameConfig
from svg.kin import KinSim
from svg.runner import sample_init, run_match

from .policies import StrikerFamily, GuardFamily

_MAPPO_CACHE = {}


def mix_spec(team, thetas, sigma=None):
    thetas = np.atleast_2d(np.asarray(thetas, float))
    sigma = np.ones(len(thetas)) / len(thetas) if sigma is None else np.asarray(sigma, float)
    keep = sigma > 1e-6
    sig = sigma[keep] / sigma[keep].sum()
    return {"kind": "mix", "team": team, "thetas": thetas[keep].tolist(), "sigma": sig.tolist()}


def make_policy(spec, E, rng):
    if spec["kind"] == "mix":
        th = np.asarray(spec["thetas"], float)
        idx = rng.choice(len(th), size=E, p=np.asarray(spec["sigma"], float))
        fam = StrikerFamily if spec["team"] == "S" else GuardFamily
        pol = fam(th[idx])
        pol.member = idx
        return pol
    if spec["kind"] == "mappo":
        from .mappo import load_policy
        det = bool(spec.get("deterministic", False))
        key = (spec["path"], spec["team"], det)
        if key not in _MAPPO_CACHE:
            _MAPPO_CACHE[key] = load_policy(spec["path"], spec["team"], stochastic=not det)
        return _MAPPO_CACHE[key]
    raise ValueError(spec["kind"])


def eval_task(args):
    """args = (specS, specG, E, seed[, cfg_dict]) -> dict with J and summary stats."""
    specS, specG, E, seed = args[:4]
    cfg = GameConfig(**args[4]) if len(args) > 4 and args[4] else GameConfig()
    rng = np.random.default_rng(seed)
    p0 = sample_init(cfg, E, rng)
    polS = make_policy(specS, E, np.random.default_rng(seed + 7919))
    polG = make_policy(specG, E, np.random.default_rng(seed + 104729))
    res = run_match(KinSim(cfg, E), polS, polG, cfg, p0, rng=np.random.default_rng(seed + 31))
    w = res["striker_win"].astype(float)
    return dict(J=float(2 * w.mean() - 1), win=float(w.mean()), n=E,
                cross=float(res["cross"].mean()),
                ff=float((res["friendly_s"] + res["friendly_g"]).mean()),
                bnd=float((res["boundary_s"] + res["boundary_g"]).mean()),
                dl=float(res["deadlocks"].mean()), cbf=float(res["cbf_rate"].mean()),
                t_end=float(res["t_end"].mean()))
