"""Population agents that mix scripted parameter vectors and neural (residual MAPPO) policies.

A population *member* is a dict
  {"name": str, "type": "theta",  "theta": [d floats]}                       scripted family member
  {"name": str, "type": "rmappo", "base": [d floats], "path": ckpt, "det": bool}
      residual MAPPO policy: u = Pi_v( u_base / v_max + a(o, u_base / v_max) ), where u_base is the
      command of the scripted family member `base` (with its own internal state and randomness),
      a is the shared-parameter MAPPO actor output, Pi_v projects onto the team's speed ball and the
      boundary governor is applied afterwards (same as every other F2 policy).
A *pmix* spec {"kind": "pmix", "team": "S"|"G", "members": [...], "sigma": [...]} is a PSRO
meta-strategy over such members: every environment samples one member from sigma at construction
(and again at each episode reset during training, see `MixAgent.resample`).

For purely scripted members the sampling and seeding are identical to f2_psro.evalcore (the same rng
calls in the same order), so matrix entries computed here reproduce the CEM-PSRO matrix entries
bit-for-bit under common random numbers (checked in the README).
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

from svg.config import GameConfig
from svg.kin import KinSim
from svg.runner import sample_init, run_match

from f2_psro.policies import StrikerFamily, GuardFamily, decode, S_PARAMS, G_PARAMS, governor, DS, DG

_ACTORS = {}


def team_dims(cfg):
    from f2_psro.mappo import obs_dim, state_dim
    return obs_dim(cfg) + 3, state_dim(cfg)


def load_actor(path, device="cpu"):
    """Actor of a residual checkpoint (cached per process)."""
    key = (path, str(device))
    if key not in _ACTORS:
        import torch
        from f2_psro.mappo import Actor
        if str(device) == "cpu":
            torch.set_num_threads(1)
        ck = torch.load(path, map_location=device, weights_only=False)
        a = Actor(team_dims(GameConfig())[0]).to(device)
        a.load_state_dict(ck["actor"])
        a.eval()
        _ACTORS[key] = a
    return _ACTORS[key]


def pmix_spec(team, members, sigma=None):
    sigma = np.ones(len(members)) / len(members) if sigma is None else np.asarray(sigma, float)
    keep = np.nonzero(sigma > 1e-6)[0]
    sig = sigma[keep] / sigma[keep].sum()
    return {"kind": "pmix", "team": team, "members": [members[i] for i in keep], "sigma": sig.tolist()}


def theta_member(name, theta):
    return {"name": name, "type": "theta", "theta": np.asarray(theta, float).tolist()}


def residual_obs(obs, cfg, team, sel, u_base_n):
    """Actor input for envs `sel`: f2 MAPPO entity observation + normalized base command."""
    from f2_psro.mappo import team_obs
    E = obs["pos"].shape[0]
    act = obs["alive"] & ~obs["arrived"]
    t = np.asarray(obs["t"], float).reshape(-1)
    t = np.broadcast_to(t if t.size == E else t[:1], (E,)) / cfg.t_max
    af = obs["arrived"][:, :cfg.n_s].sum(1) / cfg.n_s
    o = team_obs(obs["pos"][sel], obs["vel"][sel], act[sel], team, cfg, np.asarray(t)[sel], af[sel])
    return np.concatenate([o, u_base_n.astype(np.float32)], -1)


class MixAgent:
    """svg.runner policy interface for a pmix spec (scripted + residual-neural members)."""

    def __init__(self, spec, E, rng, device="cpu", force_det=None):
        if spec["kind"] == "mix":            # f2_psro.evalcore spec -> scripted members
            spec = {"kind": "pmix", "team": spec["team"], "sigma": spec["sigma"],
                    "members": [theta_member(f"m{i}", th) for i, th in enumerate(spec["thetas"])]}
        self.team, self.E, self.device = spec["team"], E, device
        self.members = spec["members"]
        self.sigma = np.asarray(spec["sigma"], float)
        self.mrng = rng
        self.idx = rng.choice(len(self.members), size=E, p=self.sigma)
        self.base_th = np.array([m["theta"] if m["type"] == "theta" else m["base"] for m in self.members], float)
        fam = StrikerFamily if self.team == "S" else GuardFamily
        self.fam = fam(self.base_th[self.idx])
        self.nets = {k: load_actor(m["path"], device) for k, m in enumerate(self.members) if m["type"] == "rmappo"}
        self.det = {k: (m.get("det", True) if force_det is None else force_det) for k, m in enumerate(self.members)}
        self.member = self.idx

    # attributes used by f2_psro.analysis (role labels etc.) come from the scripted (base) family
    def __getattr__(self, k):
        if k in ("role", "prev", "mode", "ram_tgt", "feint", "switched"):
            return getattr(self.fam, k)
        raise AttributeError(k)

    def reset(self, E, rng):
        self.rng = rng
        self.fam.reset(E, rng)

    def __call__(self, obs, cfg: GameConfig):
        u = self.fam(obs, cfg)
        if not self.nets:
            return u
        import torch
        n_s = cfg.n_s
        vmax = cfg.v_s if self.team == "S" else cfg.v_g
        own = slice(0, n_s) if self.team == "S" else slice(n_s, None)
        act = (obs["alive"] & ~obs["arrived"])[:, own]
        u = u.copy()
        from f2_psro.mappo import act_to_cmd
        for k, net in self.nets.items():
            sel = np.nonzero(self.idx == k)[0]
            if not len(sel):
                continue
            ub = u[sel] / vmax
            x = residual_obs(obs, cfg, self.team, sel, ub)
            with torch.no_grad():
                mu, ls = net(torch.as_tensor(x, device=self.device))
            a = mu.detach().cpu().numpy()
            if not self.det[k]:
                a = a + np.exp(ls.detach().cpu().numpy()) * self.rng.standard_normal(a.shape)
            uk = governor(act_to_cmd(ub + a, vmax), obs["pos"][sel][:, own])
            u[sel] = np.where(act[sel][..., None], uk, 0.0)
        return u

    def resample(self, mask, obs, cfg):
        """Training only: draw new members for the envs in `mask` (episode reset)."""
        from f2_psro.mappo import reinit_scripted
        if not mask.any():
            return
        new = self.mrng.choice(len(self.members), size=self.E, p=self.sigma)
        self.idx = np.where(mask, new, self.idx)
        self.member = self.idx
        spec = S_PARAMS if self.team == "S" else G_PARAMS
        dec = decode(self.base_th[self.idx], spec)
        self.fam.p = {k: np.where(mask, dec[k], v) for k, v in self.fam.p.items()}
        reinit_scripted(self.fam, obs, cfg, mask)


def make_agent(spec, E, rng, device="cpu"):
    if spec["kind"] in ("mix", "pmix"):
        return MixAgent(spec, E, rng, device=device)
    from f2_psro.evalcore import make_policy
    return make_policy(spec, E, rng)


def eval_task(args):
    """(specS, specG, E, seed) -> dict(J, win, ...). Same seeding as f2_psro.evalcore.eval_task."""
    specS, specG, E, seed = args[:4]
    cfg = GameConfig()
    rng = np.random.default_rng(seed)
    p0 = sample_init(cfg, E, rng)
    polS = make_agent(specS, E, np.random.default_rng(seed + 7919))
    polG = make_agent(specG, E, np.random.default_rng(seed + 104729))
    res = run_match(KinSim(cfg, E), polS, polG, cfg, p0, rng=np.random.default_rng(seed + 31))
    w = res["striker_win"].astype(float)
    return dict(J=float(2 * w.mean() - 1), win=float(w.mean()), n=E,
                cross=float(res["cross"].mean()),
                ff=float((res["friendly_s"] + res["friendly_g"]).mean()),
                bnd=float((res["boundary_s"] + res["boundary_g"]).mean()),
                t_end=float(res["t_end"].mean()))


def eval_many(pool, specS, specG, n_chunks, seed0, chunk=128):
    out = pool.map(eval_task, [(specS, specG, chunk, seed0 + c) for c in range(n_chunks)])
    return float(np.mean([r["J"] for r in out]))
