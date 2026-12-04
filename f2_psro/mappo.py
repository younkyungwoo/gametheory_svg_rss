"""MAPPO self-play baseline for 3 Strikers vs 5 Guards (F2 comparison).

* Shared-parameter Gaussian actor per team over entity-based observations
  (self state + relative pos/vel/flags of every other drone + port), output =
  velocity command scaled to the team's v_max (projected to the speed ball).
* Centralized critic per team (global state from that team's perspective +
  the agent's own observation).
* Reward: terminal zero-sum +-1, plus potential-based shaping
  F = gamma Phi(s') - Phi(s) given to the Striker and -F to the Guard (keeps the
  game zero-sum and preserves the equilibria, Ng 1999 / Devlin & Kudenko 2011).
  Phi(s) = kappa * [ (#active strikers + arrivals)/n_s  -  min active striker
  distance to the port surface / 10 ];  Phi(terminal) = 0.
* Training envs: 50% MAPPO_S vs MAPPO_G (both learn), 25% MAPPO_S vs scripted
  Guard seeds, 25% scripted Striker seeds vs MAPPO_G ("league-lite", reduces
  self-play cycling). The within-team CBF filter is in the loop.
Run:  python -m f2_psro.mappo --minutes 75
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "2")

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn

from svg.config import GameConfig
from svg.cbf import team_filter
from svg.referee import referee_check
from svg.runner import sample_init

from .policies import StrikerFamily, GuardFamily, STRIKER_SEEDS, GUARD_SEEDS, decode, S_PARAMS, G_PARAMS, governor

OUT = os.path.join(os.path.dirname(__file__), "out")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- observations
def team_obs(pos, vel, act, team, cfg: GameConfig, t_frac, arr_frac):
    """Per-agent observation for `team` ('S' or 'G'). Returns (E, n_team, D)."""
    n_s, N = cfg.n_s, pos.shape[1]
    idx = np.arange(n_s) if team == "S" else np.arange(n_s, N)
    pc = cfg.port()
    P = (pos - pc) / 5.0
    V = vel / 6.0
    A = act.astype(np.float32)
    isS = np.r_[np.ones(n_s), np.zeros(N - n_s)]
    mate = isS if team == "S" else 1 - isS
    E = pos.shape[0]
    feats = []
    for i in idx:
        others = [j for j in range(N) if j != i]
        others = [j for j in others if mate[j]] + [j for j in others if not mate[j]]
        rp = (P[:, others] - P[:, i:i + 1]) * A[:, others, None]
        rv = (V[:, others] - V[:, i:i + 1]) * A[:, others, None]
        f = np.concatenate([P[:, i], V[:, i], A[:, i:i + 1],
                            np.concatenate([rp, rv, A[:, others, None]], -1).reshape(E, -1),
                            t_frac[:, None], arr_frac[:, None]], -1)
        feats.append(f)
    return np.stack(feats, 1).astype(np.float32)


def global_state(pos, vel, act, team, cfg, t_frac, arr_frac):
    pc = cfg.port()
    P = (pos - pc) / 5.0
    V = vel / 6.0
    A = act.astype(np.float32)[..., None]
    g = np.concatenate([P * A, V * A, A], -1).reshape(pos.shape[0], -1)
    flag = np.full((pos.shape[0], 1), 1.0 if team == "S" else -1.0)
    return np.concatenate([g, t_frac[:, None], arr_frac[:, None], flag], -1).astype(np.float32)


def obs_dim(cfg):
    N = cfg.n_s + cfg.n_g
    return 7 + 7 * (N - 1) + 2


def state_dim(cfg):
    return 7 * (cfg.n_s + cfg.n_g) + 3


# ---------------------------------------------------------------- networks
class Actor(nn.Module):
    def __init__(self, d, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 3))
        self.log_std = nn.Parameter(torch.full((3,), -0.5))

    def forward(self, x):
        return self.net(x), self.log_std.expand(x.shape[:-1] + (3,))


class Critic(nn.Module):
    def __init__(self, d, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x)[..., 0]


def act_to_cmd(a, vmax):
    a = np.clip(a, -1.5, 1.5)
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    return vmax * a / np.maximum(n, 1.0)


class MappoPolicy:
    """Deployable policy (svg.runner interface), deterministic or stochastic."""

    def __init__(self, actor: Actor, team: str, stochastic=True, device="cpu"):
        self.actor, self.team, self.stochastic, self.device = actor.to(device).eval(), team, stochastic, device

    def reset(self, E, rng):
        self.rng = rng

    @torch.no_grad()
    def __call__(self, obs, cfg):
        E = obs["pos"].shape[0]
        act = obs["alive"] & ~obs["arrived"]
        t = np.asarray(obs["t"], float)
        t_frac = np.broadcast_to(t.reshape(-1)[:1] if t.size == 1 else t.reshape(-1), (E,)) / cfg.t_max
        arr_frac = obs["arrived"][:, :cfg.n_s].sum(1) / cfg.n_s
        o = team_obs(obs["pos"], obs["vel"], act, self.team, cfg, np.asarray(t_frac, float), arr_frac)
        mu, ls = self.actor(torch.as_tensor(o, device=self.device))
        a = mu.cpu().numpy()
        if self.stochastic:
            a = a + np.exp(ls.cpu().numpy()) * self.rng.standard_normal(a.shape)
        u = act_to_cmd(a, cfg.v_s if self.team == "S" else cfg.v_g)
        own = obs["pos"][:, :cfg.n_s] if self.team == "S" else obs["pos"][:, cfg.n_s:]
        return governor(u, own)       # same momentum-aware boundary governor as the scripted families


def load_policy(path, team, stochastic=True):
    torch.set_num_threads(1)
    ck = torch.load(path, map_location="cpu")
    cfg = GameConfig()
    actor = Actor(obs_dim(cfg))
    actor.load_state_dict(ck["actor_S" if team == "S" else "actor_G"])
    return MappoPolicy(actor, team, stochastic=stochastic)


# ---------------------------------------------------------------- vectorized env with auto-reset
class VecGame:
    def __init__(self, cfg: GameConfig, E: int, seed=0, kv=5.5, n_sub=5):
        self.cfg, self.E, self.kv, self.n_sub = cfg, E, kv, n_sub
        self.rng = np.random.default_rng(seed)
        self.N = cfg.n_s + cfg.n_g
        self.vmax = cfg.vmax_vec()[None, :, None]
        self.amax = cfg.amax_vec()[None, :, None]
        self.pos = sample_init(cfg, E, self.rng)
        self.vel = np.zeros_like(self.pos)
        self.alive = np.ones((E, self.N), bool)
        self.arrived = np.zeros((E, self.N), bool)
        self.t = np.zeros(E)

    def active(self):
        return self.alive & ~self.arrived

    def phi(self):
        cfg = self.cfg
        a = self.active()[:, :cfg.n_s]
        arr = self.arrived[:, :cfg.n_s].sum(1)
        d = np.linalg.norm(self.pos[:, :cfg.n_s] - cfg.port(), axis=-1) - cfg.r_port
        dmin = np.where(a, d, np.inf).min(1)
        dmin = np.where(np.isfinite(dmin), dmin, 0.0)
        return 0.3 * ((a.sum(1) + arr) / cfg.n_s - dmin / 10.0)

    def obs(self):
        cfg = self.cfg
        return dict(pos=self.pos, vel=self.vel, alive=self.alive, arrived=self.arrived, t=self.t[:, None])

    def step(self, u):
        cfg = self.cfg
        n_s = cfg.n_s
        act = self.active()
        u = governor(u, self.pos)      # momentum-aware boundary governor (all policies)
        u_s = team_filter(u[:, :n_s], self.pos[:, :n_s], act[:, :n_s], cfg, cfg.v_s, False, iters=15)
        u_g = team_filter(u[:, n_s:], self.pos[:, n_s:], act[:, n_s:], cfg, cfg.v_g, True, iters=15)
        v_cmd = np.concatenate([u_s, u_g], 1)
        dt = cfg.dt_ctrl / self.n_sub
        for _ in range(self.n_sub):
            active = self.active()[..., None]
            a = self.kv * (v_cmd - self.vel)
            an = np.linalg.norm(a, axis=-1, keepdims=True)
            a = a * np.minimum(1.0, self.amax / np.maximum(an, 1e-9))
            v = self.vel + a * dt
            vn = np.linalg.norm(v, axis=-1, keepdims=True)
            v = v * np.minimum(1.0, self.vmax / np.maximum(vn, 1e-9))
            self.vel = np.where(active, v, 0.0)
            self.pos = self.pos + self.vel * dt
            self.alive, self.arrived = referee_check(self.pos, self.alive, self.arrived, cfg, n_s)
        self.t += cfg.dt_ctrl
        arrivals = self.arrived[:, :n_s].sum(1)
        s_win = arrivals >= cfg.M
        act_s = self.active()[:, :n_s].sum(1)
        done = s_win | (arrivals + act_s < cfg.M) | (self.t >= cfg.t_max - 1e-9)
        return done, s_win

    def reset_envs(self, mask):
        k = int(mask.sum())
        if k == 0:
            return
        self.pos[mask] = sample_init(self.cfg, k, self.rng)
        self.vel[mask] = 0.0
        self.alive[mask] = True
        self.arrived[mask] = False
        self.t[mask] = 0.0


def reinit_scripted(pol, obs_sub, cfg, mask):
    """Re-initialize per-env internal state of a scripted family policy for envs in mask."""
    if not pol.init:
        pol._first(obs_sub, cfg)
        return
    old = {k: v for k, v in vars(pol).items() if isinstance(v, np.ndarray) and v.shape[:1] == (pol.E,)}
    pol._first(obs_sub, cfg)
    for k, v in old.items():
        new = getattr(pol, k)
        if isinstance(new, np.ndarray) and new.shape == v.shape:
            m = mask.reshape((-1,) + (1,) * (v.ndim - 1))
            setattr(pol, k, np.where(m, new, v))
    pol.k = 0


# ---------------------------------------------------------------- training
def save_ck(nets, it, hist, path):
    ck = {"it": it, "hist": hist}
    for tm in "SG":
        ck[f"actor_{tm}"] = nets[tm][0].state_dict(); ck[f"critic_{tm}"] = nets[tm][1].state_dict()
        ck[f"opt_{tm}"] = nets[tm][2].state_dict()
    torch.save(ck, path + ".tmp")
    os.replace(path + ".tmp", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--E", type=int, default=256)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--minutes", type=float, default=75)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="mappo")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--mode", default="selfplay", choices=["selfplay", "gbr"],
                    help="gbr: only MAPPO Guards learn, as a best response to the PSRO Striker population "
                         "(per-episode opponent ~ 0.5*sigma_S* + 0.5*uniform, refreshed from --opp_state)")
    ap.add_argument("--opp_state", default=os.path.join(OUT, "psro_state.json"))
    ap.add_argument("--bc_steps", type=int, default=0, help="gbr: behavior-clone the PSRO Guard meta-strategy "
                    "sigma_G* for this many env steps before PPO (0 = off)")
    ap.add_argument("--bc_epochs", type=int, default=15)
    ap.add_argument("--bc_rounds", type=int, default=3, help="1 BC round + (bc_rounds-1) DAgger rounds")
    ap.add_argument("--bc_epochs_dagger", type=int, default=8)
    ap.add_argument("--bc_coef", type=float, default=0.0, help="PPO + BC regularizer on the aggregated DAgger data")
    ap.add_argument("--log_std0", type=float, default=-1.5, help="actor log-std after BC")
    ap.add_argument("--critic_warm", type=int, default=40, help="PPO iterations with critic-only updates after BC")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    cfg = GameConfig()
    E, T, n_s, n_g = args.E, args.T, cfg.n_s, cfg.n_g
    N = n_s + n_g
    env = VecGame(cfg, E, seed=args.seed)
    rng = np.random.default_rng(args.seed + 1)
    # env groups: 0 = self-play, 1 = MAPPO_S vs scripted G, 2 = scripted S vs MAPPO_G
    grp = np.zeros(E, int); grp[E // 2: 3 * E // 4] = 1; grp[3 * E // 4:] = 2
    main_grp = 0
    seedsS, seedsG = np.array(list(STRIKER_SEEDS.values())), np.array(list(GUARD_SEEDS.values()))
    wS = np.full(len(seedsS), 1.0 / len(seedsS))

    def load_opp_pop():
        from .psro import solve_zero_sum
        st = json.load(open(args.opp_state))
        Mx = np.array(st["M"])
        pop = np.array(st["popS"])[:Mx.shape[0]]
        sS_, _, _ = solve_zero_sum(Mx)
        w = 0.5 * np.clip(sS_, 0, None) + 0.5 / len(pop)
        return pop, w / w.sum(), [st["namesS"][i] for i in range(len(pop))]

    if args.mode == "gbr":
        grp[:] = 2; main_grp = 2
        seedsS, wS, namesS = load_opp_pop()
        print("gbr opponent population:", dict(zip(namesS, np.round(wS, 3))), flush=True)
    g1, g2 = grp == 1, grp == 2
    scrG = None
    if g1.any():
        scrG = GuardFamily(seedsG[rng.integers(len(seedsG), size=int(g1.sum()))]); scrG.reset(int(g1.sum()), rng)
    scrS = StrikerFamily(seedsS[rng.choice(len(seedsS), size=int(g2.sum()), p=wS)]); scrS.reset(int(g2.sum()), rng)

    od, sd = obs_dim(cfg), state_dim(cfg)
    nets = {}
    for tm in "SG":
        actor, critic = Actor(od).to(DEV), Critic(sd + od).to(DEV)
        opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=args.lr)
        nets[tm] = (actor, critic, opt)
    learn = {"S": grp != 2, "G": grp != 1}       # envs where that team is MAPPO-controlled
    n_team = {"S": n_s, "G": n_g}
    sl = {"S": slice(0, n_s), "G": slice(n_s, N)}
    vmax = {"S": cfg.v_s, "G": cfg.v_g}

    def team_inputs(tm):
        act = env.active()
        tf = env.t / cfg.t_max
        af = env.arrived[:, :n_s].sum(1) / n_s
        o = team_obs(env.pos, env.vel, act, tm, cfg, tf, af)
        s = global_state(env.pos, env.vel, act, tm, cfg, tf, af)
        s = np.concatenate([np.repeat(s[:, None], n_team[tm], 1), o], -1)
        return o, s, act[:, sl[tm]]

    ck_path = os.path.join(OUT, f"{args.tag}.pt")
    hist, it, prev_min = [], 0, 0.0
    if args.resume and os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=DEV)
        for tm in "SG":
            nets[tm][0].load_state_dict(ck[f"actor_{tm}"]); nets[tm][1].load_state_dict(ck[f"critic_{tm}"])
            if f"opt_{tm}" in ck:
                nets[tm][2].load_state_dict(ck[f"opt_{tm}"])
        hist, it = ck.get("hist", []), ck.get("it", 0)
        prev_min = hist[-1]["min"] if hist else 0.0
        print(f"resumed {ck_path} at it={it}, {prev_min:.1f} min", flush=True)
    log = open(os.path.join(OUT, f"{args.tag}_log.txt"), "a")
    bcX = None
    if args.mode == "gbr" and args.bc_steps > 0 and it == 0:
        from .psro import solve_zero_sum
        tb = time.time()
        st = json.load(open(args.opp_state)); Mx = np.array(st["M"])
        popG = np.array(st["popG"])[:Mx.shape[1]]
        _, sG_, _ = solve_zero_sum(Mx)
        wG = np.clip(sG_, 0, None); wG = wG / wG.sum()
        polS = StrikerFamily(seedsS[rng.choice(len(seedsS), E, p=wS)]); polS.reset(E, rng)
        polG = GuardFamily(popG[rng.choice(len(popG), E, p=wG)]); polG.reset(E, rng)
        actor = nets["G"][0]
        opt_bc = torch.optim.Adam(actor.net.parameters(), lr=1e-3)
        O, A, rounds = [], [], []
        for rd in range(args.bc_rounds):           # round 0 = BC on expert rollouts, >= 1 = DAgger
            env.reset_envs(np.ones(E, bool)); obs = env.obs()
            reinit_scripted(polS, obs, cfg, np.ones(E, bool)); reinit_scripted(polG, obs, cfg, np.ones(E, bool))
            wins = []
            for k in range(args.bc_steps):
                obs = env.obs()
                uS, uG = polS(obs, cfg), polG(obs, cfg)         # expert labels for every visited state
                o, _, am = team_inputs("G")
                if k % 2 == 0:
                    O.append(o[am]); A.append((uG / cfg.v_g).astype(np.float32)[am])
                if rd > 0:                                    # execute the learner (DAgger)
                    with torch.no_grad():
                        mu = actor.net(torch.as_tensor(o, device=DEV)).cpu().numpy()
                    uG = act_to_cmd(mu, cfg.v_g)
                done, s_win = env.step(np.concatenate([uS, uG], 1))
                if done.any():
                    wins.extend(s_win[done].tolist())
                    env.reset_envs(done); obs2 = env.obs()
                    newS = seedsS[rng.choice(len(seedsS), E, p=wS)]
                    polS.p = {kk: np.where(done, v2, v) for (kk, v), v2 in zip(polS.p.items(), decode(newS, S_PARAMS).values())}
                    reinit_scripted(polS, obs2, cfg, done)
                    newG = popG[rng.choice(len(popG), E, p=wG)]
                    polG.p = {kk: np.where(done, v2, v) for (kk, v), v2 in zip(polG.p.items(), decode(newG, G_PARAMS).values())}
                    reinit_scripted(polG, obs2, cfg, done)
            X = torch.as_tensor(np.concatenate(O), device=DEV, dtype=torch.float32)
            Y = torch.as_tensor(np.concatenate(A), device=DEV, dtype=torch.float32)
            for ep in range(args.bc_epochs if rd == 0 else args.bc_epochs_dagger):
                perm = torch.randperm(len(X), device=DEV); tot = 0.0
                for mb in perm.split(4096):
                    loss = ((actor.net(X[mb]) - Y[mb]) ** 2).sum(-1).mean()
                    opt_bc.zero_grad(); loss.backward(); opt_bc.step(); tot += float(loss.detach()) * len(mb)
            rounds.append(dict(round=rd, executed="expert" if rd == 0 else "learner", striker_win=float(np.mean(wins)) if wins else None,
                               episodes=len(wins), samples=len(X), mse=tot / len(X)))
            print(json.dumps(rounds[-1]), flush=True)
            if rd < args.bc_rounds - 1 or args.bc_coef <= 0:
                del X, Y
            else:
                bcX, bcY = X, Y          # kept on the GPU for the PPO + BC regularizer
        with torch.no_grad():
            actor.log_std.fill_(args.log_std0)
        msg = json.dumps(dict(bc_rounds=rounds, bc_sec=time.time() - tb,
                              bc_target={st["namesG"][j]: float(wG[j]) for j in np.nonzero(wG > 1e-3)[0]}))
        print(msg, flush=True); log.write(msg + "\n"); log.flush()
        del O, A
        env.reset_envs(np.ones(E, bool))
        scrS.p = {kk: v for kk, v in zip(scrS.p, decode(seedsS[rng.choice(len(seedsS), E, p=wS)], S_PARAMS).values())}
        reinit_scripted(scrS, env.obs(), cfg, np.ones(E, bool))
    t0 = time.time() - 60 * prev_min
    ep_wins, ep_count = [], 0
    while (time.time() - t0) / 60 < args.minutes:
        buf = {tm: dict(o=[], s=[], a=[], lp=[], v=[], m=[]) for tm in "SG"}
        rew, dones = [], []
        for _ in range(T):
            obs = env.obs()
            u = np.zeros((E, N, 3))
            for tm in "SG":
                o, s, am = team_inputs(tm)
                actor, critic, _ = nets[tm]
                with torch.no_grad():
                    ot = torch.as_tensor(o, device=DEV)
                    mu, ls = actor(ot)
                    dist = torch.distributions.Normal(mu, ls.exp())
                    a = dist.sample()
                    lp = dist.log_prob(a).sum(-1)
                    v = critic(torch.as_tensor(s, device=DEV))
                an = a.cpu().numpy()
                u[:, sl[tm]] = act_to_cmd(an, vmax[tm])
                b = buf[tm]
                b["o"].append(o); b["s"].append(s); b["a"].append(an)
                b["lp"].append(lp.cpu().numpy()); b["v"].append(v.cpu().numpy())
                b["m"].append(am & learn[tm][:, None])
            # scripted opponents in groups 1/2
            if g1.any():
                ob1 = {k: (v[g1] if isinstance(v, np.ndarray) and v.shape[:1] == (E,) else v) for k, v in obs.items()}
                u[g1, n_s:] = scrG(ob1, cfg)
            if g2.any():
                ob2 = {k: (v[g2] if isinstance(v, np.ndarray) and v.shape[:1] == (E,) else v) for k, v in obs.items()}
                u[g2, :n_s] = scrS(ob2, cfg)
            phi0 = env.phi()
            done, s_win = env.step(u)
            phi1 = np.where(done, 0.0, env.phi())
            r = np.where(done, np.where(s_win, 1.0, -1.0), 0.0) + args.gamma * phi1 - phi0
            rew.append(r); dones.append(done)
            if done.any():
                ep_wins.extend(s_win[done & (grp == main_grp)].tolist()); ep_count += int(done.sum())
                env.reset_envs(done)
                obs2 = env.obs()
                if g1.any():
                    ob1 = {k: (v[g1] if isinstance(v, np.ndarray) and v.shape[:1] == (E,) else v) for k, v in obs2.items()}
                    newG = seedsG[rng.integers(len(seedsG), size=g1.sum())]
                    m1 = done[g1]
                    scrG.p = {k: np.where(m1, v2, v) for (k, v), v2 in zip(scrG.p.items(), decode(newG, G_PARAMS).values())}
                    reinit_scripted(scrG, ob1, cfg, m1)
                if g2.any():
                    ob2 = {k: (v[g2] if isinstance(v, np.ndarray) and v.shape[:1] == (E,) else v) for k, v in obs2.items()}
                    newS = seedsS[rng.choice(len(seedsS), size=int(g2.sum()), p=wS)]
                    m2 = done[g2]
                    scrS.p = {k: np.where(m2, v2, v) for (k, v), v2 in zip(scrS.p.items(), decode(newS, S_PARAMS).values())}
                    reinit_scripted(scrS, ob2, cfg, m2)
        # bootstrap values
        stats = {}
        for tm in "SG":
            if not learn[tm].any():
                continue
            actor, critic, opt = nets[tm]
            sign = 1.0 if tm == "S" else -1.0
            o, s, am = team_inputs(tm)
            with torch.no_grad():
                v_last = critic(torch.as_tensor(s, device=DEV)).cpu().numpy()
            b = buf[tm]
            V = np.stack(b["v"])                               # (T,E,n)
            R = sign * np.stack(rew)[..., None]                # (T,E,1)
            D = np.stack(dones)[..., None].astype(float)
            adv = np.zeros_like(V); last = 0
            for k in reversed(range(T)):
                nv = v_last if k == T - 1 else V[k + 1]
                delta = R[k] + args.gamma * nv * (1 - D[k]) - V[k]
                last = delta + args.gamma * args.lam * (1 - D[k]) * last
                adv[k] = last
            ret = adv + V
            M = np.stack(b["m"]).reshape(-1)
            O = np.stack(b["o"]).reshape(-1, od)[M]
            S = np.stack(b["s"]).reshape(-1, sd + od)[M]
            A = np.stack(b["a"]).reshape(-1, 3)[M]
            LP = np.stack(b["lp"]).reshape(-1)[M]
            ADV = adv.reshape(-1)[M]; RET = ret.reshape(-1)[M]
            ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
            tens = [torch.as_tensor(x, device=DEV, dtype=torch.float32) for x in (O, S, A, LP, ADV, RET)]
            n = len(O)
            for ep in range(4):
                perm = torch.randperm(n, device=DEV)
                for mb in perm.split(max(n // 4, 1)):
                    o_, s_, a_, lp_, adv_, ret_ = (x[mb] for x in tens)
                    mu, ls = actor(o_)
                    dist = torch.distributions.Normal(mu, ls.exp())
                    nlp = dist.log_prob(a_).sum(-1)
                    ratio = (nlp - lp_).exp()
                    pl = -torch.min(ratio * adv_, ratio.clamp(0.8, 1.2) * adv_).mean()
                    vl = ((critic(s_) - ret_) ** 2).mean()
                    ent = dist.entropy().sum(-1).mean()
                    if args.bc_steps > 0 and it < args.critic_warm:
                        loss = 0.5 * vl                       # critic warm-up: keep the BC actor fixed
                    else:
                        loss = pl + 0.5 * vl - 0.003 * ent
                        if tm == "G" and args.bc_coef > 0 and bcX is not None:
                            ib = torch.randint(0, len(bcX), (4096,), device=DEV)
                            loss = loss + args.bc_coef * ((actor.net(bcX[ib]) - bcY[ib]) ** 2).sum(-1).mean()
                    opt.zero_grad(); loss.backward()
                    nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 0.5)
                    opt.step()
            stats[tm] = dict(pl=float(pl), vl=float(vl), ent=float(ent), std=float(actor.log_std.exp().mean()))
        it += 1
        if it % 10 == 0:
            wr = float(np.mean(ep_wins[-400:])) if ep_wins else float("nan")
            rec = dict(it=it, min=(time.time() - t0) / 60, selfplay_striker_win=wr, episodes=ep_count, **{
                f"{tm}_{k}": v for tm in stats for k, v in stats[tm].items()})
            hist.append(rec)
            msg = json.dumps(rec)
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
        if it % 50 == 0:
            save_ck(nets, it, hist, ck_path)
        if args.mode == "gbr" and it % 100 == 0:      # track the growing PSRO Striker population
            try:
                seedsS, wS, namesS = load_opp_pop()
            except Exception as ex:
                print("opp refresh failed:", ex, flush=True)
    save_ck(nets, it, hist, ck_path)
    print("done", it, (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
