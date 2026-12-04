"""Residual-MAPPO best-response oracle (one team learns, the opponent is a fixed PSRO meta-strategy).

Policy: shared-parameter Gaussian actor over the f2 MAPPO entity observation plus the normalized
command of a scripted *base* member (3 extra inputs); its output is a residual added to the base
command (u = Pi_v(u_base/v_max + a)), so a zero residual reproduces the base member exactly.
The last actor layer is zero-initialized, i.e. the warm start is the best existing population
member *exactly* (no behavior-cloning gap; the f2 BC/DAgger warm start of sigma_G* only reached
MSE 0.21 and Striker win 0.82 vs the expert's 0.65). Alternatively --init continues an earlier
residual best response (actor + critic + base).
Critic: centralized (global state from the team's view + own observation + base command).
Reward: terminal +-1 from the learner's side plus the f2 potential-based shaping
(Phi = 0.3 [(#active strikers + arrivals)/n_s - min striker distance to the port surface / 10]).
PPO: clip 0.2, 4 epochs x 4 minibatches, GAE(0.995, 0.95), target-KL early stop, critic-only
warm-up iterations at the start. Environment: f2_psro.mappo.VecGame (T1 point mass, within-team
CBF and boundary governor in the loop, per-env auto-reset); the opponent re-samples its member at
every episode reset. Time-budgeted and resumable (checkpoint every 25 PPO iterations).

python -m n3_mappo_psro.rbr --team S --opp opp.json --base base.json --minutes 15 --out br.pt
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn

from svg.config import GameConfig
from f2_psro.mappo import Actor, Critic, VecGame, global_state, act_to_cmd, reinit_scripted
from f2_psro.policies import StrikerFamily, GuardFamily, governor

from .agents import MixAgent, residual_obs, team_dims

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def save_ck(path, **kw):
    torch.save(kw, path + ".tmp")
    os.replace(path + ".tmp", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", required=True, choices=["S", "G"])
    ap.add_argument("--opp", required=True, help="json file with the opponent pmix spec")
    ap.add_argument("--base", default="", help="json file with the base theta (fresh residual)")
    ap.add_argument("--init", default="", help="residual checkpoint to continue (actor, critic, base)")
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--E", type=int, default=256)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--target_kl", type=float, default=0.015)
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--log_std0", type=float, default=-2.6)
    ap.add_argument("--critic_warm", type=int, default=30)
    ap.add_argument("--gpu_frac", type=float, default=0.04)
    ap.add_argument("--snap_min", type=float, default=3.0, help="save an actor snapshot every this many minutes "
                    "(snapshot 0 = the warm start); the caller selects among them on held-out seeds")
    args = ap.parse_args()
    if DEV == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.gpu_frac)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    cfg = GameConfig()
    tm = args.team
    E, T, n_s = args.E, args.T, cfg.n_s
    N = cfg.n_s + cfg.n_g
    n_t = n_s if tm == "S" else cfg.n_g
    sl = slice(0, n_s) if tm == "S" else slice(n_s, N)
    osl = slice(n_s, N) if tm == "S" else slice(0, n_s)
    vmax = cfg.v_s if tm == "S" else cfg.v_g
    sign = 1.0 if tm == "S" else -1.0
    od, sd = team_dims(cfg)
    rng = np.random.default_rng(args.seed + 1)
    env = VecGame(cfg, E, seed=args.seed)
    opp_spec = json.load(open(args.opp))
    opp = MixAgent(opp_spec, E, np.random.default_rng(args.seed + 2), device=DEV)
    opp.reset(E, np.random.default_rng(args.seed + 3))

    actor, critic = Actor(od).to(DEV), Critic(sd + od).to(DEV)
    hist, it, prev_min, done_flag = [], 0, 0.0, False
    meta = {}
    if os.path.exists(args.out):                      # resume
        ck = torch.load(args.out, map_location=DEV, weights_only=False)
        actor.load_state_dict(ck["actor"]); critic.load_state_dict(ck["critic"])
        base = np.asarray(ck["base"], float)
        hist, it, done_flag, meta = ck["hist"], ck["it"], ck.get("done", False), ck.get("meta", {})
        snaps = ck.get("snaps", [])
        prev_min = hist[-1]["min"] if hist else 0.0
        opt_state = ck.get("opt")
        print(f"resumed {args.out} it={it} min={prev_min:.1f} done={done_flag}", flush=True)
        if done_flag:
            return
    else:
        opt_state = None
        snaps = []
        if args.init:
            ck = torch.load(args.init, map_location=DEV, weights_only=False)
            actor.load_state_dict(ck["actor"]); critic.load_state_dict(ck["critic"])
            base = np.asarray(ck["base"], float)
            meta["init"] = args.init
        else:
            base = np.asarray(json.load(open(args.base)), float)
            with torch.no_grad():
                actor.net[-1].weight.zero_(); actor.net[-1].bias.zero_()
            meta["init"] = "zero residual"
        with torch.no_grad():
            actor.log_std.fill_(args.log_std0)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=args.lr)
    if opt_state is not None:
        opt.load_state_dict(opt_state)
    fam = (StrikerFamily if tm == "S" else GuardFamily)(np.broadcast_to(base, (E, len(base))).copy())
    fam.reset(E, np.random.default_rng(args.seed + 4))
    logf = open(args.out.replace(".pt", "_log.txt"), "a")
    meta.update(team=tm, opp=args.opp, base=base.tolist(), args=vars(args))

    def inputs(obs):
        ub = fam(obs, cfg)[:, :] / vmax                         # (E, n_t, 3) base command (normalized)
        allE = np.arange(E)
        o = residual_obs(obs, cfg, tm, allE, ub)
        act = env.active()
        tf = env.t / cfg.t_max
        af = env.arrived[:, :n_s].sum(1) / n_s
        s = global_state(env.pos, env.vel, act, tm, cfg, tf, af)
        s = np.concatenate([np.repeat(s[:, None], n_t, 1), o], -1)
        return o, s, act[:, sl], ub

    def snapshot(minute):
        p = args.out.replace(".pt", f"_s{len(snaps)}.pt")
        save_ck(p, actor=actor.state_dict(), critic=critic.state_dict(), base=base.tolist(), team=tm, it=it, min=minute)
        snaps.append(dict(path=p, it=it, min=minute))

    if not snaps:
        snapshot(0.0)                                   # snapshot 0 = the warm start itself
    t0 = time.time() - 60 * prev_min
    wins = []
    obs = env.obs()
    while (time.time() - t0) / 60 < args.minutes:
        B = dict(o=[], s=[], a=[], lp=[], v=[], m=[])
        rew, dones = [], []
        for _ in range(T):
            obs = env.obs()
            u = np.zeros((E, N, 3))
            u[:, osl] = opp(obs, cfg)
            o, s, am, ub = inputs(obs)
            with torch.no_grad():
                mu, ls = actor(torch.as_tensor(o, device=DEV))
                dist = torch.distributions.Normal(mu, ls.exp())
                a = dist.sample()
                lp = dist.log_prob(a).sum(-1)
                v = critic(torch.as_tensor(s, device=DEV))
            an = a.cpu().numpy()
            u[:, sl] = governor(act_to_cmd(ub + an, vmax), env.pos[:, sl])
            B["o"].append(o); B["s"].append(s); B["a"].append(an)
            B["lp"].append(lp.cpu().numpy()); B["v"].append(v.cpu().numpy()); B["m"].append(am)
            phi0 = env.phi()
            done, s_win = env.step(u)
            phi1 = np.where(done, 0.0, env.phi())
            r = sign * (np.where(done, np.where(s_win, 1.0, -1.0), 0.0) + args.gamma * phi1 - phi0)
            rew.append(r); dones.append(done)
            if done.any():
                w = s_win[done] if tm == "S" else ~s_win[done]
                wins.extend(w.tolist())
                env.reset_envs(done)
                obs2 = env.obs()
                opp.resample(done, obs2, cfg)
                reinit_scripted(fam, obs2, cfg, done)
        o, s, am, ub = inputs(env.obs())
        with torch.no_grad():
            v_last = critic(torch.as_tensor(s, device=DEV)).cpu().numpy()
        V = np.stack(B["v"]); R = np.stack(rew)[..., None]; D = np.stack(dones)[..., None].astype(float)
        adv = np.zeros_like(V); last = 0
        for k in reversed(range(T)):
            nv = v_last if k == T - 1 else V[k + 1]
            delta = R[k] + args.gamma * nv * (1 - D[k]) - V[k]
            last = delta + args.gamma * args.lam * (1 - D[k]) * last
            adv[k] = last
        ret = adv + V
        M = np.stack(B["m"]).reshape(-1)
        O = np.stack(B["o"]).reshape(-1, od)[M]
        S = np.stack(B["s"]).reshape(-1, sd + od)[M]
        A = np.stack(B["a"]).reshape(-1, 3)[M]
        LP = np.stack(B["lp"]).reshape(-1)[M]
        ADV = adv.reshape(-1)[M]; RET = ret.reshape(-1)[M]
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        tens = [torch.as_tensor(x, device=DEV, dtype=torch.float32) for x in (O, S, A, LP, ADV, RET)]
        n = len(O)
        warm = it < args.critic_warm
        kl_stop, kls = False, []
        for ep in range(4):
            perm = torch.randperm(n, device=DEV)
            for mb in perm.split(max(n // 4, 1)):
                o_, s_, a_, lp_, adv_, ret_ = (x[mb] for x in tens)
                mu, ls = actor(o_)
                dist = torch.distributions.Normal(mu, ls.exp())
                nlp = dist.log_prob(a_).sum(-1)
                ratio = (nlp - lp_).exp()
                pl = -torch.min(ratio * adv_, ratio.clamp(1 - args.clip, 1 + args.clip) * adv_).mean()
                vl = ((critic(s_) - ret_) ** 2).mean()
                ent = dist.entropy().sum(-1).mean()
                loss = 0.5 * vl if warm else pl + 0.5 * vl - args.ent * ent
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 0.5)
                opt.step()
                with torch.no_grad():
                    kl = float((lp_ - nlp).mean())
                kls.append(kl)
                if not warm and kl > 1.5 * args.target_kl:
                    kl_stop = True
                    break
            if kl_stop:
                break
        it += 1
        if it % 10 == 0:
            wr = float(np.mean(wins[-1500:])) if wins else float("nan")
            rec = dict(it=it, min=(time.time() - t0) / 60, win=wr, episodes=len(wins), pl=float(pl.detach()), vl=float(vl.detach()),
                       std=float(actor.log_std.exp().mean()), kl=float(np.mean(kls)), warm=warm)
            hist.append(rec)
            msg = json.dumps(rec)
            print(msg, flush=True); logf.write(msg + "\n"); logf.flush()
        el = (time.time() - t0) / 60
        if el >= args.snap_min * len(snaps) and el < args.minutes - 0.5 * args.snap_min:
            snapshot(el)
        if it % 25 == 0:
            save_ck(args.out, actor=actor.state_dict(), critic=critic.state_dict(), opt=opt.state_dict(),
                    base=base.tolist(), team=tm, it=it, hist=hist, done=False, meta=meta, snaps=snaps)
    meta["sec"] = time.time() - t0
    save_ck(args.out, actor=actor.state_dict(), critic=critic.state_dict(), opt=opt.state_dict(),
            base=base.tolist(), team=tm, it=it, hist=hist, done=True, meta=meta, snaps=snaps)
    print("done", it, (time.time() - t0) / 60, flush=True)


if __name__ == "__main__":
    main()
