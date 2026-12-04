"""Shared helpers for the MAPPO-oracle PSRO (n3): state I/O, matrix filling, CEM (time-capped,
both teams in one pool.map), trainer launching, best-response evaluation."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import subprocess
import sys
import time

import numpy as np

from f2_psro.psro import solve_zero_sum                      # LP meta-solver (HiGHS)
from f2_psro.policies import DS, DG

from .agents import pmix_spec, theta_member, eval_task

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("N3_OUT", os.path.join(HERE, "out"))
CK = os.path.join(OUT, "ckpt")
F2_STATE = os.path.join(ROOT, "f2_psro", "out", "psro_state.json")
PY = os.path.join(ROOT, ".venv", "bin", "python")
MATRIX_SEED = 12345            # same CRN seeds as the CEM-PSRO matrix -> its 17x17 entries are reused


def dump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def f2_population():
    st = json.load(open(F2_STATE))
    M = np.array(st["M"])
    mS = [theta_member(n, t) for n, t in zip(st["namesS"][:M.shape[0]], st["popS"][:M.shape[0]])]
    mG = [theta_member(n, t) for n, t in zip(st["namesG"][:M.shape[1]], st["popG"][:M.shape[1]])]
    return mS, mG, M


def fill_matrix(pool, mS, mG, M_old, E=512, seed=MATRIX_SEED, log=print):
    nS, nG = len(mS), len(mG)
    M = np.full((nS, nG), np.nan)
    if M_old is not None:
        a, b = np.shape(M_old)
        M[:a, :b] = M_old
    tasks, idx = [], []
    for i in range(nS):
        for j in range(nG):
            if np.isnan(M[i, j]):
                for k in range(E // 128):
                    tasks.append((pmix_spec("S", [mS[i]]), pmix_spec("G", [mG[j]]), 128, seed + k))
                    idx.append((i, j))
    if tasks:
        t0 = time.time()
        out = pool.map(eval_task, tasks, chunksize=1)
        acc = {}
        for (i, j), r in zip(idx, out):
            acc.setdefault((i, j), []).append(r["J"])
        for (i, j), v in acc.items():
            M[i, j] = float(np.mean(v))
        log(f"   matrix: {len(acc)} new entries ({len(tasks)} x 128 matches) in {time.time()-t0:.0f}s")
    return M


def best_member(M, sS, sG, team):
    """Population member with the best payoff against the opponent meta-strategy (ties -> larger own weight)."""
    if team == "S":
        val = M @ sG
        key = np.round(val, 6) + 1e-9 * sS
        return int(np.argmax(key)), val
    val = sS @ M
    key = -np.round(val, 6) + 1e-9 * sG
    return int(np.argmax(key)), val


def cem_two_team(pool, oppG, oppS, initS, initG, iters=8, popsize=30, E=256, seed=0, deadline=None, log=print,
                 teams=("S", "G")):
    """Independent CEM searches over the scripted families for both teams, interleaved in one pool.map
    per iteration (keeps every worker busy). Returns {team: (theta, train_value, iters_done)}."""
    rng = np.random.default_rng(seed)
    d = {"S": DS, "G": DG}
    opp = {"S": oppG, "G": oppS}
    sign = {"S": 1.0, "G": -1.0}
    st = {}
    for tm in teams:
        starts = [np.asarray(m, float) for m in (initS if tm == "S" else initG)]
        st[tm] = dict(mu=starts[0] if starts else np.full(d[tm], 0.5), sd=np.full(d[tm], 0.3), starts=starts,
                      best=(starts[0] if starts else np.full(d[tm], 0.5)).copy(), best_val=-np.inf)
    nch = max(1, E // 128)
    done_it = 0
    for it in range(iters):
        if deadline is not None and time.time() > deadline:
            log(f"    CEM stopped by the time cap after {it} iterations")
            break
        tasks, keys, cands = [], [], {}
        cseed = int(rng.integers(1 << 30))
        for tm in teams:
            s = st[tm]
            cand = np.clip(s["mu"] + s["sd"] * rng.standard_normal((popsize, d[tm])), 0, 1)
            if it == 0:
                for k, x in enumerate(s["starts"][:popsize // 3]):
                    cand[k] = x
            cand[-1] = s["best"]
            cands[tm] = cand
            for ci, th in enumerate(cand):
                spec = pmix_spec(tm, [theta_member("cand", th)])
                for c in range(nch):
                    tasks.append((spec, opp[tm], 128, cseed + c) if tm == "S" else (opp[tm], spec, 128, cseed + c))
                    keys.append((tm, ci))
        out = pool.map(eval_task, tasks, chunksize=1)
        for tm in teams:
            vals = np.array([r["J"] for (t2, ci), r in zip(keys, out) if t2 == tm]).reshape(popsize, nch).mean(1) * sign[tm]
            s, cand = st[tm], cands[tm]
            order = np.argsort(-vals)
            el = cand[order[:max(2, popsize // 4)]]
            s["mu"] = 0.7 * el.mean(0) + 0.3 * s["mu"]
            s["sd"] = np.maximum(0.7 * el.std(0) + 0.3 * s["sd"], 0.04)
            if vals[order[0]] > s["best_val"]:
                s["best_val"], s["best"] = vals[order[0]], cand[order[0]].copy()
            log(f"    CEM[{tm}] it={it} best={sign[tm]*vals[order[0]]:+.3f} mean={sign[tm]*vals.mean():+.3f} sd={s['sd'].mean():.3f}")
        done_it = it + 1
    return {tm: (st[tm]["best"], float(sign[tm] * st[tm]["best_val"]), done_it) for tm in teams}


def launch_trainer(team, opp_path, out_path, minutes, seed, base_path="", init_path="", extra=()):
    cmd = [PY, "-m", "n3_mappo_psro.rbr", "--team", team, "--opp", opp_path, "--out", out_path,
           "--minutes", str(minutes), "--seed", str(seed)] + list(extra)
    if init_path:
        cmd += ["--init", init_path]
    else:
        cmd += ["--base", base_path]
    env = dict(os.environ, PYTHONPATH=ROOT, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    logf = open(out_path.replace(".pt", "_stdout.txt"), "a")
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    return p.pid


def pid_alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:                                   # reap if it is our zombie child
        r = os.waitpid(pid, os.WNOHANG)
        if r[0] == pid:
            return False
    except ChildProcessError:
        pass
    return True


def ck_done(path):
    if not os.path.exists(path):
        return False
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return bool(ck.get("done", False))


def ck_meta(path):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return dict(it=ck["it"], hist=ck["hist"], meta=ck.get("meta", {}), base=ck["base"])


def rmappo_member(name, path, det=True):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return {"name": name, "type": "rmappo", "base": ck["base"], "path": path, "det": bool(det)}


def eval_vs(pool, team, member_spec, opp_spec, n_chunks, seed0):
    tasks = [((member_spec, opp_spec, 128, seed0 + c) if team == "S" else (opp_spec, member_spec, 128, seed0 + c))
             for c in range(n_chunks)]
    return float(np.mean([r["J"] for r in pool.map(eval_task, tasks, chunksize=1)]))


def pick_mode(pool, team, name, path, opp_spec, seed0, n_chunks=4):
    """Deterministic (mean action) vs stochastic execution, chosen on separate selection seeds."""
    sign = 1.0 if team == "S" else -1.0
    vals = {}
    for det in (True, False):
        vals[det] = eval_vs(pool, team, pmix_spec(team, [rmappo_member(name, path, det)]), opp_spec, n_chunks, seed0)
    det = max(vals, key=lambda k: sign * vals[k])
    return det, {("det" if k else "stoch"): v for k, v in vals.items()}


def snapshots(path):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return [s["path"] for s in ck.get("snaps", [])] + [path], [s["min"] for s in ck.get("snaps", [])] + [ck["hist"][-1]["min"] if ck["hist"] else 0.0]


def select_snapshot(pool, team, name, path, opp_spec, seed0, incumbent, n_chunks=4):
    """Oracle output = the best of {incumbent (best existing population member vs the opponent mixture), the
    trainer's snapshots (warm start, every snap_min minutes, final actor; mean action)}, ranked on separate selection
    seeds common to all candidates. Returns (index into candidates, member dict or None if the incumbent won, info)."""
    sign = 1.0 if team == "S" else -1.0
    paths, mins = snapshots(path)
    cands = [incumbent] + [rmappo_member(f"{name}_s{i}", p, True) for i, p in enumerate(paths)]
    tasks, keys = [], []
    for i, m in enumerate(cands):
        spec = pmix_spec(team, [m])
        for c in range(n_chunks):
            tasks.append((spec, opp_spec, 128, seed0 + c) if team == "S" else (opp_spec, spec, 128, seed0 + c))
            keys.append(i)
    out = pool.map(eval_task, tasks, chunksize=1)
    vals = np.array([np.mean([r["J"] for k, r in zip(keys, out) if k == i]) for i in range(len(cands))])
    best = int(np.argmax(sign * vals))           # first max -> the incumbent wins ties
    memb = None if best == 0 else dict(cands[best], name=name)
    return best, memb, dict(incumbent=incumbent["name"], paths=paths, minutes=mins, J_sel=vals.tolist())
