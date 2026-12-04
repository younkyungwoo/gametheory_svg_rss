"""PSRO (Algorithm 1 of the tech report) with the within-team CBF safety layer in
the loop, over the parameterized scripted policy families.

  populations seeded with scripted experts -> cross-play matrix (KinSim, common
  random numbers) -> zero-sum meta-Nash by LP -> CEM best responses against the
  opponent meta-mixture -> estimated exploitability -> grow populations.

Run:  python -m f2_psro.psro --iters 12 --workers 18
State is saved after every iteration to f2_psro/out/psro_state.json.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import multiprocessing as mp
import time

import numpy as np
from scipy.optimize import linprog

from .evalcore import eval_task, mix_spec
from .policies import STRIKER_SEEDS, GUARD_SEEDS, DS, DG

OUT = os.path.join(os.path.dirname(__file__), "out")


# ---------------------------------------------------------------- meta-solver
def solve_zero_sum(M):
    """Row player maximizes x^T M y. Returns (x, y, value)."""
    M = np.asarray(M, float)
    n, m = M.shape
    # row: max v s.t. M^T x >= v, sum x = 1
    c = np.r_[np.zeros(n), -1.0]
    A = np.c_[-M.T, np.ones(m)]
    res = linprog(c, A_ub=A, b_ub=np.zeros(m), A_eq=np.r_[np.ones(n), 0.0][None], b_eq=[1.0],
                  bounds=[(0, None)] * n + [(None, None)], method="highs")
    x = np.maximum(res.x[:n], 0); x /= x.sum()
    c = np.r_[np.zeros(m), 1.0]
    A = np.c_[M, -np.ones(n)]
    res2 = linprog(c, A_ub=A, b_ub=np.zeros(n), A_eq=np.r_[np.ones(m), 0.0][None], b_eq=[1.0],
                   bounds=[(0, None)] * m + [(None, None)], method="highs")
    y = np.maximum(res2.x[:m], 0); y /= y.sum()
    return x, y, float(x @ M @ y)


# ---------------------------------------------------------------- CEM oracle
def cem_best_response(pool, team, opp_spec, d, iters=8, popsize=36, n_elite=8, E=128,
                      init_means=(), seed=0, log=None, extra_eval_E=512, eval_seed=None):
    """Maximize (team S) or minimize (team G) J against a fixed opponent spec."""
    rng = np.random.default_rng(seed)
    sign = 1.0 if team == "S" else -1.0
    starts = [np.asarray(m, float) for m in init_means]
    mu = starts[0] if starts else np.full(d, 0.5)
    sd = np.full(d, 0.3)
    best_th, best_val = mu.copy(), -np.inf
    for it in range(iters):
        cand = np.clip(mu + sd * rng.standard_normal((popsize, d)), 0, 1)
        if it == 0:
            for k, s in enumerate(starts[:popsize // 3]):
                cand[k] = s
        cand[-1] = best_th
        cseed = int(rng.integers(1 << 30))
        tasks = []
        nch = max(1, E // 128)
        for th in cand:
            spec = mix_spec(team, th[None])
            for c in range(nch):
                tasks.append((spec, opp_spec, 128, cseed + c) if team == "S" else (opp_spec, spec, 128, cseed + c))
        outv = np.array([r["J"] for r in pool.map(eval_task, tasks)]).reshape(popsize, nch)
        vals = outv.mean(1) * sign
        order = np.argsort(-vals)
        el = cand[order[:n_elite]]
        mu = 0.7 * el.mean(0) + 0.3 * mu
        sd = np.maximum(0.7 * el.std(0) + 0.3 * sd, 0.04)
        if vals[order[0]] > best_val:
            best_val, best_th = vals[order[0]], cand[order[0]].copy()
        if log:
            log(f"    CEM[{team}] it={it} best={sign*vals[order[0]]:+.3f} mean={sign*vals.mean():+.3f} sd={sd.mean():.3f}")
    # unbiased re-evaluation of the best candidate on fresh seeds
    spec = mix_spec(team, best_th[None])
    n_chunks = max(1, extra_eval_E // 128)
    es = seed if eval_seed is None else eval_seed
    tasks = [((spec, opp_spec, 128, 10_000_000 + es * 100 + k) if team == "S"
              else (opp_spec, spec, 128, 10_000_000 + es * 100 + k)) for k in range(n_chunks)]
    J = float(np.mean([r["J"] for r in pool.map(eval_task, tasks)]))
    return best_th, J


# ---------------------------------------------------------------- matrix
def fill_matrix(pool, popS, popG, M_old, E, seed):
    nS, nG = len(popS), len(popG)
    M = np.full((nS, nG), np.nan)
    if M_old is not None:
        a, b = M_old.shape
        M[:a, :b] = M_old
    tasks, idx = [], []
    for i in range(nS):
        for j in range(nG):
            if np.isnan(M[i, j]):
                for k in range(E // 128):
                    tasks.append((mix_spec("S", popS[i][None]), mix_spec("G", popG[j][None]), 128, seed + k))
                    idx.append((i, j))
    if tasks:
        out = pool.map(eval_task, tasks)
        acc = {}
        for (i, j), r in zip(idx, out):
            acc.setdefault((i, j), []).append(r["J"])
        for (i, j), v in acc.items():
            M[i, j] = float(np.mean(v))
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--E_matrix", type=int, default=256)
    ap.add_argument("--cem_iters", type=int, default=8)
    ap.add_argument("--cem_pop", type=int, default=36)
    ap.add_argument("--cem_E", type=int, default=256)
    ap.add_argument("--br_eval_E", type=int, default=1024)
    # Guard-oracle budget (the Guard CEM converged prematurely in iters 0-7, see README)
    ap.add_argument("--cem_iters_G", type=int, default=0, help="0 = same as --cem_iters")
    ap.add_argument("--cem_pop_G", type=int, default=0, help="0 = same as --cem_pop")
    ap.add_argument("--cem_restarts_G", type=int, default=1, help="restart 0 warm-started, others random-init")
    ap.add_argument("--time_budget_min", type=float, default=150)
    ap.add_argument("--out", default=os.path.join(OUT, "psro_state.json"))
    ap.add_argument("--resume", action="store_true", help="continue from --out if it exists")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, "psro_log.txt"), "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n"); logf.flush()

    popS = [np.asarray(v) for v in STRIKER_SEEDS.values()]
    popG = [np.asarray(v) for v in GUARD_SEEDS.values()]
    namesS, namesG = list(STRIKER_SEEDS), list(GUARD_SEEDS)
    M = None
    hist = []
    k0 = 0
    if args.resume and os.path.exists(args.out):
        st = json.load(open(args.out))
        popS = [np.asarray(v) for v in st["popS"]] + [np.asarray(st["last_brS"])]
        popG = [np.asarray(v) for v in st["popG"]] + [np.asarray(st["last_brG"])]
        hist = st["hist"]
        k0 = hist[-1]["iter"] + 1
        namesS = st["namesS"] + [f"BR_S{k0-1}"]
        namesG = st["namesG"] + [f"BR_G{k0-1}"]
        M = np.array(st["M"])
        log(f"resumed from {args.out}: next iter {k0}, |PiS|={len(popS)} |PiG|={len(popG)}")
    t_start = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(args.workers) as pool:
        for k in range(k0, args.iters + 1):
            t0 = time.time()
            M = fill_matrix(pool, popS, popG, M, args.E_matrix, seed=12345)
            sS, sG, v = solve_zero_sum(M)
            log(f"[iter {k}] |PiS|={len(popS)} |PiG|={len(popG)} meta-value v={v:+.3f} "
                f"(striker win {0.5*(v+1):.3f}) matrix {time.time()-t0:.0f}s")
            log("   sigma_S: " + ", ".join(f"{namesS[i]}:{sS[i]:.2f}" for i in np.nonzero(sS > 1e-3)[0]))
            log("   sigma_G: " + ", ".join(f"{namesG[j]}:{sG[j]:.2f}" for j in np.nonzero(sG > 1e-3)[0]))
            specS, specG = mix_spec("S", np.array(popS), sS), mix_spec("G", np.array(popG), sG)
            # best responses (warm-started from the best population members vs the mixture)
            initS = [popS[i] for i in np.argsort(-(M @ sG))[:3]]
            initG = [popG[j] for j in np.argsort(sS @ M)[:3]]
            brS, J_brS = cem_best_response(pool, "S", specG, DS, iters=args.cem_iters, popsize=args.cem_pop,
                                           init_means=initS, seed=1000 + k, log=log, E=args.cem_E,
                                           extra_eval_E=args.br_eval_E)
            brG, J_brG, J_rG = None, np.inf, []
            rr = np.random.default_rng(31337 + k)
            for r in range(args.cem_restarts_G):
                th, J = cem_best_response(pool, "G", specS, DG, iters=args.cem_iters_G or args.cem_iters,
                                          popsize=args.cem_pop_G or args.cem_pop,
                                          init_means=initG if r == 0 else [rr.uniform(0.1, 0.9, DG)],
                                          seed=2000 + k + 7919 * r, log=log, E=args.cem_E,
                                          extra_eval_E=args.br_eval_E, eval_seed=2000 + k)
                J_rG.append(J)
                if args.cem_restarts_G > 1:
                    log(f"    CEM[G] restart {r}: J={J:+.3f}")
                if J < J_brG:
                    brG, J_brG = th, J
            expl = J_brS - J_brG
            rec = dict(iter=k, nS=len(popS), nG=len(popG), v=v, J_brS=J_brS, J_brG=J_brG, expl=expl,
                       gap_S=J_brS - v, gap_G=v - J_brG,
                       sigmaS=sS.tolist(), sigmaG=sG.tolist(), sec=time.time() - t0,
                       J_brG_restarts=J_rG, workers=args.workers)
            hist.append(rec)
            log(f"   BR_S J={J_brS:+.3f}  BR_G J={J_brG:+.3f}  Expl={expl:.3f}  ({time.time()-t0:.0f}s)")
            state = dict(popS=[p.tolist() for p in popS], popG=[p.tolist() for p in popG],
                         namesS=namesS, namesG=namesG, M=M.tolist(), hist=hist,
                         last_brS=brS.tolist(), last_brG=brG.tolist())
            with open(args.out + ".tmp", "w") as f:
                json.dump(state, f)
            os.replace(args.out + ".tmp", args.out)
            if k == args.iters or (time.time() - t_start) / 60 > args.time_budget_min:
                break
            popS.append(brS); namesS.append(f"BR_S{k}")
            popG.append(brG); namesG.append(f"BR_G{k}")
    log(f"done in {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
