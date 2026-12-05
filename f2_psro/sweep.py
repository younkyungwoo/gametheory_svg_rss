"""Abstract item (d): win rates over rho x N_G/N_S (3 Strikers, M = 1, everything else at the defaults).

Each cell (v_G, N_G) has v_S = 6 m/s fixed, so rho = v_G / 6.
- kin (T1): a 9x9 cross-play matrix between
    Strikers {4 scripted seeds} + {the 5 policies in supp(sigma_S*)},
    Guards   {4 scripted seeds} + {the 5 policies in supp(sigma_G*)}.
  Each entry has E matches; every entry of a cell uses the same initial states (common random numbers).
  From it we compute:
    seed_value: the value of the 4x4 scripted-seed game (each side picks its best seed mixture);
    pool_value: the value of the 9x9 game over seeds + 3v5 equilibrium-support policies (a restricted Nash);
    sigma_J:    J(sigma_S*, sigma_G*) with the weights frozen at the 3v5 / rho = 5/6 equilibrium (linear in the matrix).
  The sigma* policies were trained only at rho = 5/6, 3v5. Elsewhere they are fixed policies, not an equilibrium.
- quad (T2): sigma_S* vs sigma_G* on the MuJoCo quadrotor plant, on the same initial states as a kin run.

    python -m f2_psro.sweep --workers 36          # -> out/sweep.json, out/sweep_log.txt
    python -m f2_psro.sweep_figs                   # -> out/fig_sweep.{pdf,png}, out/table_sweep.tex
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import multiprocessing as mp
import time

import numpy as np

from svg.config import GameConfig
from svg.kin import KinSim
from svg.quad import QuadSim
from svg.runner import sample_init

from .analysis import instrumented_run, merge
from .evalcore import eval_task, mix_spec, make_policy
from .final_eval import load_state
from .policies import STRIKER_SEEDS, GUARD_SEEDS
from .psro import solve_zero_sum

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
V_G = [3.6, 4.2, 4.8, 5.0, 5.4]          # rho = 0.6, 0.7, 0.8, 0.833, 0.9
N_S = GameConfig().n_s
# N_G / N_S: 3 Strikers -> 1 .. 2; 2 Strikers -> 2.5 .. 4 (fewer than half the Guards)
N_G = [int(x) for x in os.environ["SVG_SWEEP_NG"].split(",")] if "SVG_SWEEP_NG" in os.environ else ([3, 4, 5, 6] if N_S == 3 else [5, 6, 7, 8])


def quad_task(args):
    """(specS, specG, E, seed, cfg_dict, plant) -> per-match arrays (same initial states for both plants)."""
    specS, specG, E, seed, cd, plant = args
    cfg = GameConfig(**cd)
    p0 = sample_init(cfg, E, np.random.default_rng(seed))
    if plant == "kin":
        pS = make_policy(specS, E, np.random.default_rng(seed + 1))
        pG = make_policy(specG, E, np.random.default_rng(seed + 2))
        m = instrumented_run(KinSim(cfg, E, record_envs=range(E)), pS, pG, cfg, p0, np.random.default_rng(seed + 3))
    else:
        outs = []
        for e in range(E):
            pS = make_policy(specS, 1, np.random.default_rng(seed + 10 * e + 1))
            pG = make_policy(specG, 1, np.random.default_rng(seed + 10 * e + 2))
            outs.append(instrumented_run(QuadSim(cfg), pS, pG, cfg, p0[e:e + 1], np.random.default_rng(seed + 10 * e + 3)))
        m = merge(outs)
    return {k: np.atleast_1d(m[k]).astype(float).tolist() for k in ("striker_win", "friendly", "boundary", "cross", "deadlocks")}


def run_task(t):
    kind, key, args = t
    return kind, key, (eval_task(args) if kind == "kin" else quad_task(args))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=36)
    ap.add_argument("--E", type=int, default=128, help="matches per task")
    ap.add_argument("--chunks", type=int, default=2, help="tasks per matrix entry (E x chunks matches)")
    ap.add_argument("--n_quad", type=int, default=100)
    a = ap.parse_args()
    log_f = open(os.path.join(OUT, "sweep_log.txt"), "a")

    def log(s):
        line = f"[{time.strftime('%H:%M:%S')}] {s}"
        print(line, flush=True)
        log_f.write(line + "\n"); log_f.flush()

    st, M, popS, popG, sS, sG, v = load_state()
    supS = [i for i in np.argsort(-sS) if sS[i] > 1e-3]
    supG = [i for i in np.argsort(-sG) if sG[i] > 1e-3]
    rowsS = [(n, mix_spec("S", t[None])) for n, t in STRIKER_SEEDS.items()] + \
            [(st["namesS"][i], mix_spec("S", popS[i][None])) for i in supS]
    colsG = [(n, mix_spec("G", t[None])) for n, t in GUARD_SEEDS.items()] + \
            [(st["namesG"][i], mix_spec("G", popG[i][None])) for i in supG]
    wS = np.r_[np.zeros(len(STRIKER_SEEDS)), sS[supS] / sS[supS].sum()]
    wG = np.r_[np.zeros(len(GUARD_SEEDS)), sG[supG] / sG[supG].sum()]
    specS, specG = mix_spec("S", popS, sS), mix_spec("G", popG, sG)
    log(f"sweep: v_G {V_G} x N_G {N_G}; rows {[r[0] for r in rowsS]}; cols {[c[0] for c in colsG]}")

    tasks = []
    for vg in V_G:
        for ng in N_G:
            cd = dict(v_g=vg, n_g=ng)
            for i, (_, sp) in enumerate(rowsS):
                for j, (_, gp) in enumerate(colsG):
                    for c in range(a.chunks):
                        tasks.append(("kin", (vg, ng, i, j), (sp, gp, a.E, 3_000_000 + 1000 * c, cd)))
            for c in range(a.n_quad // 10):
                for plant in ("quad", "kin_q"):
                    tasks.append((plant, (vg, ng), (specS, specG, 10, 4_000_000 + 1000 * c, cd,
                                                    "quad" if plant == "quad" else "kin")))
    # quad tasks first so the long tail is the short kin tasks
    tasks.sort(key=lambda t: t[0] == "kin")
    log(f"{len(tasks)} tasks on {a.workers} workers")
    t0 = time.time()
    J = {}
    Q = {}
    ctx = mp.get_context("fork")
    with ctx.Pool(a.workers) as pool:
        for n_done, (kind, key, r) in enumerate(pool.imap_unordered(run_task, tasks, chunksize=1), 1):
            if kind == "kin":
                J.setdefault(key, []).append(r)
            else:
                Q.setdefault((kind,) + key, []).append(r)
            if n_done % 200 == 0 or n_done == len(tasks):
                el = time.time() - t0
                log(f"  {n_done}/{len(tasks)} tasks, {el:.0f}s elapsed, ~{el / n_done * (len(tasks) - n_done):.0f}s left")

    cells = []
    for vg in V_G:
        for ng in N_G:
            nS, nG = len(rowsS), len(colsG)
            Jm = np.zeros((nS, nG)); bnd = np.zeros((nS, nG)); ff = np.zeros((nS, nG)); cr = np.zeros((nS, nG))
            for i in range(nS):
                for j in range(nG):
                    rs = J[(vg, ng, i, j)]
                    Jm[i, j] = np.mean([r["J"] for r in rs])
                    bnd[i, j] = np.mean([r["bnd"] for r in rs]); ff[i, j] = np.mean([r["ff"] for r in rs])
                    cr[i, j] = np.mean([r["cross"] for r in rs])
            k = len(STRIKER_SEEDS)
            xs, ys, v_seed = solve_zero_sum(Jm[:k, :k])
            xp, yp, v_pool = solve_zero_sum(Jm)
            sigJ = float(wS @ Jm @ wG)

            def agg(plant):
                rs = Q[(plant, vg, ng)]
                cat = {f: np.concatenate([r[f] for r in rs]) for f in rs[0]}
                return dict(n=int(len(cat["striker_win"])), striker_win=float(cat["striker_win"].mean()),
                            friendly=float(cat["friendly"].mean()), boundary=float(cat["boundary"].mean()),
                            cross=float(cat["cross"].mean()), deadlocks=float(cat["deadlocks"].mean()))
            cell = dict(v_g=vg, rho=vg / 6.0, n_s=N_S, n_g=ng, ratio=ng / N_S,
                        J=Jm.tolist(), boundary=bnd.tolist(), friendly=ff.tolist(), cross=cr.tolist(),
                        seed_value=float(v_seed), seed_sigS=xs.tolist(), seed_sigG=ys.tolist(),
                        pool_value=float(v_pool), pool_sigS=xp.tolist(), pool_sigG=yp.tolist(),
                        sigma_J=sigJ, quad=agg("quad"), kin_same_states=agg("kin_q"))
            cells.append(cell)
            log(f"rho={vg/6:.3f} N_G={ng}: seed game win {(v_seed+1)/2:.2f}, pool game win {(v_pool+1)/2:.2f}, "
                f"sigma* kin win {(sigJ+1)/2:.2f}, sigma* quad win {cell['quad']['striker_win']:.2f} "
                f"(kin same states {cell['kin_same_states']['striker_win']:.2f}), max bnd {bnd.max():.3f}, max ff {ff.max():.3f}, "
                f"quad ff {cell['quad']['friendly']:.3f} bnd {cell['quad']['boundary']:.3f}")
    res = dict(rows=[r[0] for r in rowsS], cols=[c[0] for c in colsG], wS=wS.tolist(), wG=wG.tolist(),
               E_per_entry=a.E * a.chunks, n_quad=a.n_quad, v_s=6.0, cells=cells, wall_s=time.time() - t0)
    with open(os.path.join(OUT, "sweep.json"), "w") as f:
        json.dump(res, f, indent=1)
    log(f"done in {time.time() - t0:.0f}s -> out/sweep.json")


if __name__ == "__main__":
    main()
