"""Post-PSRO evaluation (Stages 4 and 5 of the tech report, at preliminary scale).

  1. Final meta-Nash (sigma_S*, sigma_G*) from the PSRO matrix.
  2. Independent exploiters (fresh CEM, larger budget, two restarts) against
     sigma_S*, sigma_G* and against the MAPPO policies -> exploitability.
  3. MuJoCo quadrotor validation: the same initial conditions in KinSim and
     QuadSim for each pairing (>= 100 matches), with behavior/safety metrics.
  4. Representative QuadSim trajectories (+ MP4 / HTML via svg.render).
Run:  python -m f2_psro.final_eval --workers 18 [--skip_exploit] [--skip_quad]
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
import multiprocessing as mp
import time

import numpy as np

from svg.config import GameConfig
from svg.quad import QuadSim
from svg.runner import sample_init, save_traj

from .analysis import behavior_task, merge, summarize_behavior, instrumented_run
from .evalcore import eval_task, mix_spec, make_policy
from .policies import STRIKER_SEEDS, GUARD_SEEDS, DS, DG
from .psro import solve_zero_sum, cem_best_response

OUT = os.environ.get("F2_OUT", os.path.join(os.path.dirname(__file__), "out"))


def load_state():
    with open(os.path.join(OUT, "psro_state.json")) as f:
        st = json.load(f)
    M = np.array(st["M"])
    popS, popG = np.array(st["popS"])[:M.shape[0]], np.array(st["popG"])[:M.shape[1]]
    sS, sG, v = solve_zero_sum(M)
    return st, M, popS, popG, sS, sG, v


def _dump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


EX = dict(iters=10, popsize=36, E=256, restarts=2, final_E=2048)


def exploiter(pool, team, opp_spec, d, seed, log, init_pop=()):
    """Best of restarts: warm start from the population/seeds, then random init."""
    best = (None, -np.inf if team == "S" else np.inf)
    for r, init in enumerate([init_pop, ()][:EX["restarts"]]):
        th, J = cem_best_response(pool, team, opp_spec, d, iters=EX["iters"], popsize=EX["popsize"], E=EX["E"],
                                  init_means=list(init), seed=seed + 17 * r, log=log, extra_eval_E=EX["final_E"])
        log(f"  exploiter[{team}] restart{r}: J={J:+.3f}")
        if (team == "S" and J > best[1]) or (team == "G" and J < best[1]):
            best = (th, J)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--skip_exploit", action="store_true")
    ap.add_argument("--skip_quad", action="store_true")
    ap.add_argument("--n_quad", type=int, default=200)
    ap.add_argument("--mappo", default=os.path.join(OUT, "mappo.pt"))
    ap.add_argument("--ex_iters", type=int, default=14)
    ap.add_argument("--ex_pop", type=int, default=36)
    ap.add_argument("--ex_E", type=int, default=256)
    ap.add_argument("--ex_restarts", type=int, default=2)
    ap.add_argument("--ex_final_E", type=int, default=2048)
    ap.add_argument("--tag", default="final_eval")
    ap.add_argument("--mappo_restarts", type=int, default=1)
    ap.add_argument("--mappo_gbr", default=os.path.join(OUT, "mappo_gbr.pt"))
    args = ap.parse_args()
    EX.update(iters=args.ex_iters, popsize=args.ex_pop, E=args.ex_E, restarts=args.ex_restarts, final_E=args.ex_final_E)
    logf = open(os.path.join(OUT, f"{args.tag}_log.txt"), "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    st, M, popS, popG, sS, sG, v = load_state()
    names_S, names_G = st["namesS"][:len(popS)], st["namesG"][:len(popG)]
    specS, specG = mix_spec("S", popS, sS), mix_spec("G", popG, sG)
    have_mappo = os.path.exists(args.mappo)
    mS = {"kind": "mappo", "team": "S", "path": args.mappo}
    mG = {"kind": "mappo", "team": "G", "path": args.mappo}
    have_gbr = os.path.exists(args.mappo_gbr)
    gG = {"kind": "mappo", "team": "G", "path": args.mappo_gbr, "deterministic": True}
    res_path = os.path.join(OUT, f"{args.tag}.json")
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    res["meta"] = dict(v=v, sigmaS={names_S[i]: float(sS[i]) for i in np.nonzero(sS > 1e-3)[0]},
                       sigmaG={names_G[j]: float(sG[j]) for j in np.nonzero(sG > 1e-3)[0]},
                       n_pop=[len(popS), len(popG)])
    log(f"final meta value v={v:+.3f}  supports S={res['meta']['sigmaS']} G={res['meta']['sigmaG']}")
    ctx = mp.get_context("fork")
    with ctx.Pool(args.workers) as pool:
        # ---- value of the final pair on fresh seeds
        J_star = float(np.mean([r["J"] for r in pool.map(eval_task, [(specS, specG, 128, 5_000_000 + k) for k in range(16)])]))
        res["meta"]["J_final_fresh"] = J_star
        log(f"J(sigma_S*, sigma_G*) fresh = {J_star:+.3f}")
        if not args.skip_exploit:
            t0 = time.time()
            ex = res.get("exploit", {})
            initS = [popS[i] for i in np.argsort(-sS)[:3]]
            initG = [popG[j] for j in np.argsort(-sG)[:3]]
            if "psro" not in ex or ex["psro"].get("n_pop") != [len(popS), len(popG)]:
                _, J_bS = exploiter(pool, "S", specG, DS, 777, log, init_pop=initS)
                _, J_bG = exploiter(pool, "G", specS, DG, 778, log, init_pop=initG)
                ex["psro"] = dict(J_brS=J_bS, J_brG=J_bG, expl=J_bS - J_bG, J_self=J_star, n_pop=[len(popS), len(popG)])
                log(f"PSRO final: exploiter S {J_bS:+.3f}, exploiter G {J_bG:+.3f}, Expl={J_bS-J_bG:.3f} ({time.time()-t0:.0f}s)")
                res["exploit"] = ex
                _dump(res, res_path)
            if have_mappo and "mappo" not in ex:
                EX["restarts"] = args.mappo_restarts
                J_mm = float(np.mean([r["J"] for r in pool.map(eval_task, [(mS, mG, 128, 6_000_000 + k) for k in range(16)])]))
                _, J_bS = exploiter(pool, "S", mG, DS, 779, log, init_pop=initS)
                _, J_bG = exploiter(pool, "G", mS, DG, 780, log, init_pop=initG)
                ex["mappo"] = dict(J_brS=J_bS, J_brG=J_bG, expl=J_bS - J_bG, J_self=J_mm)
                # cross-play MAPPO vs PSRO meta-strategies
                ex["mappoS_vs_sigmaG"] = float(np.mean([r["J"] for r in pool.map(eval_task, [(mS, specG, 128, 7_000_000 + k) for k in range(8)])]))
                ex["sigmaS_vs_mappoG"] = float(np.mean([r["J"] for r in pool.map(eval_task, [(specS, mG, 128, 7_100_000 + k) for k in range(8)])]))
                log(f"MAPPO: self J={J_mm:+.3f}, exploiter S {J_bS:+.3f}, exploiter G {J_bG:+.3f}, Expl={J_bS-J_bG:.3f}; "
                    f"MAPPO_S vs sigma_G* {ex['mappoS_vs_sigmaG']:+.3f}, sigma_S* vs MAPPO_G {ex['sigmaS_vs_mappoG']:+.3f}")
            if have_gbr and "mappo_gbr" not in ex:
                # MAPPO Guards trained as a best response to the PSRO Striker population (Guard side only)
                t0 = time.time()
                EX["restarts"] = 2
                J_self = float(np.mean([r["J"] for r in pool.map(eval_task, [(specS, gG, 128, 7_200_000 + k) for k in range(16)])]))
                _, J_bS = exploiter(pool, "S", gG, DS, 781, log, init_pop=initS)
                ex["mappo_gbr"] = dict(J_vs_sigmaS=J_self, J_brS=J_bS)
                log(f"MAPPO-G (BR to PSRO Strikers): J(sigma_S*, G)={J_self:+.3f}, exploiter S {J_bS:+.3f} "
                    f"[compare sigma_G*: J={J_star:+.3f}, exploiter S {ex.get('psro', {}).get('J_brS', float('nan')):+.3f}] "
                    f"({time.time()-t0:.0f}s)")
                res["exploit"] = ex
                _dump(res, res_path)
            res["exploit"] = ex
            _dump(res, res_path)

        if not args.skip_quad and "validation" not in res:
            pair = {"sigmaS* vs sigmaG*": (specS, specG)}
            for gn, gt in GUARD_SEEDS.items():
                pair[f"sigmaS* vs {gn}"] = (specS, mix_spec("G", gt[None]))
            for sn, stt in STRIKER_SEEDS.items():
                pair[f"{sn} vs sigmaG*"] = (mix_spec("S", stt[None]), specG)
            if have_mappo:
                pair["MAPPO_S vs MAPPO_G"] = (mS, mG)
                pair["MAPPO_S vs sigmaG*"] = (mS, specG)
                pair["sigmaS* vs MAPPO_G"] = (specS, mG)
            if have_gbr:
                pair["sigmaS* vs MAPPO_Gbr"] = (specS, gG)
            chunk = 10
            nchunks = args.n_quad // chunk
            tasks, keys = [], []
            for name, (a, b) in pair.items():
                for c in range(nchunks):
                    for plant in ("quad", "kin"):
                        tasks.append((a, b, chunk, 900_000 + 1000 * c, plant))
                        keys.append((name, plant))
            t0 = time.time()
            outs = pool.map(behavior_task, tasks, chunksize=1)
            log(f"quad/kin validation: {len(tasks)} tasks in {time.time()-t0:.0f}s")
            agg = {}
            for (name, plant), o in zip(keys, outs):
                agg.setdefault(name, {}).setdefault(plant, []).append(o)
            val = {}
            for name, d in agg.items():
                val[name] = {plant: summarize_behavior(merge(lst)) for plant, lst in d.items()}
                log(f"  {name:26s} quad win={val[name]['quad']['striker_win']:.2f} kin win={val[name]['kin']['striker_win']:.2f} "
                    f"ff={val[name]['quad']['friendly_fire_per_match']:.2f} bnd={val[name]['quad']['boundary_exits_per_match']:.2f}")
            res["validation"] = val
            _dump(res, res_path)
    log("final_eval done")


if __name__ == "__main__":
    main()
