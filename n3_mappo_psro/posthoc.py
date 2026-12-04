"""Paired (common-seed) re-analysis of every PSRO iteration: per-chunk values of J(sigma_S, sigma_G), of the
incumbent (best existing member, the MAPPO warm start) and of both oracles' best responses on the iteration's
2048 BR-evaluation seeds, so that BR improvements over the incumbent come with paired standard errors.
Deterministic (same seeds as psro_mappo.py), resumable, writes out/posthoc.json.
Run:  python -m n3_mappo_psro.posthoc --workers 2
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import multiprocessing as mp

import numpy as np

from .agents import pmix_spec, theta_member, eval_task
from .common import OUT, dump

RES = os.path.join(OUT, "posthoc.json")


def chunks(pool, team, spec, opp, n, seed0):
    tasks = [((spec, opp, 128, seed0 + c) if team == "S" else (opp, spec, 128, seed0 + c)) for c in range(n)]
    return [r["J"] for r in pool.map(eval_task, tasks, chunksize=1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n_chunks", type=int, default=16)
    args = ap.parse_args()
    st = json.load(open(os.path.join(OUT, "state.json")))
    res = json.load(open(RES)) if os.path.exists(RES) else {}
    with mp.get_context("fork").Pool(args.workers) as pool:
        for h in st["hist"]:
            k = h["iter"]
            if str(k) in res:
                continue
            idir = os.path.join(OUT, f"iter{k:02d}")
            sS, sG = json.load(open(os.path.join(idir, "sigmaS.json"))), json.load(open(os.path.join(idir, "sigmaG.json")))
            seed = 30_000_000 + 1000 * k
            n = args.n_chunks
            r = dict(J_sigma=chunks(pool, "S", sS, sG, n, seed))
            for tm in "SG":
                opp = sG if tm == "S" else sS
                inc = h["warm"][tm]["incumbent"]
                r[f"inc_{tm}"] = chunks(pool, tm, pmix_spec(tm, [inc]), opp, n, seed)
                r[f"inc_{tm}_name"] = inc["name"]
                r[f"cem_{tm}"] = chunks(pool, tm, pmix_spec(tm, [theta_member("cem", h["cem"][tm]["theta"])]), opp, n, seed)
                mem = None
                if h[f"mode_{tm}"]["improved"]:
                    i = h[f"mode_{tm}"]["snapshot"]
                    mem = {"name": f"N_{tm}{k}", "type": "rmappo", "base": None, "det": True,
                           "path": h[f"mode_{tm}"]["paths"][i]}
                    import torch
                    mem["base"] = torch.load(mem["path"], map_location="cpu", weights_only=False)["base"]
                r[f"mappo_{tm}"] = r[f"inc_{tm}"] if mem is None else chunks(pool, tm, pmix_spec(tm, [mem]), opp, n, seed)
            sgn = {"S": 1.0, "G": -1.0}
            for tm in "SG":
                for o in ("mappo", "cem"):
                    d = sgn[tm] * (np.array(r[f"{o}_{tm}"]) - np.array(r[f"inc_{tm}"]))      # >0: better than incumbent
                    r[f"impr_{o}_{tm}"] = [float(d.mean()), float(d.std(ddof=1) / np.sqrt(n))]
                    g = sgn[tm] * (np.array(r[f"{o}_{tm}"]) - np.array(r["J_sigma"]))        # BR gain vs J(sigma, sigma)
                    r[f"gain_{o}_{tm}"] = [float(g.mean()), float(g.std(ddof=1) / np.sqrt(n))]
                g = sgn[tm] * (np.array(r[f"inc_{tm}"]) - np.array(r["J_sigma"]))
                r[f"gain_inc_{tm}"] = [float(g.mean()), float(g.std(ddof=1) / np.sqrt(n))]
            res[str(k)] = r
            dump(res, RES)
            print(f"iter {k}: J_sigma {np.mean(r['J_sigma']):+.3f} | improvement over incumbent (paired, +-SE): "
                  f"MAPPO S {r['impr_mappo_S'][0]:+.3f}+-{r['impr_mappo_S'][1]:.3f} G {r['impr_mappo_G'][0]:+.3f}+-{r['impr_mappo_G'][1]:.3f} | "
                  f"CEM S {r['impr_cem_S'][0]:+.3f}+-{r['impr_cem_S'][1]:.3f} G {r['impr_cem_G'][0]:+.3f}+-{r['impr_cem_G'][1]:.3f}", flush=True)


if __name__ == "__main__":
    main()
