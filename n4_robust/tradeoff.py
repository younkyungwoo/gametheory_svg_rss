"""Study 2: adversarial strength vs safety vs task success at 3 vs 5 (KinSim T1 tier,
validated on the MuJoCo quadrotors).

Filtered team G (sigma_G*, robust constraints on its non-engaged Striker edges) against
  (i) sigma_S* and (ii) RamStriker (2 rammers that target non-engaged / yielding Guards
  + 1 sigma_S* penetrator);
filtered team S (sigma_S*, robust constraints on its non-engaged Guard edges) against
  (i) sigma_G* and (ii) RamGuard (aggressive sigma_G* member: engages from 4 m, any aspect).
Forms T0 / T1, kappa in {0, .25, .5, .75, 1}, plus the unfiltered baseline (team filter
only; engagement masks still recorded so unintended losses are defined). Engagement mask
'assign' (eps = coalition assignment) and an ablation 'ram' (eps = terminal guidance only).
Run: python -m n4_robust.tradeoff --workers 8 [--quad_only] [--skip_quad]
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

from .common import OUT, sigma_specs, ram_guard_spec, run_task, merge, summarize

KAPPAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def configs():
    specS, specG, _ = sigma_specs()
    ramS = {"kind": "ramS", "base": specS, "n_ram": 2}
    ramG = ram_guard_spec(specG)
    C = {}
    for team, opps in (("G", {"sigma": (specS, specG), "ram": (ramS, specG)}),
                       ("S", {"sigma": (specS, specG), "ram": (specS, ramG)})):
        for oname, (sS, sG) in opps.items():
            C[f"{team}|{oname}|base|-|assign"] = (sS, sG, None, team)
            for form in ("t0", "t1"):
                for kp in KAPPAS:
                    C[f"{team}|{oname}|{form}|{kp}|assign"] = (sS, sG, dict(team=team, form=form, kappa=kp, mask="assign"), team)
            if team == "G":
                for kp in (0.5, 1.0):
                    C[f"{team}|{oname}|t1|{kp}|ram"] = (sS, sG, dict(team=team, form="t1", kappa=kp, mask="ram"), team)
    return C


QUAD_KEYS = ["G|sigma|base|-|assign", "G|sigma|t1|0.5|assign", "G|sigma|t1|1.0|assign", "G|sigma|t0|1.0|assign",
             "G|ram|base|-|assign", "G|ram|t1|0.5|assign", "G|ram|t1|1.0|assign", "G|ram|t0|1.0|assign",
             "S|sigma|base|-|assign", "S|sigma|t1|0.5|assign", "S|sigma|t1|1.0|assign",
             "S|ram|base|-|assign", "S|ram|t1|0.5|assign", "S|ram|t1|1.0|assign"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--E", type=int, default=512)
    ap.add_argument("--n_quad", type=int, default=100)
    ap.add_argument("--skip_quad", action="store_true")
    ap.add_argument("--quad_only", action="store_true")
    ap.add_argument("--quad_keys", default="", help="comma-separated config keys (default: QUAD_KEYS); results are merged")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "tradeoff.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    logf = open(os.path.join(OUT, "tradeoff_log.txt"), "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    C = configs()
    ctx = mp.get_context("fork")
    with ctx.Pool(args.workers) as pool:
        if not args.quad_only:
            t0 = time.time()
            tasks, keys = [], []
            for key, (sS, sG, fs, team) in C.items():
                for c in range(args.E // 128):
                    tasks.append((sS, sG, fs, 128, 424242 + 1000 * c, "kin"))   # common random numbers across configs
                    keys.append(key)
            outs = pool.map(run_task, tasks, chunksize=1)
            agg = {}
            for k, o in zip(keys, outs):
                agg.setdefault(k, []).append(o)
            kin = {}
            for key, lst in agg.items():
                team = C[key][3]
                kin[key] = summarize(merge(lst), team)
                s = kin[key]
                log(f"[kin] {key:28s} win {s['win']:.3f} own_unint {s['own_unint']:.3f} G_lost {s['G_lost']:.2f} S_lost {s['S_lost']:.2f} "
                    f"bnd {s['bnd_S'] + s['bnd_G']:.3f} ff {s['ff']:.3f} dl {s['deadlocks']:.3f} cbf {s['cbf_rate']:.2f} "
                    f"clip {s.get('clip_rate', 0):.3f} slack {s.get('slack_rate', 0):.3f} act {s.get('rob_active_rate', 0):.3f} t {s['t_end']:.2f}")
            res["kin"] = kin
            res["E_kin"] = args.E
            json.dump(res, open(path, "w"), indent=1)
            log(f"kin sweep done in {time.time()-t0:.0f}s")
        if not args.skip_quad:
            t0 = time.time()
            tasks, keys = [], []
            qkeys = args.quad_keys.split(",") if args.quad_keys else QUAD_KEYS
            for key in qkeys:
                sS, sG, fs, team = C[key]
                fq = dict(fs, kv=6.0) if fs else None       # quad velocity loop gain
                for c in range(args.n_quad // 5):
                    tasks.append((sS, sG, fq, 5, 900_000 + 1000 * c, "quad"))
                    keys.append(key)
            outs = pool.map(run_task, tasks, chunksize=1)
            agg = {}
            for k, o in zip(keys, outs):
                agg.setdefault(k, []).append(o)
            quad = {}
            for key, lst in agg.items():
                team = C[key][3]
                quad[key] = summarize(merge(lst), team)
                s = quad[key]
                log(f"[quad] {key:28s} win {s['win']:.3f} own_unint {s['own_unint']:.3f} G_lost {s['G_lost']:.2f} S_lost {s['S_lost']:.2f} "
                    f"bnd {s['bnd_S'] + s['bnd_G']:.3f} ff {s['ff']:.3f} dl {s['deadlocks']:.3f} clip {s.get('clip_rate', 0):.3f} "
                    f"slack {s.get('slack_rate', 0):.3f}")
            res.setdefault("quad", {}).update(quad)
            res["n_quad"] = args.n_quad
            json.dump(res, open(path, "w"), indent=1)
            log(f"quad validation done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
