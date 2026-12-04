"""PSRO with a MAPPO best-response oracle over mixed (scripted + neural) populations.

Start: the final CEM-PSRO population of f2 (17 + 17 scripted members) and its 512-match matrix
(entries reused: same CRN seeds). Iteration k:
  1. fill the new matrix entries (512 matches each, CRN seeds 12345+c) -> LP meta-Nash (sigma_S, sigma_G, v_k)
  2. MAPPO oracle: one residual-MAPPO trainer per team (n3_mappo_psro.rbr, separate processes on the GPU,
     fixed wall-clock budget) against the opponent meta-mixture; warm start = the population member
     with the best payoff against that mixture (a scripted member -> zero residual on top of it; a
     neural member -> continue its actor/critic).
  3. In parallel on the CPU pool, a CEM shadow oracle over the scripted families (same opponent,
     time-capped) -> hybrid estimate (better of the two on common seeds). CEM BRs are NOT added.
  4. Evaluate both BRs per team on 2048 common fresh seeds (execution mode of the neural BR, mean
     action vs stochastic, picked on 512 separate seeds) -> BR gains, Expl_k (MAPPO, CEM, hybrid).
  5. Add the two MAPPO BRs to the populations.
At the time budget, the last BRs are added, the matrix is completed and sigma* is solved once more.
State: out/state.json (atomic, every stage). Resumable: python -m n3_mappo_psro.psro_mappo --resume
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import multiprocessing as mp
import time

import numpy as np

from .agents import pmix_spec, theta_member
from .common import (OUT, CK, dump, f2_population, fill_matrix, solve_zero_sum, best_member, cem_two_team,
                     launch_trainer, pid_alive, ck_done, ck_meta, rmappo_member, eval_vs, pick_mode, select_snapshot)

STATE = os.path.join(OUT, "state.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--train_min", type=float, default=15)
    ap.add_argument("--snap_min", type=float, default=3)
    ap.add_argument("--deadline", type=str, default="", help="unix time: no new iteration starts if it cannot finish by then")
    ap.add_argument("--iter_overhead_min", type=float, default=6)
    ap.add_argument("--max_iters", type=int, default=12)
    ap.add_argument("--cem_iters", type=int, default=8)
    ap.add_argument("--cem_pop", type=int, default=30)
    ap.add_argument("--E_matrix", type=int, default=512)
    ap.add_argument("--E_br", type=int, default=2048)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    os.makedirs(CK, exist_ok=True)
    logf = open(os.path.join(OUT, "psro_log.txt"), "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    if args.resume and os.path.exists(STATE):
        S = json.load(open(STATE))
        log(f"resumed: next iter {S['k']}, stage {S.get('cur', {}).get('stage') if S.get('cur') else None}")
    else:
        mS, mG, M = f2_population()
        S = dict(mS=mS, mG=mG, M=M.tolist(), hist=[], k=0, cur=None, final=None,
                 deadline=float(args.deadline) if args.deadline else time.time() + 150 * 60, t_start=time.time())
        dump(S, STATE)
    if args.deadline:
        S["deadline"] = float(args.deadline)

    def save():
        dump(S, STATE)

    ctx = mp.get_context("fork")
    with ctx.Pool(args.workers) as pool:
        while True:
            k = S["k"]
            mS, mG = S["mS"], S["mG"]
            M = fill_matrix(pool, mS, mG, np.array(S["M"]) if S["M"] else None, E=args.E_matrix, log=log)
            S["M"] = M.tolist(); save()
            sS, sG, v = solve_zero_sum(M)
            namesS, namesG = [m["name"] for m in mS], [m["name"] for m in mG]
            sup = lambda names, s: {names[i]: round(float(s[i]), 3) for i in np.nonzero(s > 1e-3)[0]}
            stop = (k >= args.max_iters or
                    time.time() + 60 * (args.train_min + args.iter_overhead_min) > S["deadline"])
            if S.get("cur") is None or S["cur"]["iter"] != k:
                if stop:
                    S["final"] = dict(iter=k, v=v, sigmaS=sS.tolist(), sigmaG=sG.tolist(),
                                      supS=sup(namesS, sS), supG=sup(namesG, sG), nS=len(mS), nG=len(mG))
                    save()
                    log(f"[final] |PiS|={len(mS)} |PiG|={len(mG)} v={v:+.3f} (striker win {0.5*(v+1):.3f})")
                    log(f"   sigma_S*: {S['final']['supS']}")
                    log(f"   sigma_G*: {S['final']['supG']}")
                    break
                S["cur"] = dict(iter=k, stage="train", t0=time.time(), v=v, sigmaS=sS.tolist(), sigmaG=sG.tolist())
                save()
            cur = S["cur"]
            sS, sG, v = np.array(cur["sigmaS"]), np.array(cur["sigmaG"]), cur["v"]
            log(f"[iter {k}] |PiS|={len(mS)} |PiG|={len(mG)} meta-value v={v:+.3f} (striker win {0.5*(v+1):.3f})")
            log(f"   sigma_S: {sup(namesS, sS)}")
            log(f"   sigma_G: {sup(namesG, sG)}")
            specS, specG = pmix_spec("S", mS, sS), pmix_spec("G", mG, sG)
            idir = os.path.join(OUT, f"iter{k:02d}"); os.makedirs(idir, exist_ok=True)
            dump(specS, os.path.join(idir, "sigmaS.json")); dump(specG, os.path.join(idir, "sigmaG.json"))
            # ---------------- MAPPO oracle (background processes)
            if cur["stage"] == "train":
                for tm in "SG":
                    path = os.path.join(CK, f"N_{tm}{k}.pt")
                    cur.setdefault("trainer", {})
                    tr = cur["trainer"].get(tm)
                    if ck_done(path) or (tr and pid_alive(tr["pid"])):
                        continue
                    b, val = best_member(M, sS, sG, tm)
                    mem = (mS if tm == "S" else mG)[b]
                    opp = os.path.join(idir, "sigmaG.json" if tm == "S" else "sigmaS.json")
                    cont = S.get("cont", {}).get(tm)
                    if cont:       # the previous oracle call found no improvement: keep training it (budget accumulates)
                        pid = launch_trainer(tm, opp, path, args.train_min, seed=100 * k + (1 if tm == "S" else 2),
                                             extra=["--snap_min", str(args.snap_min), "--critic_warm",
                                                    "30" if cont.endswith("_s0.pt") else "10"], init_path=cont)
                        mem = dict(name=os.path.basename(cont).replace(".pt", "") + " (continued)", type="continue")
                    elif mem["type"] == "rmappo":
                        pid = launch_trainer(tm, opp, path, args.train_min, seed=100 * k + (1 if tm == "S" else 2), extra=["--snap_min", str(args.snap_min)],
                                             init_path=mem["path"])
                    else:
                        bp = os.path.join(idir, f"base{tm}.json"); dump(mem["theta"], bp)
                        pid = launch_trainer(tm, opp, path, args.train_min, seed=100 * k + (1 if tm == "S" else 2), extra=["--snap_min", str(args.snap_min)],
                                             base_path=bp)
                    cur["trainer"][tm] = dict(pid=pid, warm=mem["name"], warm_type=mem["type"], warm_val=float(val[b]),
                                              incumbent=(mS if tm == "S" else mG)[b])
                    log(f"   MAPPO oracle {tm}: pid {pid}, warm start {mem['name']} ({mem['type']}, J vs sigma = {val[b]:+.3f})")
                save()
                # ---------------- CEM shadow oracle on the pool while the trainers run
                if "cem" not in cur:
                    th = lambda ms: [m for m in ms if m["type"] == "theta"]
                    idS = [i for i in np.argsort(-(M @ sG)) if mS[i]["type"] == "theta"][:3]
                    idG = [j for j in np.argsort(sS @ M) if mG[j]["type"] == "theta"][:3]
                    t0 = time.time()
                    res = cem_two_team(pool, specG, specS, [mS[i]["theta"] for i in idS], [mG[j]["theta"] for j in idG],
                                       iters=args.cem_iters, popsize=args.cem_pop, E=256, seed=5000 + k,
                                       deadline=cur["t0"] + 60 * args.train_min, log=log)
                    cur["cem"] = {tm: dict(theta=np.asarray(r[0]).tolist(), J_train=r[1], iters=r[2]) for tm, r in res.items()}
                    cur["cem_sec"] = time.time() - t0
                    save()
                # ---------------- wait for the trainers
                while True:
                    alive = [tm for tm in "SG" if pid_alive(cur["trainer"][tm]["pid"])]
                    if not alive:
                        break
                    time.sleep(5)
                for tm in "SG":
                    path = os.path.join(CK, f"N_{tm}{k}.pt")
                    if not ck_done(path):
                        raise RuntimeError(f"trainer {tm} for iter {k} ended without a finished checkpoint: {path}")
                cur["stage"] = "eval"; save()
            # ---------------- evaluate the BRs on common seeds
            if cur["stage"] == "eval":
                t0 = time.time()
                seed_sel, seed_ev = 40_000_000 + 1000 * k, 30_000_000 + 1000 * k
                nch = args.E_br // 128
                ev = {}
                ev["J_sigma"] = eval_vs(pool, "S", specS, specG, nch, seed_ev)
                for tm in "SG":
                    opp = specG if tm == "S" else specS
                    path = os.path.join(CK, f"N_{tm}{k}.pt")
                    inc = cur["trainer"][tm]["incumbent"]
                    bi, memb, sel = select_snapshot(pool, tm, f"N_{tm}{k}", path, opp, seed_sel, inc)
                    ev[f"mappo_{tm}"] = eval_vs(pool, tm, pmix_spec(tm, [memb or inc]), opp, nch, seed_ev)
                    ev[f"mappo_{tm}_mode"] = dict(chosen_det=True, snapshot=bi - 1, improved=memb is not None, **sel)
                    log(f"   oracle {tm}: J on selection seeds [incumbent {inc['name']}, s0..final] "
                        f"{[round(x, 3) for x in sel['J_sel']]} -> {'s%d' % (bi - 1) if memb else 'incumbent'}")
                    cem_m = theta_member(f"C_{tm}{k}", cur["cem"][tm]["theta"])
                    ev[f"cem_{tm}"] = eval_vs(pool, tm, pmix_spec(tm, [cem_m]), opp, nch, seed_ev)
                    cur[f"member_{tm}"] = memb
                    info = ck_meta(path)
                    ev[f"mappo_{tm}_train"] = dict(it=info["it"], hist=info["hist"])
                expl_m = ev["mappo_S"] - ev["mappo_G"]
                expl_c = ev["cem_S"] - ev["cem_G"]
                expl_h = max(ev["mappo_S"], ev["cem_S"]) - min(ev["mappo_G"], ev["cem_G"])
                rec = dict(iter=k, nS=len(mS), nG=len(mG), v=v, J_sigma_fresh=ev["J_sigma"],
                           J_brS_mappo=ev["mappo_S"], J_brG_mappo=ev["mappo_G"],
                           J_brS_cem=ev["cem_S"], J_brG_cem=ev["cem_G"],
                           gapS_mappo=ev["mappo_S"] - v, gapG_mappo=v - ev["mappo_G"],
                           gapS_cem=ev["cem_S"] - v, gapG_cem=v - ev["cem_G"],
                           expl_mappo=expl_m, expl_cem=expl_c, expl_hybrid=expl_h,
                           mode_S=ev["mappo_S_mode"], mode_G=ev["mappo_G_mode"],
                           warm={tm: cur["trainer"][tm] for tm in "SG"}, cem=cur["cem"],
                           train={tm: ev[f"mappo_{tm}_train"] for tm in "SG"},
                           sigmaS=sS.tolist(), sigmaG=sG.tolist(), supS=sup(namesS, sS), supG=sup(namesG, sG),
                           sec=time.time() - cur["t0"], eval_sec=time.time() - t0)
                log(f"   BR_S: MAPPO {ev['mappo_S']:+.3f} (s{ev['mappo_S_mode']['snapshot']}), "
                    f"CEM {ev['cem_S']:+.3f} | BR_G: MAPPO {ev['mappo_G']:+.3f} (s{ev['mappo_G_mode']['snapshot']}), "
                    f"CEM {ev['cem_G']:+.3f} | J(sigma,sigma) fresh {ev['J_sigma']:+.3f}")
                log(f"   Expl_k: MAPPO {expl_m:.3f}  CEM {expl_c:.3f}  hybrid {expl_h:.3f}   "
                    f"({(time.time()-cur['t0'])/60:.1f} min, eval {time.time()-t0:.0f}s)")
                S["hist"].append(rec)
                S.setdefault("cont", {})
                for tm in "SG":    # snapshot 0 = warm start won: nothing new to add; continue training next iteration
                    if ev[f"mappo_{tm}_mode"]["improved"]:
                        (S["mS"] if tm == "S" else S["mG"]).append(cur[f"member_{tm}"])
                        S["cont"][tm] = None
                    else:
                        # continue from the best *trained* snapshot (PPO drift made the final actor the worst one
                        # in iteration 0; restarting from the best snapshot avoids compounding it)
                        sel = ev[f"mappo_{tm}_mode"]
                        sg = 1.0 if tm == "S" else -1.0
                        j = int(np.argmax(sg * np.array(sel["J_sel"][1:])))
                        S["cont"][tm] = sel["paths"][j]
                        log(f"   oracle {tm}: no snapshot beat the incumbent -> nothing added; next iteration continues "
                            f"from snapshot {os.path.basename(sel['paths'][j])}")
                S["k"] = k + 1
                S["cur"] = None
                save()
    log("done")


if __name__ == "__main__":
    main()
