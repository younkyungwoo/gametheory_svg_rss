# Next-phase work: status at pause (2026-12-04 23:45 UTC)

The four next-phase items were run by four parallel agents from 19:10 UTC. All four agents stopped at about 20:15–20:45 UTC when the Claude usage limit was reached. Their detached simulation jobs kept running and finished (the last one, item 3's chain, at 23:00 UTC).

**Nothing is running now.** The work is **paused at the user's request**; continue only when the user asks.

Everything below is on branch `wip/next-phase` (pushed to GitHub). `main` does not have it yet.

## Item status

| Item | Folder | Runs | Write-up | Left to do |
|---|---|---|---|---|
| 1. Close the quadrotor gap (T1 tier, margin values, acceleration-aware Guard intercept) | `n1_gap/` | done (`out/results.json`: runs, paired, margins; figures `fig_tiers`, `fig_step_response`, `fig_margins`, `fig_lag_compensation`, `fig_guard_fix`) | `README.md` (272 lines, 20:09) | The agent was shortening colliding panel titles in the bottom row of a figure (probably `fig_margins`, regenerated 20:15; check it). Check that the README numbers match `results.json`. Check that `f1_hj/hj_solver.py` (edited, +86 lines) still reproduces the original grids with default arguments. No videos were found in `out/`; the planned 1–3 intercept videos may be missing (`make_videos.py` exists). |
| 2. Wall/floor braking in the shared filter | `n2_brake/`, `svg/cbf.py`, `svg/config.py`, `f2_psro/policies.py` | done (F1 quad transfer, F2 quad pairings including the `ceil` config, F3 demos including the extended old 2v1 run) | `README.md` (259 lines, 20:13) | `results.json` (20:15) is newer than the README; refresh the README tables from it, especially the F2 `ceil` config and the F3 old-2v1 extended run that the agent said were still pending. Decide whether to flip `cbf_brake` to default on (the README has the agent's recommendation). |
| 3. MAPPO as PSRO's best-response method | `n3_mappo_psro/` | done (chain finished 23:00: 6 iterations `iter00`–`iter05`, MAPPO exploiters vs both the old CEM-PSRO and the new MAPPO-PSRO σ*, CEM exploiters, quad validation, one video, figures and tables regenerated at 23:00) | **missing** | Write `README.md` from `out/results.json`, `exploit.json`, `validation.json`, `posthoc.json`, the tables (`table_iterations`, `table_exploitability`, `table_validation`) and the figures. |
| 4. Robust safety constraint vs opponents | `n4_robust/`, new `svg/robust_cbf.py` | done except one video (feasibility, trade-off, Pareto and exploit figures at 20:43; 2 quad videos: rammer vs robust / unfiltered Guard) | `README.md` (346 lines, 20:03, written **before** the exploit results at 20:43) | Fix `n4_robust/videos.py` line 81, which throws `IndexError` because the exploit-result keys don't contain `"\|"`. Render the exploit video. Add or refresh the exploitability-of-yielding section of the README from `out/` results. |

## After the four items are finished
1. Add a "Next phase" section (or one section per item) to `preliminary_results/README.md`, copy figures via `make_paper.py` (add the `n*_` sources), and update the takeaways.
2. Merge `wip/next-phase` into `main` and push.
3. Optionally update the extended abstract (Overleaf clone at `~/Documents/6afb4cd01ef596cb7135579c`). Two decisions are still open there:
   - whether to copy the Preliminary Results into `Game_Theory_Swarm_Redraft.tex`, whose item (c) also asks for the collision-robust condition h_asg ≥ 0, which item 4 may partly answer;
   - the user still has to push the Overleaf commit `4168afa` (the clone needs their token).

## Notes
- Shared-code changes were reviewed at pause time: braking is behind `GameConfig.cbf_brake = False` (default off) and `cbf_brake_team = False`; the F2 governor switch defaults to on (`SVG_F2_GOVERNOR`), so existing results are unchanged. `svg/cbf.py` also has the coordinator's `extra=(A, b)` halfspace hook and `svg/runner.py` has the `filter_fn` hook (both on `main`, commit 9e18568).
- No extra HJ grids were left on disk; only the original `V_1v1.npz`, `V_2v1.npy`, `V_2v1_fp16.npy` and the small `V_1v1_N41_god5.npz`.
