# F2 — Approximate equilibrium for 2 or 3 Strikers vs 5 Guards (PSRO vs MAPPO)

Preliminary, CPU-scale version of Formulation 2. The method is population-based self-play (PSRO, Sec. V) with the within-team CBF always in the loop. It is compared with MAPPO.

**Game.** These are the `svg.config.GameConfig` defaults:
- 3-D arena of 10×10×5 m;
- Strikers at 6 m/s, Guards at 5 m/s;
- interdiction distance d_c = 0.25 m (drone radius 0.15 m), port sphere of radius 1 m;
- M = 1 arrival wins, T_max = 15 s.

Interdiction removes both drones, whether they are teammates or opponents. Only teammates are protected by a CBF; there is none between teams. Payoffs are J = E[outcome] ∈ [−1, 1] from the Striker's point of view, so the Striker win rate is (J + 1)/2.

**Tiers.**
- Search and training run in `svg.kin.KinSim`, a batched point-mass simulator with acceleration limits, refereed every 4 ms.
- Validation runs in `svg.quad.QuadSim`, a MuJoCo full quadrotor with SO(3) attitude control and a rotor mixer, refereed at 500 Hz.

## 2 vs 5 results (final run, 2026-12-05; outputs in `out/`)
Same game and settings as the 3 vs 5 run below, with `SVG_N_S=2` (`run_2v5.sh`, `run_2v5_gbr.sh`). The stronger Guard oracle (2 CEM restarts) was used from k = 0.

| quantity | value |
|---|---|
| PSRO | 15 iterations (k = 0..14), population 18 + 18, 220.6 min on 36 CPU workers |
| final meta-Nash σ_S* | BR_S9 0.38, BR_S13 0.26, BR_S11 0.25, BR_S4 0.09, BR_S2 0.02 |
| final meta-Nash σ_G* | BR_G9 0.42, BR_G13 0.27, BR_G11 0.18, BR_G12 0.09, BR_G7 0.03 |
| game value v (kin) | +0.173, i.e. Striker win 0.59; fresh-seed J(σ_S*, σ_G*) = +0.19 |
| meta-game Striker win by k | 0.33, 0.35, 0.52, 0.54, 0.59, 0.65, 0.64, 0.68, 0.55, 0.56, 0.57, 0.57, 0.59, 0.58, 0.59 |
| in-loop Expl_k | 0.31, 0.75, 0.45, 0.45, 0.68, 0.24, 0.08, 0.68, 0.25, 0.51, 0.05, 0.05, 0.04, 0.08, 0.002 |
| **independent exploiters** vs final σ* | J(β_S, σ_G*) = +0.263, J(σ_S*, β_G) = +0.151, **Expl = 0.111** |
| MAPPO self-play (80 min, GPU) | J_self = +0.93, J(β_S, ·) = +1.00, J(·, β_G) = −0.77, **Expl = 1.77** |
| MAPPO-G(BR): Guards trained against σ_S* | J(σ_S*, ·) = +0.39 (σ_G* gives +0.19); a CEM Striker exploiter reaches +0.67 |
| quad vs kin, σ_S* vs σ_G* (200 matches each) | Striker win 0.735 (quad) vs 0.66 (kin); exchanges per match 0.74 (quad) vs 1.15 (kin) |
| ρ × N_G sweep (2 vs 5–8, ρ 0.6–0.9; `table_sweep.tex`, `fig_sweep`) | pool-game Striker win 0.82 (ρ 0.6, 2v5) down to 0.50 (ρ 0.9, 2v7 and 2v8); 0.61 at the trained setting (ρ 5/6, 2v5). σ* vs σ* on the quadrotors: 0.58–0.92 |

The 3 vs 5 outputs are archived in `out_3v5/`; the table below is that run.

## Headline results (3 vs 5 final run, 2026-12-04; outputs in `out_3v5/`)
| quantity | value |
|---|---|
| PSRO | 14 iterations (k = 0..13), population 17 + 17 |
| final meta-Nash σ_S* | BR_S11 0.34, BR_S8 0.32, BR_S4 0.12, BR_S9 0.11, BR_S10 0.10 |
| final meta-Nash σ_G* | BR_G12 0.51, BR_G8 0.34, BR_G7 0.12, BR_G6 0.03, BR_G5 0.01 |
| game value v (kin) | +0.419, i.e. Striker win 0.71; fresh-seed J(σ_S*, σ_G*) = +0.419 |
| in-loop Expl_k | 0.76 → 0.12 (k=2) → 0.85 (k=7) → 0.24 → 0.03 → 0.11 → 0.17 → 0.06 (k=13) |
| **independent exploiters** vs final σ* (CEM, 2 restarts × 14 iters × 36 × 256 matches, re-evaluated on 2048) | J(β_S, σ_G*) = +0.423, J(σ_S*, β_G) = +0.406, **Expl = 0.017** |
| MAPPO self-play (80 min, GPU) | J_self = +1.00, J(β_S, ·) = +1.00, J(·, β_G) = −0.11, **Expl = 1.11** |
| MAPPO-S vs σ_G* / σ_S* vs MAPPO-G | +0.18 / +1.00 |
| MAPPO-G(BR): Guards trained against the PSRO Striker population | J(σ_S*, ·) = +0.75 (σ_G* gives +0.42); a CEM Striker exploiter reaches +0.98 |
| quad vs kin, σ_S* vs σ_G* (200 matches each, same initial states) | Striker win 0.94 (quad) vs 0.76 (kin); exchanges per match 0.90 vs 1.69 |
| ρ × N_G sweep (3 vs 3–6, ρ 0.6–0.9) | pool-game Striker win falls monotonically in both: 0.98 (ρ 0.6, 3v3) → 0.66 (ρ 0.9, 3v6); 0.72 at the trained setting; Δρ = 0.1 ≈ 1–2 Guards. On the quadrotors σ\* vs σ\* is 0.87–0.99 everywhere |
| safety (all 13 pairings × 200 quad matches) | 0 friendly fire, 0 deadlocks. Boundary exits ≤ 0.01 per match for all scripted-vs-scripted pairings; for MAPPO pairings 0.68 (self-play), 0.17 (MAPPO-S vs σ_G*), 0.03 (σ_S* vs MAPPO-G) and 0.00 (σ_S* vs MAPPO-G(BR)). CBF intervention rate ≈ 0.5–0.7. |

## Files
| file | content |
|---|---|
| `policies.py` | Parameterized, stochastic scripted families. Strikers (13 params): split or concentrated axes, feints, dominance-bubble skirting (Prop. 1 test with margin), stage/orbit probing, critical-Guard sweeps within B_S, evasion, patience. Guards (12 params): inner/outer layers, greedy coalition assignment (singles plus pairs) with hysteresis, feasible and head-on-gated engagement, critical-Guard protection, leash, lead and anticipation. Parameters can differ per environment, so one batch can play a PSRO mixture. Also holds the 4 + 4 seeds and `governor()` (see caveats). |
| `evalcore.py` | Picklable agent specs (`mix` = meta-strategy over a population, `mappo` = checkpoint, optionally deterministic) and `eval_task`. |
| `psro.py` | PSRO: cross-play matrix (512 matches per entry, common random numbers) → meta-Nash via LP (HiGHS) → CEM best responses → Expl_k. Resumable (`--resume`); the state is written atomically every iteration. `--cem_iters_G/--cem_pop_G/--cem_restarts_G` set the Guard-oracle budget. |
| `mappo.py` | MAPPO with a shared-parameter actor and a centralized critic per team. Terminal ±1 reward plus potential-based shaping. Resumable. Two modes: `selfplay` (league-lite: 50% self-play, 25% vs scripted Guards, 25% vs scripted Strikers) and `gbr` (Guards only, best response to the PSRO Striker population; BC + DAgger warm start from σ_G*, then PPO with a BC regularizer). |
| `analysis.py` | Instrumented matches: behavior checks against the Sec. VII predictions, plus safety metrics. |
| `final_eval.py` | Independent exploiters vs σ* and vs MAPPO; MAPPO-G(BR) evaluation; quad vs kin validation on identical initial states (200 matches per pairing). Each stage is resumable. |
| `figs.py` | Figures, LaTeX tables and `results.json`. |
| `videos.py` | Representative QuadSim episodes: `.npz` (`svg.runner.save_traj`), MP4 (`svg.render`) and a self-contained HTML replay. |
| `live_policies.py` | Zero-argument wrappers for `python -m svg.viewer live`. |
| `run_long.sh` | Detached (setsid/nohup), resumable launcher for PSRO and both MAPPO runs. Safe to re-run after a restart. |
| `run_final.sh` | Detached chain: waits for the runs (and `out/HOLD`), then runs final_eval → figs → videos. |
| `sweep.py`, `sweep_figs.py` | Abstract item (d): ρ × N_G/N_S sweep (ρ 0.6–0.9, 3 vs 3–6). Per setting, a 9×9 T1 matrix (4 seeds + 5 equilibrium-support policies per side, 256 matches per entry) → seed-game and pool-game values, plus σ\* vs σ\* on the quadrotors (100 matches) → `out/sweep.json`, `out/fig_sweep.*`, `out/table_sweep.tex` (9 min on 36 workers) |
| `_t_*.py` | Diagnostic scripts: seed matrix and boundary-exit diagnosis. |

## Outputs (`out/`)
- Figures:
  - `fig_exploitability`: Expl_k, BR gains, the final independent exploiter (★) and the MAPPO line;
  - `fig_meta_matrix`: 17×17 heatmap with σ bars;
  - `fig_quad_vs_kin`;
  - `fig_mappo_training`.

  Each comes as `.pdf` and `.png`.
- Tables:
  - `table_validation.tex`: win rates in kin and quad, exchanges, friendly fire, boundary exits, CBF interventions per pairing;
  - `table_behavior.tex`: Sec. VII behavior metrics plus safety metrics, quad, for σ* vs σ* and MAPPO vs MAPPO;
  - `table_psro_vs_mappo.tex`.
- Data:
  - `results.json`: everything, including the per-iteration PSRO history;
  - `final_eval.json`, `psro_state.json`;
  - logs: `*_log.txt`;
  - checkpoints `mappo.pt` (self-play), `mappo_gbr.pt` (v2) and `mappo_gbr_v1.pt`.
- `videos/` (QuadSim, MP4, `.npz`, `f2_replay.html`, `index.json`):
  - `equilibrium_match` (σ_S* vs σ_G*);
  - `split_attack`;
  - `feint`;
  - `coalition_interception` (a Guard win by pair interception);
  - `critical_guard_sweep`.
- `old_run/`: a partial run from before the governor fix. Superseded; kept for reference only.

## Behavior checks (Sec. VII), QuadSim, σ_S* vs σ_G*, 200 matches
| metric | value |
|---|---|
| Interdictions that are head-on or crossing | 0.83 (Guards meet Strikers in front of the port and do not chase) |
| Interdictions with ≥ 2 Guards within 1 m (coalition) | 0.18 |
| Guards lost that were redundant (not the sole blocker) | 0.84 (critical Guards are preserved) |
| Interdictions initiated by a Striker sweep | 0.02. Sweeping is not part of the equilibrium; the `sweeper` seed is the weakest Striker (win 0.29 kin). |
| Feints executed | 0.02 |
| Entry-axis entropy, normalized | 0.77 (split, spread entries) |
| Guard mean distance to port center / interdiction distance | 2.05 m / 2.15 m (a forward layer about 1 m outside the port) |
| Match length | 1.7 s (quad), 2.2 s (kin) |

## Rerun
```bash
cd ~/svg_sim && source .venv/bin/activate && export MUJOCO_GL=egl
f2_psro/run_long.sh          # PSRO (36 workers) + MAPPO self-play + MAPPO-G(BR), detached, resumable
f2_psro/run_final.sh         # waits for them, then final_eval -> figs -> videos
# or step by step:
python -m f2_psro.psro --resume --iters 15 --workers 36 --E_matrix 512 --cem_iters 10 --cem_pop 36 --cem_iters_G 12 --cem_restarts_G 2
python -m f2_psro.mappo --minutes 80 --tag mappo
python -m f2_psro.mappo --mode gbr --tag mappo_gbr --minutes 45 --lr 3e-5 --bc_steps 800 --bc_rounds 14 --bc_epochs 20 --bc_epochs_dagger 6 --critic_warm 40 --bc_coef 1.0
python -m f2_psro.final_eval --workers 36
python -m f2_psro.figs && python -m f2_psro.videos
# viewer on the VNC display:
DISPLAY=:0 python -m svg.viewer live --striker f2_psro.live_policies:PsroStriker --guard f2_psro.live_policies:PsroGuard
DISPLAY=:0 python -m svg.viewer replay f2_psro/out/videos/*.npz
```

## Run history (matters for reading the Expl_k curve)
- Iterations 0–6 used 18 workers, with the Guard oracle at the same budget as the Striker oracle: one CEM run of 10 iterations × 36 candidates × 256 matches.
- From k = 7 on (dashed line in the figure), the Guard oracle runs twice: a warm start from the population and a random initialization, 12 iterations each. The better result, judged on common evaluation seeds, is kept. The run used 36 workers.
  - The change was made because the Guard CEM had collapsed early: its sd fell to about 0.06 while the mean was still far from the best. The k = 2 and k = 3 best responses were identical.
  - The spike in Expl_k at k = 6–8 is partly this stronger oracle exposing Guard weaknesses that had been missed earlier.
- PSRO was restarted from its saved state twice (at k = 7, to change the worker count). Each restart lost only the partial iteration.
- MAPPO-G(BR) v1 used BC + 6 DAgger rounds, then plain PPO. PPO degraded the policy: training Striker win went from 0.78 to 0.94, so v1 is kept only as `mappo_gbr_v1.*`. v2 is the one evaluated.

## Caveats
- **Exploitability is family-restricted.** Every best response and exploiter searches only the scripted parameter families. Expl = 0.017 is therefore a lower bound relative to those families; it says nothing about arbitrary policies. It is also close to the sampling noise: the standard error of J over 2048 matches is about 0.02.
- **MAPPO self-play failed in a specific way.** The Guards won early, with Striker win about 0.03 at minute 3–4. The Strikers then learned a dash that wins 100% of games, and the Guards never recovered in 80 minutes. MAPPO's Expl of 1.11 is measured with the scripted-family exploiter, so it is a lower bound too. The better-posed MAPPO-G(BR) recovers part of the gap (0.75 vs σ_G*'s 0.42 against σ_S*), but it imitates σ_G* only approximately (BC MSE about 0.21) and is exploitable (+0.98).
- **Sim-to-quad gap.** In QuadSim the Guards interdict about half as often (0.90 vs 1.69 exchanges per match), so every pairing in which Guards win by interception moves toward the Strikers. Examples: σ* vs σ* goes 0.76 → 0.94; `feint_split` vs σ_G* goes 0.40 → 0.87. The quad referee runs at 500 Hz, so this is not a sampling artifact. A likely cause is attitude-loop lag on 0.25 m intercepts. The kin-tier equilibrium is therefore optimistic for the Guards.
- **Local boundary governor.** The core P0 velocity CBF lets a drone descend toward the floor or a wall at a speed a maneuvering quadrotor cannot stop in time. That caused boundary exits in QuadSim only. All F2 policies (scripted and MAPPO, in training and deployment) pass their commands through a local braking governor in `policies.py`: v_toward ≤ sqrt(2·a·d + (aτ)²) − aτ, with a = 4 m/s² and τ = 0.2 s. This should move into `svg/cbf.py` so F1 and F3 get it too. MAPPO self-play still leaves the arena 0.68 times per quad match.
- **High CBF intervention rate (about 0.6).** The quadratic teammate barrier (α = 4) is active most of the time because teammates converge on the port.
- **Short matches.** Matches last about 1–3 s. Most of the game is decided in the first approach.
