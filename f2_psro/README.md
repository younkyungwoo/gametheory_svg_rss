# F2 — Approximate equilibrium for 3 Strikers vs 5 Guards (PSRO vs MAPPO)

Preliminary, CPU-scale version of Formulation 2. The method is population-based
self-play (PSRO, Sec. V) with the within-team CBF safety layer always in the loop.
It is compared with a short MAPPO self-play run.

**Game.** These are the `svg.config.GameConfig` defaults:
- 3-D arena of 10×10×5 m;
- Strikers at 6 m/s, Guards at 5 m/s;
- interdiction distance d_c = 0.25 m, port radius 1 m;
- M = 1 arrival wins, T_max = 15 s.

Interdiction removes both drones, whether they are teammates or opponents. Only teammates are protected by a CBF; there is none between teams.

**Tiers.**
- Search and training run in `svg.kin.KinSim`, a batched point-mass simulator with acceleration limits that tracks velocity commands.
- Validation runs in `svg.quad.QuadSim`, a MuJoCo full quadrotor: SO(3) attitude control, rotor mixer, 500 Hz physics.

## Files
| file | content |
|---|---|
| `policies.py` | Parameterized, stochastic scripted families. Strikers (13 params): split or concentrated axes, feints, dominance-bubble skirting (Prop. 1 test with margin), stage-and-orbit probing, critical-Guard sweeps within B_S, evasion, patience. Guards (12 params): inner/outer layers, greedy coalition assignment (singles plus pairs) with hysteresis, feasible and head-on-gated engagement, protection of critical Guards, leash, lead and anticipation. Parameters can differ per environment, so one batch can play a PSRO mixture. Also holds the 4 + 4 scripted seeds. |
| `evalcore.py` | Picklable agent specs (`mix` = meta-strategy over a population, `mappo` = checkpoint) and `eval_task`. |
| `psro.py` | PSRO loop: cross-play matrix (512 matches per entry, common random numbers) → meta-Nash via LP (HiGHS) → CEM best responses (36 candidates × 10 iterations × 256 matches, re-evaluated on 1024 fresh matches) → Expl_k. |
| `mappo.py` | MAPPO baseline: shared-parameter actor per team, centralized critic, terminal ±1 reward plus potential-based shaping, and league-lite opponents (50% self-play, 50% scripted seeds). |
| `analysis.py` | Instrumented matches. Behavior checks against the falsifiable predictions of Sec. VII, plus safety metrics. |
| `final_eval.py` | Independent exploiters (fresh CEM, 2 restarts) against the final PSRO mixture and against MAPPO; MuJoCo-quad vs kinematic validation on identical initial conditions. |
| `figs.py` | Paper figures and LaTeX tables. |
| `videos.py` | Representative quadrotor episodes: `.npz` trajectories, MP4s and an HTML replay. |
| `live_policies.py` | Zero-argument wrappers for the live MuJoCo viewer. |

## Rerun
```bash
cd ~/svg_sim && source .venv/bin/activate && export MUJOCO_GL=egl
python -m f2_psro.psro --iters 15 --workers 18 --E_matrix 512 --cem_iters 10 --cem_pop 36 --time_budget_min 170
python -m f2_psro.mappo --minutes 80
python -m f2_psro.final_eval --workers 18
python -m f2_psro.figs
python -m f2_psro.videos
# live viewer on the VNC display:
DISPLAY=:0 python -m svg.viewer live --striker f2_psro.live_policies:PsroStriker --guard f2_psro.live_policies:PsroGuard
DISPLAY=:0 python -m svg.viewer replay f2_psro/out/videos/*.npz
```

## Outputs (`out/`)
- `psro_state.json`: populations, matrix and per-iteration history.
- `psro_log.txt`, `mappo.pt`, `mappo_log.txt`.
- `final_eval.json` and `final_eval_log.txt`.
- `fig_exploitability`, `fig_meta_matrix`, `fig_quad_vs_kin` and `fig_mappo_training` (each as `.pdf` and `.png`).
- `table_validation.tex`, `table_behavior.tex` and `results.json`.
- `videos/`: `*.npz`, `*.mp4`, `f2_replay.html` and `index.json`.

## Caveats
- The best-response oracle searches only within the scripted families. Exploitability is therefore a lower bound, and only relative to those families; it says nothing about arbitrary policies.
- MAPPO's exploitability is also measured with the scripted-family CEM exploiter, so it is a lower bound too.
- The meta-game payoff is the expected outcome J ∈ [−1, 1], estimated from finite samples. The standard error of a 512-match entry is about 0.04.
