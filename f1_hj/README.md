# F1: HJ reach-avoid value vs. dominance geometry (1 Striker vs 1–2 Guards)

The goal is to check Prop. 1 (the dominance-region / "arrives first" geometry) against the exact
HJI reach-avoid solution for small games. Optimal play is then run on the T0 single integrator and
on the full MuJoCo quadrotor plant.

## Setup

- **Game:** planar T0, arena [−5, 5]² (the z = 2.5 m slice of the 10×10×5 m arena).
- **Port:** a disk of radius r = 1 m at the origin.
- **Speeds:** vS = 6 m/s, vG = 5 m/s, so ρ = 5/6.
- **Interdiction:** |pS − pG| ≤ d_c = 0.25 m removes both drones. Guard–Guard contact also removes both.
- Guards may enter the port. One arrival wins. There is no time limit in the HJ game; T_max = 20 s in the rollouts.
- **Value convention:** the Striker minimizes V and wins iff V(x) ≤ 0.
  - Target: l = min(|pS| − r, |pG1 − pG2| − d_c, …).
  - Avoid: g = g_scale · (d_c − min_i |pS − pGi|).
  - Hamiltonian: H = −vS|∇_S V| + vG Σ|∇_Gi V|.

## Files

| file | what |
|---|---|
| `hj_solver.py` | GPU (JAX) reach-avoid solver: Godunov or LF, chunked in-place sweep, `V ← max(g, min(l, V + dt·H))` |
| `hj_value.py` | **Reusable loader / interpolator for F3** (`HJValue.load`, `.value`, `.value_and_grad`, `.hj_controls`); format documented in the docstring |
| `geometry.py` | Prop. 1 geometry: Ω_G (Cartesian ovals for d_c > 0, Apollonius disk for d_c = 0); "arrives first" (a clear straight segment to a port point outside every Ω_G); "target free but blocked" |
| `rollout_t0.py` | Batched T0 rollouts (continuous-collision referee). Policies: one-step minimax lookahead on V, or gradient feedback |
| `analyze.py` | Geometry check, T0 rollouts and misclassification vs \|V\| → `out/results_{1v1,2v1}.json`, `out/samples_*.npz` |
| `quad_transfer.py` | The same HJ policy driving the MuJoCo quadrotors (`svg.quad.QuadSim`, team CBF `svg.cbf.team_filter`) → `out/quad_*.json` |
| `grid_study.py` | 1v1 at the 2v1 resolution (N = 41): scheme × g_scale vs. the N = 151 reference → `out/grid_study.json` |
| `coalition_study.py` | Coalition vs pairwise certification (abstract item (c)): fraction of 1-Striker-vs-2-Guard states certified as Guard wins by singletons only (V_1v1 > 0 for some Guard) vs singletons + the pair (V_2v1 > 0) → `out/coalition_study.json`. Result: 32.6 % → 40.8 % (matched N = 41 grids); 20 % of Guard wins need the pair. Needs both value grids; 30 s |
| `diag_tau.py`, `diag_quad.py` | 2v1 lookahead-horizon diagnostic; quad-gap diagnostic (altitude, near misses) |
| `figures.py` | Paper figures |
| `make_media.py` | MP4s and HTML replay |
| `straight_line_test.py` | Prop. 1 check: on every certified state the Striker flies the certified segment vs the HJ lookahead Guards → `out/straight_line.json` |
| `summarize.py` | `out/results.json`, `out/table_f1.tex`, `out/table_f1_gridstudy.tex` |

## Outputs (`out/`)

- **Values**
  - `V_1v1.npz`: 4-D, N = 151, LF, g_scale 16.
  - `V_2v1.npy`: 6-D, N = 41, Godunov, g_scale 5, float32, 19 GB.
  - `V_2v1_fp16.npy`: same 2v1 value in float16, 9.5 GB. **Use this copy in F3.**
  - Each value has a `*_grid.json` spec. See `NOTICE_values.md`.
- **Figures** (PDF and PNG)
  - `fig_brt_slices`: 2×3 BRT slices against the dominance geometry.
    - (a) and (c) show detour wins (dark green) and behind-the-Guard blocked targets (stippled).
    - Rows 1–2 are 1v1 and 2v1.
    - ★ marks the Striker position used to draw Ω_G. It is not the slice variable.
  - `slice_{1v1,2v1}_{0,1,2}`: single panels.
  - `fig_misclassification`: misclassification vs |V(x0)|, lookahead vs. gradient policy.
  - `fig_rollouts`: example T0 trajectories.
- **Media**
  - `videos/f1_1v1_straight.mp4`, `f1_1v1_detour.mp4`, `f1_2v1_straight.mp4`, `f1_2v1_intercept.mp4`: MuJoCo quadrotors, iso camera, 0.5× speed (cases and V0 are in `media_cases.json`). No 1v1 Guard-win case was reproduced on the quad among the 24 candidates per case.
  - `f1_replay.html`: self-contained replay of all cases.
  - `traj/f1_*.npz`: trajectory files.
- **Numbers**
  - `results.json`: everything.
  - `table_f1.tex`: main table.
  - `table_f1_gridstudy.tex`: coarse-grid calibration.
  - `slice_stats.json`, `diag_*.json`, `quad_*.json`.

Viewer, on the TurboVNC display:

```bash
DISPLAY=:0 python -m svg.viewer replay ~/svg_sim/f1_hj/out/traj/f1_2v1_intercept.npz
```

## Reproduce

Run from `~/svg_sim/f1_hj`, after:

```bash
source ~/svg_sim/.venv/bin/activate
export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl XLA_PYTHON_CLIENT_MEM_FRACTION=0.6
```

```bash
python hj_solver.py --k 1 --N 151 --tol 3e-4 --max_time 25 --scheme lf --g_scale 16 --out out/V_1v1.npz      # ~2 min
python hj_solver.py --k 2 --N 41 --tol 3e-4 --max_time 14 --scheme godunov --g_scale 5 --out out/V_2v1.npy    # ~2.5 min, ~29 GB GPU
python analyze.py --k 1 --n 5000 && python analyze.py --k 2 --n 4000          # lookahead tau = 0.05 for both games
python quad_transfer.py --k 1 --n 400 && python quad_transfer.py --k 2 --n 400   # ~1 min each
JAX_PLATFORMS=cpu python figures.py all
python make_media.py
python straight_line_test.py                    # ~1 min, needs out/samples_*.npz
JAX_PLATFORMS=cpu python summarize.py
```

## Key results (preliminary)

| | 1 S vs 1 G | 1 S vs 2 G |
|---|---|---|
| grid | 4-D, N = 151 (dx 0.067 m), 5.2e8 nodes, 125 s | 6-D, N = 41 (dx 0.25 m = d_c), 4.75e9 nodes, 142 s |
| Pr[V ≤ 0] / Pr[arrives first] | 79.5 % / 77.7 % | 58.5 % / 62.1 % |
| HJ value V > 0 on certified states (coarse-grid error), all / > 1 grid cell | 0.21 % / 0.18 % | 7.3 % / 3.1 % |
| detour wins (BRT \ arrives-first, share of BRT) | 2.5 % | 1.6 % |
| T0 misclassification, all / \|V\| ≥ 0.2 | 4.3 % / 0.7 % | 7.1 % / 2.7 % |
| straight-line test: certified segment at full speed vs HJ Guards, Striker wins (losses = port-entry ties) | 99.4 % (24 ties) | 99.5 % (12 ties) |
| quad vs T0 agreement, all / \|V\| ≥ 0.2 | 88 % / 93 % | 77 % / 79 % |

## Caveats

- **The 6-D grid is coarse: dx = d_c.**
  - The BRT boundary sits about 1 cell inside the arrives-first boundary (the orange band in `fig_brt_slices` d–f).
  - Most 2v1 certified states with V > 0 are within one cell (3.1 % remain beyond it), and the straight-line Striker wins 180 of 181 of them, so they are errors in V.
  - Detour regions in 2v1 are below the grid resolution.
- **g_scale is sign-neutral in theory but not numerically.**
  - It was calibrated on 1v1 at N = 41: Godunov with g = 5 gives 2.1 % misclassification and 97.6 % sign agreement with the reference. LF with g = 16 gives 23 %.
  - Even at N = 151, Pr[V ≤ 0] varies from 0.78 to 0.85 for g ≥ 8. Larger g converges to about 0.78.
- **The 2v1 lookahead needs τ = 0.05.**
  - With longer horizons the Guards' endpoint-only evaluation misses crossing paths: Guard–Guard collisions, 40 % misclassification at τ = 0.15 (`diag_tau_2v1.json`).
- **The quad gap in 2v1 is one-sided.** Of the 400 quad runs, 84 were won by the Striker where the T0 rollout from the same state ended in a Guard win; only 7 went the other way.
  - The T0 Guards win by interdiction. With a 20 m/s² tracking limit, the bang-bang lookahead commands lag: flipped cases have a median closest approach of 0.39 m.
  - Altitude excursions reach about 0.2 m (median of the per-episode maximum): 9 quad Striker wins had a planar contact (≤ d_c) that missed in 3-D (`diag_quad_2v1.json`).
  - The CBF has only a small effect: without it, agreement is 80 %. Velocity-extrapolated state gives 80 % at 0.1 s and 73 % at 0.2 s.
  - A T1 (double-integrator) value would be the natural next step.
