# n2_brake: braking-distance wall/floor/ceiling constraint in the shared safety filter

The first-order wall CBF in `svg/cbf.py` lets a drone approach a wall, the floor or the ceiling at v = α·d. Stopping from that speed needs a deceleration of α·v, which is 24 m/s² at 6 m/s. The MuJoCo quadrotor cannot deliver that while it maneuvers, so drones left the arena on the quad plant only. F2 had a local braking governor inside its policies (`f2_psro/policies.py::governor`); F1 and F3 had nothing.

This folder moves a braking limit into the QP of `team_filter`, measures what the quadrotor can actually do, and reruns the quadrotor transfer tests of all three formulations on the same initial states and seeds. Run on 2026-12-04 on the shared server, with ≤ 10 CPU worker processes.

- `out/`: figures (PDF + PNG), JSON results, logs (`out/logs/`), videos (`out/videos/`), trajectories (`out/traj/`).
- `out/results.json`: every number below, collected by `compare.py`.

---

## 0. The change (code, flags, defaults)

**`svg/cbf.py::team_filter`.** With `cfg.cbf_brake=True`, each wall/floor/ceiling halfspace keeps its normal but uses a different class-K function of the distance d to the margin plane:

  speed toward the bound ≤ γ(d) = min(α d, φ(d)),  φ(d) = √(2 a d + (a τ)²) − a τ  (`brake_speed`)

- **What φ means.** φ(d) is the largest speed from which a plant that decelerates at a after a lag τ stops within d (v τ + v²/2a ≤ d). The constraint is therefore the velocity-command form of the braking barrier h_b = d − v τ − v²/(2a) ≥ 0.
- **Deceleration demand.** Along the boundary profile the plant is asked for at most a (φ φ′ < a), never α·v.
- **Behavior near and past the bound.** Within d* = 2a(1 − ατ)/α² = 0.1 m of the margin plane the old α d bound is the tighter one. Past the plane (d < 0) φ continues linearly (d/τ), so the drone is pushed back out.
- **Cost.** It replaces the bound of the existing halfspace. There is no extra constraint, so the QP is no more expensive.
- **`extra=(A_x, b_x)`** keeps working unchanged.

**New `GameConfig` fields (`svg/config.py`).** Every one acts only when `cbf_brake=True`:

| field | default | meaning |
|---|---|---|
| `cbf_brake` | **False** | braking class-K function on walls/floor/ceiling |
| `cbf_brake_a`, `cbf_brake_tau` | 4.0 m/s², 0.2 s | braking deceleration and lag, all bounds |
| `cbf_brake_a_up`, `cbf_brake_tau_up` | 2.0 m/s², 0.3 s | ceiling only; `None` = same as above |
| `cbf_brake_team` | False | the same profile on the teammate barrier (closing speed, relative deceleration 2a). **Not recommended** (§2) |

With the defaults, `team_filter` is **bit-identical** to the committed version. This was checked on random batches in 3-D and planar mode, n = 1/3/5, both teams, with and without `extra`. The "old" reruns below also reproduce the published F1, F2 and F3 numbers exactly.

**`f2_psro/policies.py`.** The governor is now switchable: the module flag `GOVERNOR_ON` (read at call time, so the MAPPO wrappers and `VecGame` follow it), or `SVG_F2_GOVERNOR=0` in the environment before import. The default is on, which is the original behavior. `keep_in`/`clip_box` (policy way-points) are untouched.

---

## 1. What the quadrotor can actually do (`measure_brake.py`)

### What we ran
- **Open-loop stops (A).** One drone at v₀ toward a wall, the floor, the ceiling, or in a 45° dive is commanded to stop. Three start states:
  - steady cruise;
  - still accelerating toward the bound;
  - cruise plus a simultaneous 5 m/s sideways reversal, which uses the whole 20 m/s² horizontal authority.
- **Closed loop through `team_filter` (B).** A full-speed command toward the floor, the ceiling or a wall (several angles), with or without per-step Gaussian command jitter (std 0.3 or 0.6 of v_max per axis). This is 72 cases × 19 brake settings. The plant runs in a large arena, so overshoot is measured rather than truncated by the referee.
- **Command jitter with no filter (C).** A zero-mean jittered command, logging the collective thrust the controller asks for and the thrust the rotors deliver.

### Results

| stop from 6 m/s | steady cruise | + sideways reversal | fitted (a, τ), cruise |
|---|---|---|---|
| wall | 1.56 m | 2.46 m | 31 m/s², 0.16 s |
| floor | 1.41 m | 1.72 m | 25 m/s², 0.11 s |
| ceiling | 2.36 m | **3.42 m** | **9 m/s²**, 0.07 s |
| 45° dive | 1.36 m | 1.80 m | 39 m/s², 0.15 s |

- The model with a = 4, τ = 0.2 predicts 5.7 m at 6 m/s. It upper-bounds every cruise and sideways-reversal stop above 1 m/s.
- Only the "still accelerating" start at 1–2 m/s exceeds it, by ≤ 0.45 m: the drone must first flip its tilt. The margin plane absorbs this (0.45 m to the walls and ceiling, 0.30 m to the floor's removal height).
- The ceiling is the weakest direction. The vertical loop can ask for at most −8 m/s², so stopping a climb is slow.

| closed loop, no jitter (worst of 8 approaches) | worst clearance to the hard boundary |
|---|---|
| first-order CBF (no brake) | **−0.31 m (exit**: vertical climb into the ceiling) |
| brake a = 4, τ = 0.2 | +0.24 m (floor), +0.39 m (ceiling), +0.40 m (walls) |
| brake a = 8, τ = 0.1 | +0.18 m |
| brake a = 12, τ = 0.1 | −0.07 m (exit): too optimistic |
| any setting, jitter 0.3–0.6 | 33–48 of 64 jittered runs exit (off: 48) |

![brake measurement](out/fig_brake_measure.png)

**Figure `fig_brake_measure`.**
- **(a) Stopping distance vs speed.** Solid: steady cruise. Dotted: with a sideways reversal. Black: the braking model a = 4, τ = 0.2, which lies above every measured curve.
- **(b) Worst clearance with the brake in the loop (steady command).** Every brake setting with a ≤ 8 keeps 0.18–0.29 m of clearance. Without the brake (dashed) the drone exits.
- **(c) Zero-mean command jitter makes the quad climb.** The climb is 0.6 m in 2 s at jitter 0.05·v_max and 2–4 m at 0.2–0.45 (MAPPO's action noise is 0.25–0.45). Part C logs the cause: at jitter 0.2 the controller asks for 4.0 m/s² of collective thrust and the rotors deliver 12.7 m/s². The attitude loop asks for torques that need negative rotor thrust; the mixer clips those rotors to 0, which adds collective thrust.

### What it tells us
- **(a, τ) = (4, 0.2), the governor's values, is a measured, conservative bound on walls and floor.** In closed loop it stops the drone 0.05 m inside the margin plane at the walls and 0.06 m beyond it at the floor. a ≥ 12 is too optimistic.
- **The ceiling deserves a smaller a.** It is the slowest stop (3.4 m from 6 m/s with a maneuver), and it is also where the jitter-driven climb pushes.
- **No velocity-command filter can stop the jitter climb.** The plant does not track the command (the vertical command is ≤ 0 while the drone rises at 2–3.5 m/s; `diag` in §2). Only distance to the ceiling helps statistically.

---

## 2. Rerun of the quadrotor transfer tests

### What we ran
- **F1** (`f1_quad_transfer.py`, a copy of `f1_hj/quad_transfer.py`). The HJ minimax-lookahead policy on 400 states per game, planar quad, compared with T0. Added: boundary exits and minimum wall clearance.
  - The 2v1 value is read from `V_2v1_fp16.npy`, the same grid already cast to fp16; the original casts it on load.
- **F2** (`f2_quad_eval.py`). The 13 validation pairings of `f2_psro/final_eval.py`: 200 quad + 200 kin matches each, the same seeds (900000 + 1000·c, chunks of 10) and the same instrumentation as `analysis.behavior_task`. Added: exits by floor/wall/ceiling, minimum clearance, minimum teammate distance. Configurations:
  - `fo`: first-order CBF, governor off;
  - `gov`: first-order CBF + governor (= the published run; reproduced exactly);
  - `brake`: brake a = 4, τ = 0.2 on every bound, governor off;
  - `brake_gov`: brake + governor;
  - `brake_team`: `brake` + teammate brake;
  - `new_a2_t0.3`: a more conservative brake everywhere;
  - `ceil`: **recommended**, a = 4, τ = 0.2, with the ceiling at a = 2, τ = 0.3, governor off. This is `GameConfig(cbf_brake=True)`;
  - `new_a4_t0.2_u1_t0.4`: an even more conservative ceiling;
  - plant ablations `desat`/`vp` (§3).
- **F3** (`f3_mujoco_demo.py`, a copy of `f3_exploit/mujoco_demo.py`). The five demos with the original candidate-selection and seeds, on two candidate sets:
  - 16 candidates per demo, whose first 8 are the original set (the "old" first-8 win rates reproduce `f3_exploit/out/mujoco/mujoco_summary.json`);
  - an extended set with a 1024-state pool and up to 64 candidates per demo.

  "old" filters only the Guards and only for k = 2, as the original did. "new" passes every drone through `team_filter` with the brake.
  - Some 2v1 runs hit GPU out-of-memory (the GPU is shared) and were run on the CPU (`JAX_PLATFORMS=cpu`). The CPU rerun of "old" reproduced the GPU results exactly.

### Results

**F1 (400 states per game, planar quad, HJ lookahead).** The walls are the only bounds in planar mode, so the ceiling setting is irrelevant.

| game | config | quad Striker win | quad = T0 (all / \|V\| ≥ 0.2) | flips S-win(quad)/G-win(T0), reverse | boundary exits | min wall clearance |
|---|---|---|---|---|---|---|
| 1 S vs 1 G | first-order CBF (old) | 0.818 | 88.00 % / 93.0 % | 20, 28 | **2** (1 S, 1 G) | 0.035 m |
| 1 S vs 1 G | braking CBF | 0.820 | **88.25 %** / 93.6 % | 20, 27 | **0** | 0.102 m |
| 1 S vs 2 G | first-order CBF (old) | 0.790 | 77.25 % / 79.3 % | 84, 7 | 0 | 0.070 m |
| 1 S vs 2 G | braking CBF | 0.778 | **78.00 %** / 79.9 % | 80, 8 | 0 | 0.102 m |

**F2, safety totals over the 13 pairings (2600 quad matches per configuration).**

| config | scripted exits (/1800) | MAPPO exits (/800) | floor / wall / ceiling | friendly fire | CBF intervention rate | closest teammates | σ*–σ* Striker win quad / kin |
|---|---|---|---|---|---|---|---|
| `fo` first-order, no governor | 46 | 624 | 17 / 18 / 635 | 1 | 0.54–0.68 | 0.259 m | 0.925 / 0.750 |
| **`gov` published (old)** | 2 | 174 | 0 / 0 / 176 | 0 | 0.49–0.68 | 0.251 m | 0.945 / 0.755 |
| `brake` a 4, τ 0.2 (new) | 1 | 294 | 0 / 0 / 295 | 2 | 0.61–0.75 | 0.261 m | 0.935 / 0.755 |
| `brake_gov` brake + governor | 0 | 178 | 0 / 0 / 178 | 1 | 0.49–0.68 | 0.251 m | 0.935 / 0.755 |
| `brake_team` + teammate brake | 2 | 507 | 1 / 0 / 508 | 0 | 0.73–0.87 | 0.278 m | 0.870 / 0.710 |
| `new_a2_t0.3` a 2, τ 0.3 everywhere | 0 | 72 | 0 / 0 / 72 | 0 | 0.76–0.93 | 0.269 m | 0.915 / 0.730 |
| **`ceil` recommended** | **0** | **91** | 0 / 0 / 91 | 1 | 0.62–0.81 | 0.263 m | **0.925 / 0.765** |
| CEIL_U1_ROW |

(d_c = 0.25 m. The closest-teammates column is the minimum over all 2600 matches, sampled at 50 Hz.)

**F2, per pairing: quad Striker win (kin in parentheses) and boundary exits per match.**

F2_PAIR_TABLE

**F3** (our side's win rate on the quad, boundary exits).

F3_TABLE

![old vs new](out/fig_old_vs_new.png)

**Figure `fig_old_vs_new`: boundary exits per match (top) and quadrotor win rates (bottom), per pairing.**
- **Colors.** Blue: first-order CBF alone (F1/F3 old; F2 with the governor off). Orange: the published F2 layer (first-order CBF + governor). Green: the braking CBF with a = 4, τ = 0.2 everywhere, governor off. Yellow: the recommended braking CBF (ceiling a = 2, τ = 0.3), governor off. Black ticks: the same configuration on the T0 (F1) or kin (F2) tier.
- **F1.** The brake removes the two 1v1 exits, and win rates are unchanged.
- **F2 scripted.** Without the governor, the first-order CBF lets drones out up to 0.085 times per match (`bubble_skirt`). Every braking configuration brings that to 0–0.005, as the governor did. Win rates move within the sampling error (±0.035 at n = 200), and the kin ticks barely move.
- **F2 MAPPO.**
  - The symmetric brake (green) is worse than the governor on self-play: 1.13 vs 0.68 exits per match.
  - The recommended brake with the conservative ceiling (yellow) is better than the governor on every MAPPO pairing: 0.375 / 0.08 / 0 / 0 vs 0.68 / 0.165 / 0.025 / 0.
  - Every remaining exit is a ceiling exit.
- **F3.** In `G GTO vs HJ S` the unfiltered HJ Striker left the arena in 15 of 64 extended matches, and the Guard in 2. Every one of those 17 matches counted as a Guard win. With every drone filtered and braked there are 0 exits, and the Guard's quad win rate is 0.61 instead of 0.64: the exits were free wins. The other four demos are unchanged: 0 exits, the same outcomes, and all five demo videos are still won by our side.

**Videos (`out/videos/`, MuJoCo quadrotors, 0.5× speed; HTML replays alongside):**
- `f2_sweeper_vs_sigmaGstar_s914000_e8_{none,new}.mp4`: the same match (seed 914000, env 8, `sweeper` vs σ_G*), governor off in both. With the first-order CBF a Striker dives into the floor at 4.4 m/s at t = 1.33 s. With the brake it levels off and the match continues (the Strikers win both). The two videos are frame-identical until the dive.
- `f1_1v1_ep377_{old,brake}.mp4`: F1 1v1 state 377. With the first-order CBF the Striker leaves through the +x wall at t = 3.12 s. With the brake it never does (min clearance 0.10 m) and is interdicted at t = 2.12 s. It starts 0.7 m from the y-wall margin, so the brake changes its path from the first second, and the two videos diverge early.
- `replay_*.html`: both cases in the browser.

### What it tells us
- **The brake does what the governor did, for every formulation, from one place.**
  - Every floor exit and every momentum-driven wall exit is gone: F1 1v1 2 → 0, F3 17 → 0 (extended set), F2 scripted without governor 46 → 0–1.
  - The closed loop keeps 0.24–0.40 m from the hard boundary when tracking is good.
- **The headline numbers barely move.**
  - F1 agreement: 88.0 → 88.25 % (1v1), 77.25 → 78.0 % (2v1); the flip asymmetry stays (80 vs 8).
  - F2 σ* vs σ*: 0.945 → 0.925 on the quad, 0.755 → 0.765 on kin.
  - Every kin win rate changes by ≤ 0.03 (with the ceiling setting), so the PSRO equilibrium computed with the governor is still the right object.
- **The remaining MAPPO exits are a plant problem, not a filter problem.**
  - They are 100 % ceiling exits by drones whose vertical command is already ≤ 0. The stochastic MAPPO actions (noise 0.25–0.45 of v_max per step) saturate the attitude loop, the mixer clips rotors at 0, and the drone climbs (§1 C).
  - The governor hid this with a ceiling plane 0.25 m lower. The recommended ceiling brake (a = 2, τ = 0.3) does it better: self-play exits 0.68 → 0.375, the other MAPPO pairings ≤ 0.08.
  - Making the ceiling even more conservative (a = 1, τ = 0.4; CEIL_U1_SUMMARY) or the whole filter (a = 2, τ = 0.3 everywhere: 0.295) helps a little more, but it raises CBF interventions to 0.8–0.9 and moves kin win rates by up to 8 points.
- **The teammate brake does not help.**
  - The quadratic teammate barrier already asks for a bounded deceleration: ≈ (α/2)² r relative, ≤ 12 m/s² per drone at full closing speed, inside the 20 m/s² authority.
  - Braking it as well raises interventions from 0.6–0.75 to 0.73–0.87 and shifts σ* vs σ* by −6.5 points (quad) and −4.5 (kin). Its minimum teammate distance (0.278 m) is the best of the plant-unchanged configurations, but it does not fix the quad's near-misses, and MAPPO exits nearly double (507 vs 294).
  - All configurations come within 0.25–0.28 m of a teammate on the quad (d_c = 0.25). That near-miss margin exists in the published run too (0.251 m) and is a separate issue (the teammate barrier is P0-level as well).

---

## 3. Plant ablation: can a better mixer remove the climb? (diagnostic only)

`plant_desat.py` subclasses the controller in this folder only; `svg/quad.py` is unchanged. Two variants, monkeypatched into `QuadSim` (`*_desat`, `*_vp` configurations, quad only):
- **`desat`:** thrust-preserving motor desaturation (torques scaled so that no rotor clips).
- **`vp`:** vertical-priority collective (T = m(g + a_z)/b3_z), a 60° tilt limit, and desaturation.

**Single drone.**
- Both remove the jitter climb: from +1.1 to +5.1 m in 2 s down to −0.1 to −0.9 m (`desat`) and 0.00 m (`vp`). Step response t90 goes 0.42 → 0.44 s.
- `vp` also holds altitude within 1 cm through full-speed reversals (the original rises 0.25 m; `desat` drops 2 m).

**In the game, both are much worse.**

| config (governor off unless noted) | scripted exits /1800 | MAPPO exits /800 | floor / wall / ceiling | friendly fire | σ*–σ* quad |
|---|---|---|---|---|---|
| brake + `desat` | 1167 | 209 | 1349 / 27 / 0 | 14 | 0.765 |
| governor + `desat` | 1121 | 199 | 1296 / 24 / 0 | 10 | 0.785 |
| brake + `vp` | 1421 | 832 | 1521 / 732 / 0 | 24 | 0.725 |
| governor + `vp` | 1409 | 670 | 1456 / 623 / 0 | 19 | 0.740 |

The ceiling exits vanish, but scaling torques to fit the rotors costs attitude authority (T/W ≈ 3.1, attitude ω_n = 28 rad/s). Drones then sink into the floor or overshoot walls during aggressive maneuvers. So the diagnosis holds (the per-rotor clipping causes the climb), but a real fix is a controller redesign: attitude gains and thrust allocation together, or smoothing of the MAPPO commands. A redesign changes every quad number in the paper.

---

## 4. Recommendation (not applied)

1. **Flip `cbf_brake` to True** as the default for the quadrotor plant, with the field defaults as they now are: a = 4, τ = 0.2, ceiling a = 2, τ = 0.3. **Turn the F2 governor off** (`policies.GOVERNOR_ON = False`), so there is one safety mechanism, in the shared filter, for F1, F2 and F3.
2. **What changes in the headline numbers if flipped.** All from the tables above, same states and seeds:
   - **F1 quad = T0 agreement.** 88 % → 88.25 % (1v1) and 77 % → 78 % (2v1). Flips are 20/27 and 80/8 instead of 20/28 and 84/7, and boundary exits go 2 → 0.
   - **F2 σ* vs σ*.** 0.945 → 0.925 on the quad, 0.755 → 0.765 on kin.
   - **F2 safety (2600 quad matches).** 0 friendly fire → 1, in `σS* vs MAPPO-G(BR)`. Boundary exits: scripted 2 → 0, MAPPO self-play 0.68 → 0.375 per match, MAPPO-S vs σ_G* 0.165 → 0.08. CBF intervention rate "0.5–0.7" → "0.6–0.8".
   - **F3.** The five demos are unchanged (all five our-side wins, 0 exits). `guard_gto_vs_hj_striker` on the extended set: 17 exits → 0, quad Guard win 0.64 → 0.61.
   - **The abstract's caveat.** "Boundary exits needed an extra braking limit near walls and floor" becomes "the shared CBF enforces a braking-distance wall constraint, measured on the quadrotor". The remaining MAPPO ceiling exits are attributed to the plant's mixer saturating under stochastic commands.
3. **Training is not invalidated.** PSRO and MAPPO were trained in the kin tier with the governor. With the recommended brake and no governor, every kin win rate in the validation set moves by ≤ 0.03 (σ* vs σ* 0.755 → 0.765), so retraining is not required for the abstract. A future PSRO/MAPPO run should train with the brake in the loop and the governor off.
4. **If only one switch is acceptable now:** `brake_gov` (brake on, governor left on). It reproduces the published F2 numbers within one match per pairing and adds the protection to F1/F3.

**Decisions for the coordinator:**
- whether to flip the defaults (this affects every agent's later runs);
- whether to touch the quad controller. The clipping is the cause of the residual MAPPO exits, but the two quick fixes tried here make things worse in play.
- whether to evaluate MAPPO deterministically on the quad (mean action), which would also remove most of the jitter.

---

## Caveats
- **What the closed-loop bound covers.** It is measured for one drone with smooth commands. With jittery commands no setting of (a, τ) prevents exits (§1 B), because the plant does not track the command.
- **The ceiling setting was chosen on the same F2 validation matches it is evaluated on.** We compared a = 2/τ = 0.3 with a = 1/τ = 0.4 on the ceiling only. Both scripted and MAPPO numbers move little between them, but the selection is not held out.
- **Small counts.** 200 matches per pairing: one exit or one friendly-fire event is 0.005, and differences of ≤ 0.035 in win rate are within one standard error. The F3 demos have ≤ 64 states each.
- **F3 "new" changes two things at once.** It filters every drone (the original did not filter the Striker, or the single Guard in 1v1) and adds the brake. A filter-only control (`--cfg filt`) is implemented but was not run.
- **Shared-GPU fallback.** Some F3 2v1 runs used the CPU backend after GPU out-of-memory errors (the GPU is shared). The CPU "old" rerun matched the GPU results exactly.
- **The teammate barrier.** It still comes within 1 mm of d_c on the quad (0.251 m in the published run). It never interdicted in the scripted runs, but it is not a hard guarantee on the plant.

## Rerun
```bash
cd ~/svg_sim && source .venv/bin/activate
export MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
python n2_brake/measure_brake.py 10                     # plant measurement + fig_brake_measure (11 min on 1 worker)
python n2_brake/f1_quad_transfer.py --k 1 --n 400 --tag old
python n2_brake/f1_quad_transfer.py --k 1 --n 400 --tag brake --brake
python n2_brake/f1_quad_transfer.py --k 2 --n 400 --tag old            # needs ~20 GB free GPU (2v1 value)
python n2_brake/f1_quad_transfer.py --k 2 --n 400 --tag brake --brake
python n2_brake/f2_quad_eval.py --configs old,new,none,brake_gov,new_team --workers 10          # ~3.5 min per config
python n2_brake/f2_quad_eval.py --configs new_a2_t0.3 --tag f2_quad_eval_sens --workers 10
python n2_brake/f2_quad_eval.py --configs new_a4_t0.2_u2_t0.3,new_a4_t0.2_u1_t0.4 --tag f2_quad_eval_ceil --workers 10
python n2_brake/f2_quad_eval.py --configs new_desat,old_desat --plants quad --tag f2_quad_eval_desat --workers 10
python n2_brake/f2_quad_eval.py --configs new_vp,old_vp --plants quad --tag f2_quad_eval_vp --workers 10
python n2_brake/f3_mujoco_demo.py --cfg old --n_cand 16 && python n2_brake/f3_mujoco_demo.py --cfg new --n_cand 16
python n2_brake/f3_mujoco_demo.py --cfg old --n_cand 64 --pool 1024 --tag _ext   # and --cfg new
#   (GPU out-of-memory on the 2v1 demos: prefix JAX_PLATFORMS=cpu F3_ONLY=2 and add --tag _cpu; results are identical)
python n2_brake/videos.py f1 --k 1 --ep 377
python n2_brake/videos.py f2 --pair "sweeper vs sigmaG*" --seed 914000 --env 8 --configs none,new
python n2_brake/compare.py                              # results.json, tables, fig_old_vs_new
```
The recommended configuration in `f2_quad_eval.py` is `--configs rec` (`GameConfig(cbf_brake=True)` + governor off). It is identical to `new_a4_t0.2_u2_t0.3`.

## Files
| file | content |
|---|---|
| `measure_brake.py` | plant stopping distances, closed-loop brake grid, jitter climb → `out/brake_measure.json`, `out/fig_brake_measure.*` |
| `f1_quad_transfer.py` | copy of `f1_hj/quad_transfer.py` with `--brake` and exit accounting → `out/f1_quad_{1v1,2v1}_{old,brake}.json` |
| `f2_quad_eval.py` | F2 validation pairings under safety configurations → `out/f2_quad_eval*.json` (per-exit details in `quad_exit_list`) |
| `f3_mujoco_demo.py` | copy of `f3_exploit/mujoco_demo.py` with `--cfg old/new/filt` → `out/f3_mujoco_*.json` |
| `plant_desat.py` | controller variants for the plant ablation (`DesatController`, `VertPrioController`) |
| `videos.py` | old-vs-new quad videos and HTML replays → `out/videos/` |
| `compare.py`, `plotstyle.py` | tables, `out/results.json`, `out/fig_old_vs_new.*` |
| `run_when_gpu.sh` | helper: wait for free GPU memory, then run |
