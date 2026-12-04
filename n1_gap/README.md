# N1: closing the gap between HJ/T0 predictions and quadrotor outcomes (Formulation 1)

**Question.** In F1, the HJ value V and the T0 rollouts predict who wins each 400-state test set, but the
MuJoCo quadrotors (T2) agree with T0 only 88 % (1 Striker vs 1 Guard) and 77 % (1 Striker vs 2 Guards) of the
time, and the 2-Guard gap is one-sided (84 states flip Guard win → Striker win, 7 the other way). Where does
the gap come from, can a margin-adjusted value predict the quad outcome, and can the Guards be fixed so that
they actually win where V says they win?

**Answer in one paragraph.** The 2-Guard gap has two separate causes, and acceleration limits are only one
of them. (1) The deployed within-team CBF (class-K gain α = 4 on h = |Δp|² − 0.55²) caps how fast the two
Guards may close on each other, so the pincer that the HJ Guards play cannot be flown. On the single
integrator alone (T0-kin, same 50 Hz pipeline) this drops agreement with T0 from 95.5 % (no CBF) to 72 %.
(2) The HJ lookahead is played on the *measured* state, but the drones cannot change velocity
instantly (lag ≈ 0.2–0.3 s). Playing the same value at the *lag-compensated* state p + τ·v
(Guards only, τ calibrated on held-out states) restores most Guard wins on both T1 and the quadrotor.
On the quad, 1 Striker vs 2 Guards, agreement with T0 goes from 77 % to 88 % and the Guard win rate where
V > 0 goes from 48 % to 81 %, with no change to the plant or the safety filter. Retuning the CBF gain
(α = 25) adds a few more points (90.8 % agreement with sign V, Guard win 88 %) but needs a decision: it causes
one Guard–Guard collision in 400 matches. Margin-adjusted values (slower effective Guard, smaller capture
radius) do **not** close the gap: the best margin moves agreement by ≤ 2 points, and the margin calibrated on
1v1 makes the held-out 2v1 prediction worse.

---

## What we ran

All runs use the same 400 initial states per game as `f1_hj/quad_transfer.py` (the **test set**, states
0–399 of `f1_hj/out/samples_*.npz`) and the same HJ policy: a one-step minimax lookahead on V (τ = 0.05 s;
32 headings in 1v1, 12 per Guard in 2v1) on the original grids. Our runner (`common.run_batch`) reproduces
the original quad outcomes exactly (400/400 in both games). States 400–799 of the same T0 sample are the
**calibration set** used to choose the lag-compensation horizon τ.

1. **Plant response** (`step_response.py`). Velocity-command steps (start 0 → 5 m/s, 90° turn, reversal) on the
   quad and on the T1 point mass, to measure the lag and the altitude excursions.
2. **Tiers on the same states** (`evaluate.py`):
   - **T0** = the f1_hj reference rollout (100 Hz single integrator, no CBF);
   - **T0-kin** = `svg.kin.KinSim` in single-integrator mode, inside the deployed 50 Hz pipeline (team CBF, referee);
   - **T1** = `KinSim` with the velocity loop (kv 5.5) and |a| ≤ 20 m/s²;
   - **T2** = the MuJoCo quadrotor.
   We varied the team CBF (deployed α = 4, α = 25 and 100, off) and the control rate (50 / 100 Hz) to separate
   the causes. The CBF gain is changed only on our own `GameConfig` instance; `svg/` is untouched.
3. **Margin-adjusted values** (`margin_scan.py`, new backward-compatible options in `f1_hj/hj_solver.py`):
   - `dv`: effective Guard speed v_G − Δv;
   - `ddc`: effective capture radius d_c − δ;
   - `dc_gg`: Guard–Guard exclusion radius in l, set to the CBF distance 0.55 m (the value of the game with
     the team CBF's separation).
   We scanned 1v1 (N = 101, 40 solves, about 10 s each; spot checks at N = 151), picked the margin that best
   predicts the quad outcome, and validated it on 2v1 (held out; N = 41 Godunov, 4 solves of about 3 min).
   With the defaults the solver reproduces `V_1v1.npz` (LF, N = 151) and `V_1v1_N41_god5.npz`
   (Godunov) **bit for bit** (checked). Only the values at the sample states were kept; no new grid is
   stored.
4. **Guard fixes on the strategy layer** (the Striker's policy is unchanged):
   - **Lag compensation** (`--guard_pred τ --guard_pred_self`): the Guards evaluate the same HJ lookahead at
     x̃ = p + τ·v for every drone, with measured velocities. For a first-order velocity loop with time
     constant τ, p + τ·v is where the drone ends up, relative to a single integrator, once a new command
     takes effect. So x̃ is the state the T0 value should be read at.
   - **Choosing τ.** We scanned τ on the calibration states, per game and plant. The criterion was agreement
     with sign V, and ties within one state went to the smaller τ. We then report the test states.
   - **Terminal guidance** (`--tg`, `common.Guidance`): a model-predictive intercept inside 1–2.5 m. It
     simulates 48 constant commands through the T1 lag model and picks the one with the smallest predicted
     miss (nominal, or worst case over 8 Striker evasions).
   - **Altitude-priority controller** (`quad_alt.py`, both teams): tilt-compensated thrust and a stiffer
     z loop. This is a plant change, reported separately.
   - **CBF-consistent value**: both players use the `dc_gg = 0.55` value.
5. **Symmetric check**: the Striker also lag-compensates (`--striker_pred`).
6. **Videos** (`make_videos.py`): 2v1 test states where the original Guards miss on the quad and the
   lag-compensated Guards interdict.

## Results

### Plant response (`out/step_response.json`, `fig_step_response`)

| manoeuvre (5 m/s) | quad t63 | quad lag distance | T1 t63 | T1 lag distance | v²/2a model | quad max altitude dev. (original → alt. priority) |
|---|---|---|---|---|---|---|
| start 0 → 5 | 0.28 s | 1.16 m | 0.20 s | 0.90 m | 0.63 m | 0.11 → 0.02 m |
| 90° turn | 0.34 s | 2.01 m | 0.24 s | 1.50 m | 1.25 m | 0.18 → 0.06 m |
| reversal | 0.40 s | 3.39 m | 0.32 s | 2.72 m | 2.50 m | 0.13 → 0.02 m |

The equivalent lag (lag distance / |Δv|) is 0.23–0.34 s on the quad and 0.18–0.27 s on T1. These lag distances
are metres, an order of magnitude larger than d_c = 0.25 m. The quad adds about 0.06–0.1 s of dead time
(attitude loop) on top of T1.

### Tiers, original HJ Guards (test set, 400 states; [95 % bootstrap interval])

| | agree with T0 | agree with sign V | Guard win where V > 0 | Striker win where V ≤ 0 |
|---|---|---|---|---|
| **1v1** T0-kin | 99.8 | 94.5 | 74.4 | 100 |
| 1v1 T1 | 87.2 [84, 90] | 87.0 | 47.7 [37, 58] | 97.8 |
| 1v1 T2 quad | 88.0 [85, 91] | 90.2 | 69.8 [60, 79] | 95.9 |
| **2v1** T0-kin, 100 Hz, no CBF | 99.8 | 94.2 | 91.0 | 96.6 |
| 2v1 T0-kin, no CBF | 95.5 | 93.0 | 87.4 | 97.0 |
| 2v1 T0-kin, CBF α = 4 (deployed) | **72.2** [68, 76] | 70.8 | **30.5** [23, 38] | 99.6 |
| 2v1 T0-kin, CBF α = 4, 100 Hz | 73.5 | 70.5 | 31.7 | 98.3 |
| 2v1 T0-kin, CBF α = 25 / 100 | 94.8 / 96.0 | 92.2 / 93.5 | 85.6 / 88.6 | 97.0 / 97.0 |
| 2v1 T1, CBF α = 4 | 78.8 [75, 83] | 77.8 | 49.1 [42, 57] | 98.3 |
| 2v1 T1, CBF α = 25 / off | 79.8 / 80.2 | 78.8 / 79.2 | 50.9 / 53.3 | 98.7 / 97.9 |
| 2v1 T2 quad, CBF α = 4 | 77.2 [73, 81] | 77.2 | 47.9 [41, 55] | 98.3 |
| 2v1 T2 quad, CBF α = 25 / off | 78.2 / 80.0 | 77.8 / 79.5 | 50.3 / 55.1 | 97.4 / 97.0 |
| 2v1 T0-kin / T1 / quad, Guards and Striker on the CBF-consistent value (dc_gg = 0.55) | 72.0 / 77.0 / 74.5 | 71.0 / 76.5 / 75.0 | 31.1 / 45.5 / 42.5 | 99.6 / 98.7 / 98.3 |

Guard–Guard collisions: 0 everywhere except T1 without CBF (12), T1 α = 25 (3), and quad α = 25 (16).

### Guard fix: lag-compensated HJ lookahead (test set)

τ was chosen on the calibration set (see `fig_lag_compensation`):
- T1: 0.15 s (1v1), 0.1 s (2v1);
- quad: TBD_TAU1Q s (1v1), 0.15 s (2v1; 0.15 and 0.2 differ by one state).

| | agree with T0 | agree with sign V | Guard win where V > 0 | Striker win where V ≤ 0 | G–G collisions |
|---|---|---|---|---|---|
| 1v1 T1, original → lag-comp. (τ 0.15) | 87.2 → **94.2** | 87.0 → **97.5** | 47.7 → **94.2** [89, 99] | 97.8 → 98.4 | 0 |
| 1v1 quad, original → lag-comp. (τ TBD_TAU1Q) | 88.0 → TBD | 90.2 → TBD | 69.8 → TBD | 95.9 → TBD | 0 |
| 2v1 T1, original → lag-comp. (τ 0.1) | 78.8 → **87.8** | 77.8 → **88.2** | 49.1 → **77.2** | 98.3 → 96.1 | 0 |
| 2v1 T1, lag-comp. + CBF α = 25 | 93.5 | 94.0 | 91.6 [87, 95] | 95.7 | 0 |
| **2v1 quad, original → lag-comp. (τ 0.15)** | 77.2 → **87.8** [85, 91] | 77.2 → **88.2** [85, 91] | 47.9 → **81.4** [76, 87] | 98.3 → 93.1 [90, 96] | 0 |
| 2v1 quad, lag-comp. + CBF α = 25 | 89.2 [86, 92] | 90.8 [88, 94] | 88.0 [83, 93] | 92.7 | 1 |

Paired tests on the same states (exact McNemar on agreement with T0):
- 2v1 quad original → lag-comp.: 65 states fixed, 23 broken, p = 9·10⁻⁶. The paired 95 % interval of the gain is +6 to +15 points (agreement with T0) and +25 to +42 points (Guard win where V > 0).
- 1v1 T1: 44 fixed / 16 broken, p = 4·10⁻⁴.

The 2v1 flips are now two-sided: 29 Guard→Striker and 20 Striker→Guard, against 84 / 7 before.

**Other fixes (negative or neutral):**

| | result |
|---|---|
| terminal guidance (MPC intercept), T1 | 1v1: Guard win where V > 0 48 → 59–61 %; 2v1: 49 → 56–62 %; agreement +2–6 pts. On T0-kin it destroys the 1v1 Guard wins (75 → 0 %): the HJ Guard wins 1v1 by *shadowing*, and chasing gives that up. Combined with lag compensation it is worse than lag compensation alone. |
| altitude-priority controller (quad) | median max altitude deviation 0.19 → 0.07 m; planar-contact-but-3-D-miss Striker wins 6–8 → 0–3. Outcomes unchanged within noise: 1v1 agreement with T0 88.0 → 89.0, 2v1 77.2 → 75.8; with lag compensation in 2v1, 87.8 → 86.0. |
| CBF-consistent value (dc_gg = 0.55) | changes sign V on 2 of 400 states; as a policy it does not help (table above). The 0.55 m separation itself costs the Guards almost nothing; what the CBF removes is the *approach rate* (see below). |
| Striker lag-compensates too (symmetric) | 1v1 T1: agreement with sign V 94.5 %, Guard win where V > 0 84 % (fine). 2v1 T1: 68.5 % (α = 4) / 78.5 % (α = 25), Guard win where V > 0 25 % / 50 %. Once both sides compensate, the 2-Guard value overstates the Guards again (see "What it tells us"). |

### Margin-adjusted values (`out/margins/`, `fig_margins`)

Agreement of sign(V_margin) with the outcome on the 400 test states. Rows 1–3 of each block are 1v1
(calibration game, N = 101 unless noted); the 2v1 rows are held out.

| margin | Pr[V ≤ 0] (all samples) | quad, original Guards | quad, lag-comp. Guards | T1, lag-comp. Guards |
|---|---|---|---|---|
| 1v1 none (N = 151 original) | 0.795 | 90.2 | (τ 0.2) 92.0 | 97.5 |
| 1v1 Δv = −0.25 (Guard *faster*; best for original quad) | 0.754 | **92.2** (N = 151: 92.2) | 91.5 | 97.0 |
| 1v1 Δv = +0.2 / +0.3 / +0.4 | 0.828 / 0.859 / 0.985 | 88.5 / 88.7 / 82.0 | 91.2 / 90.5 / 83.3 | 95.3 / 93.0 / 80.2 |
| 1v1 δ = 0.025 / 0.05 / 0.075 / 0.1 | 0.807 / 0.836 / 0.914 / 0.998 | 89.0 / 88.0 / 84.5 / 81.8 | 91.7 / 91.7 / 86.8 / 83.0 | 97.3 / 94.8 / 87.7 / 79.0 |
| 2v1 none (N = 41 original) | 0.585 | 77.2 | 88.2 | 88.2 (τ 0.1) |
| 2v1 Δv = −0.25 (1v1-calibrated, held out) | 0.546 | 73.8 | 88.7 | 86.0 |
| 2v1 Δv = +0.25 / +0.5 | 0.630 / 0.674 | 78.7 / 78.5 | 87.7 / 86.5 | 87.5 / 88.2 |
| 2v1 δ = 0.05 | 0.620 | 78.7 | 87.7 | 87.0 |
| 2v1 dc_gg = 0.55 (CBF separation) | 0.594 | 77.2 | 88.7 | 88.0 |

The "lag-comp." columns use the τ of the headline rows: quad τ 0.2 (1v1) / 0.15 (2v1), T1 τ 0.15 (1v1) / 0.1 (2v1).

## Figures

![tiers](out/fig_tiers.png)

**`fig_tiers`: where the gap appears (original HJ Guards).**
- **1v1.** T0-kin reproduces T0 (99.8 %). The whole gap appears when the acceleration limit is switched on (T1 87 %), and the quad (88 %) adds nothing on top. T1 even loses *more* Guard wins than the quad (48 vs 70 %).
- **2v1.** The deployed team CBF alone, with no lag at all, already breaks the T0 prediction: T0-kin falls from 95.5 % without the CBF to 72 % with α = 4.
  - A stiffer CBF (α = 25 or 100) restores T0-kin to 95–96 %.
  - With lag (T1, quad), removing or stiffening the CBF alone gains only 1–3 points: the lag then becomes the bottleneck. Both causes have to be fixed.
- **Control rate.** 100 Hz instead of 50 Hz changes nothing (73.5 vs 72.2 %).

![guard fix](out/fig_guard_fix.png)

**`fig_guard_fix`: before/after on the test states.**
- Lag compensation lifts the Guard win rate where V > 0 from 48 % to 94 % on 1v1 T1, and from 48 % to 81 % on the 2v1 quad (88 % with α = 25).
- The Striker side keeps 93–98 %.
- The 2v1 quad Striker side drops 5 points (98 → 93 %). These are mostly near-ties that the Guards now win (V ≤ 0.2 in 15 of the 20 Striker→Guard flips; see Caveats).

![lag compensation](out/fig_lag_compensation.png)

**`fig_lag_compensation`: choosing τ.**
- The calibration (solid) and test (dotted) curves agree.
- **T1.** The optimum τ ≈ 0.1–0.15 s sits just below the T1 lag time 1/kv = 0.18 s.
- **Quad 1v1.** Needs a longer τ (TBD_TAU1Q s), consistent with the quad's larger reversal lag (0.34 s) and its dead time.
- **Quad 2v1.** Peaks at 0.15–0.2 s.
- Over-compensating is as bad as not compensating: on 2v1 T1, τ = 0.25 s gives Guard win 21 %.

![margins](out/fig_margins.png)

**`fig_margins`: margin-adjusted values (1v1 calibration scan).**
- **Weaker Guards do not help.** Agreement with the original quad outcome is best at Δv = −0.25, i.e. a slightly *faster* Guard: the quad Striker also lags and loses near-ties. Every Guard-weakening margin lowers it.
- **No margin is needed once the Guards compensate.** For lag-compensated Guards the original value (no margin) is best.
- **Knife edge (right panel).** The 1v1 Guard-win set collapses once ρ_eff = (v_G − Δv)/v_S drops to about 1 − d_c,eff / r_port (Δv ≈ 0.4–0.5 m/s, or δ ≈ 0.08 m). The 1v1 Guard wins by *shadowing* the Striker just outside the port. That needs ρ ≥ (R − d_c)/R at the shadowing radius R, i.e. R ≤ d_c/(1 − ρ) = 1.5 m at ρ = 5/6. So the Guard-win set exists only because the port radius (1 m) lies inside this band, which makes it very sensitive to any margin.

![step response](out/fig_step_response.png)

**`fig_step_response`: velocity-loop response and altitude.**
- **Velocity loop.** The quad (solid) lags T1 (dashed) by a dead time of about 0.06–0.1 s, then tracks it.
- **Altitude.** The original altitude loop dips 11–18 cm on a hard manoeuvre; the altitude-priority variant (dotted) dips 2–6 cm.

**Videos** (`out/videos/`, MuJoCo quadrotors, iso camera, 0.5× speed):
- `2v1_caseNNN_before_after.mp4`: left, the original Guards miss and the Striker scores; right, the lag-compensated Guards interdict. Same initial state.
- The single-view clips `2v1_caseNNN_{before,after}.mp4`.
- Trajectories (`svg.runner.save_traj` format) in `out/traj/`; replay with `python -m svg.viewer replay n1_gap/out/traj/2v1_case*.npz`.
- Cases are listed in `out/videos/cases.json`.

## What it tells us

- **"Acceleration limits" is only half the diagnosis.** In 1v1 the gap is the lag. In 2v1 the deployed team CBF is the first-order cause: its α = 4 quadratic barrier lets two Guards close on each other at only about α(d² − D²)/(4d), which is 0.7 m/s per Guard at d = 1 m, while the HJ pincer needs both at full speed. This alone takes T0-kin from 95 % to 72 %. The value with the CBF's 0.55 m separation built in barely changes (2/400 signs), so the *separation* is not the problem; the *approach-rate* limit is.
- **The T0 value is the right object; it just has to be read at the right state.** Reading V at the lag-compensated state p + τ·v recovers most predicted Guard wins without any new value function:
  - 1v1 T1: 94 %;
  - 2v1 quad: 81 %, or 88 % with a stiffer CBF.
  
  This is cheaper and more effective than any margin we tried. It is also the controller-side analogue of "a T1 value": the first-order lag is absorbed into the state at which the T0 value is read.
- **Margins are not a good predictor of the gap.**
  - A single speed or capture margin can only shrink or grow the Guard-win set uniformly. The quad errors are near-ties on *both* sides in 1v1, and structure-dependent (the pincer) in 2v1.
  - The best 1v1 margin gains 2 points and has the "wrong" sign (Guard faster). Held out on 2v1 it loses 3.4 points. Guard-weakening margins gain at most 1.5 points on 2v1.
  - The 1v1 Guard-win set has a knife edge in ρ, so any margin ≥ 0.4 m/s (or 0.08 m) wipes it out.
- **The remaining asymmetry is the follower's disadvantage under lag.** If the Striker also compensates, 1v1 stays well predicted (94.5 %). The 2-Guard pincer, however, is beaten again: Guard win where V > 0 drops to 25–50 % on T1. The Guards react to the Striker, and two lagged pursuers have to coordinate. A proper T1 (double-integrator) value, or a value with a reaction-delay information pattern, would be needed to predict *symmetric* lag-aware play in 2v1. On a grid that is out of reach (8-D / 12-D).

## Caveats

- **400 states per game.** The Guard win rate where V > 0 rests on 86 (1v1) or 167 (2v1) states, so its 95 % intervals are about ±10 / ±7 points. The quad 1v1 τ scan is noisy (non-monotone between τ 0.1 and 0.4).
- **τ was selected on held-out states** (calibration set 400–799), but the τ grid is coarse (0.05 s). The 2v1 quad choice between 0.15 and 0.2 was a one-state tie.
- **The Striker-side drop on the 2v1 quad (98.3 → 93.1 %) is real:** 20 of 233 V ≤ 0 states became Guard wins. Most are near-ties (|V| < 0.2), but not all. The lag-compensated Guards beat the T0 prediction there, and the T0 rollout itself has 4 % Striker-side errors in 2v1.
- **The CBF gain α = 25 is a diagnostic, not a recommendation of a value.** With uncompensated Guards it causes 16 Guard–Guard collisions in 400 quad matches; with lag compensation, 1. A safe redesign (e.g. a CBF on the lag-compensated positions, or h = d − D with a rate bound) is the owner's call. `svg/cbf.py` and `svg/config.py` were not changed.
- **Not tried for the quad.** Terminal guidance was tested on T1 and once on the quad (1v1, combined with lag compensation, which was worse). The altitude-priority controller is a plant change and applies to both teams.
- **Margin solves.** The 1v1 scan is at N = 101 (dx 0.1 m). Small capture margins (δ ≤ 0.05) are sub-cell; the N = 151 spot checks agree within 0.5 points. The 2v1 margins are at the coarse N = 41 (dx = d_c).

## Reproduce

From `~/svg_sim/n1_gap`, after
```bash
source ~/svg_sim/.venv/bin/activate
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform MUJOCO_GL=egl OMP_NUM_THREADS=1
```
(needs `f1_hj/out/V_1v1.npz`, `f1_hj/out/V_2v1_fp16.npy` and `f1_hj/out/samples_*.npz`; a 2v1 run uses about 10 GB of GPU memory)

```bash
python step_response.py                                                   # 10 s
# tiers (original Guards), test states
python evaluate.py --k 1 --plants t0kin,t1,quad                          # ~1.5 min
python evaluate.py --k 2 --plants t0kin,t1,quad                          # ~2 min (+1 min loading the 2v1 value)
python evaluate.py --k 2 --plants t0kin,t1 --multi ";--no_cbf;--dt_ctrl 0.01;--dt_ctrl 0.01 --no_cbf;--cbf_alpha 25;--cbf_alpha 100"
python evaluate.py --k 2 --plants quad --multi "--cbf_alpha 25;--alt"
# lag compensation: calibration (states 400-799) and test
python evaluate.py --k 1 --offset 400 --plants t1,quad --multi ";--guard_pred 0.1 --guard_pred_self;--guard_pred 0.15 --guard_pred_self;--guard_pred 0.2 --guard_pred_self;--guard_pred 0.25 --guard_pred_self;--guard_pred 0.3 --guard_pred_self;--guard_pred 0.35 --guard_pred_self;--guard_pred 0.4 --guard_pred_self"
python evaluate.py --k 2 --offset 400 --plants t1,quad --multi ";--guard_pred 0.1 --guard_pred_self;--guard_pred 0.15 --guard_pred_self;--guard_pred 0.2 --guard_pred_self;--guard_pred 0.25 --guard_pred_self;--cbf_alpha 25 --guard_pred 0.1 --guard_pred_self;--cbf_alpha 25 --guard_pred 0.15 --guard_pred_self;--cbf_alpha 25 --guard_pred 0.2 --guard_pred_self"
python evaluate.py --k 1 --plants t1,quad --multi "--guard_pred 0.15 --guard_pred_self;--guard_pred 0.2 --guard_pred_self;--guard_pred 0.3 --guard_pred_self;--guard_pred 0.15 --guard_pred_self --striker_pred 0.15"
python evaluate.py --k 2 --plants t1,quad --multi "--guard_pred 0.1 --guard_pred_self;--guard_pred 0.15 --guard_pred_self;--cbf_alpha 25 --guard_pred 0.1 --guard_pred_self;--cbf_alpha 25 --guard_pred 0.15 --guard_pred_self;--guard_pred 0.15 --guard_pred_self --alt;--guard_pred 0.1 --guard_pred_self --striker_pred 0.1"
# other Guard variants
python evaluate.py --k 1 --plants t0kin,t1 --multi "--tg --r_engage 1.0;--tg --r_engage 1.5;--tg --r_engage 2.5;--tg --r_engage 1.5 --robust"
python evaluate.py --k 2 --plants t1 --multi "--tg --r_engage 1.5 --robust;--tg --r_engage 1.0"
# margin-adjusted values (values at the sample states only -> out/margins/values_*.jsonl)
python margin_scan.py --k 1 --N 101 --dv=-0.5,-0.25,-0.1,0,0.1,0.2,0.25,0.3,0.4,0.5,1.0 --ddc=0          # ~10 s per solve
python margin_scan.py --k 1 --N 101 --dv=0 --ddc=-0.15,-0.1,-0.05,0.025,0.05,0.075,0.1,0.2
python margin_scan.py --k 1 --N 151 --dv=-0.25,0.2 --ddc=0
./run_margins_2v1.sh                                                      # 4 x ~3 min, ~29 GB GPU each, one at a time
python margin_scan.py --k 2 --dc_gg 0.55 --save_fp16 $PWD/out/V_2v1_gg055_fp16.npy   # CBF-consistent value (9.5 GB, deleted after use)
python evaluate.py --k 2 --plants t0kin,t1,quad --v2 $PWD/out/V_2v1_gg055_fp16.npy
# videos, tables, figures
python make_videos.py --fix base_gp0.15s --guard_pred 0.15 --n_cases 2
JAX_PLATFORMS=cpu python analyze_gap.py                                   # out/results.json + figures
```

Solver options (`f1_hj/hj_solver.py`, note D): `--dv`, `--ddc`, `--dc_gg`, `--fp16`; `solve(..., query=X,
return_array=False, out_dtype=...)`. Defaults are bit-identical to before. Equivalent CLI:
`python f1_hj/hj_solver.py --k 1 --N 151 --tol 3e-4 --max_time 25 --scheme lf --g_scale 16 --dv 0.2 --out ...`.

## Files

| path | content |
|---|---|
| `common.py` | policy loader, batched T0-kin / T1 / quad runner with all Guard options, terminal guidance |
| `evaluate.py` | one or many (`--multi`) variants on the test (or `--offset 400` calibration) states → `out/runs/*.npz`, `out/runs/summary.jsonl` |
| `margin_scan.py`, `run_margins_2v1.sh` | margin-adjusted solves, values at the sample states → `out/margins/values_*.jsonl` |
| `quad_alt.py` | altitude-priority quadrotor controller (variant of `svg/quad.py`) |
| `step_response.py` | plant step responses → `out/step_response.json`, `fig_step_response` |
| `make_videos.py` | before/after videos and trajectories |
| `analyze_gap.py` | `out/results.json` (all metrics, bootstrap intervals, paired tests, margin tables) and the figures |
| `out/logs/` | logs of every run |
