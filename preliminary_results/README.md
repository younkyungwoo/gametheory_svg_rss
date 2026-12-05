# Preliminary results: Strike vs Guard (RSS 2027 extended abstract)

This folder collects every result from the simulation campaign of 2026-12-04, run on one server: 38 CPU cores and one RTX PRO 5000 (48 GB). It also explains what each result shows.

- `figs/`: all figures (PDF for the paper, PNG for viewing), prefixed `F1_`, `F2_`, `F3_`.
- `tables/`: LaTeX table snippets.
- `videos/`: MuJoCo full-quadrotor videos (MP4).
- `traj/`: saved matches (`.npz`).
- `replay_*.html`: self-contained browser replays, one per team size. Open them in any browser.
- `abstract_preliminary_results.tex`: the text drafted into the extended abstract.

Rebuild the figures, tables, videos and replays with `python make_paper.py` after rerunning a formulation; this README is written by hand. To watch a saved match in the interactive MuJoCo viewer (on the VNC display):

```bash
cd ~/svg_sim && source .venv/bin/activate
DISPLAY=:0 python -m svg.viewer replay preliminary_results/traj/*.npz      # SPACE pause, N next, R restart, [ ] speed
```

---

## 0. What was simulated, and the common setup

**Game (fixed by us).**
- **Arena and port.** The arena is 10 × 10 × 5 m. The port (target) is a sphere of radius r = 1 m at the arena center.
- **Speeds.** Strikers fly at v_S = 6 m/s and Guards at v_G = 5 m/s, so the Striker is 1.2× faster (ρ = v_G/v_S = 5/6).
- **Drones and interdiction.** The drone radius is 0.15 m. Any two drones whose centers come within d_c = 0.25 m are both removed. This holds between teams (1-for-1 attrition) *and* within a team.
- **Boundaries.** Leaving the arena or touching the floor removes a drone.
- **Win condition.** The Strikers win as soon as one Striker reaches the port (M = 1). Otherwise the Guards win at T_max.
- **Information.** All positions are known to everyone (motion capture).
- **Safety layer.** A control barrier function (CBF) runs within each team only (teammates and walls). There is **no** CBF between teams: avoiding or forcing an interdiction is part of the strategy.

**Simulation stack (`svg/`).** A strategy policy outputs a velocity command at 50 Hz, using the single-integrator (P0) model. The command passes through two layers:
- **Within-team CBF-QP**, solved by Dykstra projection: pairwise teammate separation, walls, floor and ceiling, and a speed limit.
- **MuJoCo full 6-DoF quadrotor** for each drone: 0.6 kg, four rotor thrust actuators with yaw reaction torque, a cascaded controller (velocity → thrust vector → geometric SO(3) attitude → motor mixer), and 500 Hz RK4 physics.

A software referee checks interdiction, boundaries and arrival at every physics step. For search and training there is a second tier, `svg/kin.py`, a batched point-mass simulator with acceleration limits; it runs 64 matches in 0.65 s. Every headline number from the fast tier is re-validated on the quadrotor plant.

**The three formulations.**

| | Question | Team size | Main tool |
|---|---|---|---|
| **F1** | Does the HJ reach-avoid set agree with the dominance-region geometry (Prop. 1)? | 1 Striker vs 1 Guard (4-D), 1 Striker vs 2 Guards (6-D) | GPU HJ PDE solver + rollouts + quadrotor transfer |
| **F2** | Can we compute an approximate equilibrium at swarm scale, safely? | 3 Strikers vs 5 Guards | PSRO over parameterized scripted policies (CBF in the loop) vs MAPPO |
| **F3** | Can we exploit an unknown opponent without giving up the equilibrium guarantee (Props. 2–3)? | 1v1 and 1 Striker vs 2 Guards | Gift/exposure accounting on the F1 HJ value |

All results are **preliminary**: no long GPU training, about 12 hours of total compute.

---

## 1. F1: HJ reach-avoid value vs. dominance geometry (Prop. 1)

### What we ran
1. **Solved the HJI reach-avoid PDE on the GPU** (JAX) for the planar game at the z = 2.5 m slice.
   - The Striker minimizes the value V, so V(x) ≤ 0 means a Striker win under optimal play.
   - 1v1: 4-D grid, 151⁴ = 5.2·10⁸ nodes, Δx = 0.067 m, Lax–Friedrichs scheme, solved in 125 s.
   - 1 Striker vs 2 Guards: 6-D grid, 41⁶ = 4.75·10⁹ nodes, Δx = 0.25 m = d_c, Godunov scheme, solved in 142 s.
   - Both solves were later rerun and reproduced bit-identically.
2. **Computed the Prop. 1 geometry for each state.**
   - Each Guard's dominance region Ω_G = {p : |p − p_G| − d_c ≤ ρ|p − p_S|}: a Cartesian oval, which becomes the Apollonius disk when d_c = 0.
   - The **"arrives first"** certificate: a clear straight segment from the Striker to a port point outside every Ω_G.
3. **Compared the two** on 5000 (1v1) and 4000 (1 Striker vs 2 Guards) uniformly sampled initial states.
4. **Rolled out HJ-optimal play** with a one-step minimax lookahead on V on the T0 single integrator. We also rolled out a plain gradient-feedback policy for comparison.
5. **Transferred the same HJ policy to the MuJoCo quadrotors** (400 states per game, team CBF on), and compared outcomes with T0.

### Results

| | 1 S vs 1 G | 1 S vs 2 G |
|---|---|---|
| Pr[V ≤ 0] / Pr[arrives first] | 79.5 % / 77.7 % | 58.5 % / 62.1 % |
| **HJ value V > 0 on certified states (coarse-grid error)**: all / beyond 1 grid cell. The straight-line Striker wins these (next row but one) | **0.21 % / 0.18 %** | **7.3 % / 3.1 %** |
| Detour wins (in the BRT but not "arrives first"), share of BRT | 2.5 % | 1.6 % |
| Target outside Ω_G but the straight path blocked: share with V > 0 / Guard wins in T0 rollouts (n = 34 / 40 states) | 79 % / 38 % | 100 % / 43 % |
| T0 misclassification (outcome ≠ sign V): all / for \|V\| ≥ 0.2 | 4.3 % / 0.7 % | 7.1 % / 2.7 % |
| Straight-line test: Striker flies the certified segment at full speed vs HJ lookahead Guards, Striker wins (all losses are same-step ties at port entry) | 99.4 % (24 ties) | 99.5 % (12 ties) |
| Quad outcome = T0 outcome: all / for \|V\| ≥ 0.2 | 88 % / 93 % | 77 % / 79 % |

![F1 BRT slices](figs/F1_fig_brt_slices.png)

**Figure F1-a (`F1_fig_brt_slices`): BRT slices against the dominance geometry.**
- **Layout.** Each panel fixes the Guard(s), the blue dots, and colors every Striker start position.
  - Light green: "arrives first" per Prop. 1, and inside the HJ BRT.
  - Dark green: HJ-only "detour wins".
  - Black curve: the HJ BRT boundary V = 0.
  - Orange: "arrives first" but V > 0, i.e. Prop. 1 and HJ disagree.
  - The blue curves are Ω_G for one example Striker start (a Guard-win start, not drawn).
- **1v1 (top row).** The geometric set fills the BRT almost exactly: the green region sits right inside the black curve. The BRT adds only thin detour bands, where the Striker curves around the Guard instead of flying straight.
  - Behind the Guard, part of the port can lie outside Ω_G while every straight path crosses it. V > 0 on 79 % (one Guard) and 100 % (two Guards) of these starts, but the samples are small (n = 34 / 40) and the Guards win only 38 % / 43 % of them in T0 rollouts, so this is weak evidence either way.
- **1 Striker vs 2 Guards (bottom row).** The same picture holds. The orange band is the grid-resolution effect: Δx = d_c on the 6-D grid, so the BRT boundary sits about one cell inside the geometric boundary.

![F1 misclassification](figs/F1_fig_misclassification.png)

**Figure F1-b (`F1_fig_misclassification`): misclassification vs |V(x₀)|.**
- Plays HJ-optimal policies from each state and checks whether the winner matches sign V.
- **Blue (minimax lookahead).** Errors concentrate where |V| < 0.1: near-tied states, where any discretization decides the outcome. For |V| ≥ 0.2, the error is below 1 % (1v1) and 3 % (1 Striker vs 2 Guards).
- **Grey (naive gradient feedback).** 14–20 % error, because the value has kinks. A lookahead is needed to *play* the HJ value.

![F1 rollouts](figs/F1_fig_rollouts.png)

**Figure F1-c (`F1_fig_rollouts`): example HJ-optimal trajectories.**
- **1v1:**
  - A straight win (V₀ = −0.24).
  - A detour win (V₀ = −0.02): the Striker arcs around the Guard's dominance region.
  - A blocked case (V₀ = +0.34): the Guard shadows the Striker on an inner circle until T_max.
- **1 Striker vs 2 Guards:**
  - A straight win.
  - A detour win.
  - An interdiction (V₀ = +0.45): the two Guards coordinate a pincer.

**Videos (`videos/F1_*.mp4`, MuJoCo quadrotors, 0.5× speed):**
- `f1_1v1_straight`, `f1_1v1_detour`
- `f1_2v1_straight`, `f1_2v1_intercept`

Browser replay: `replay_1S_vs_1G_planar.html` and `replay_1S_vs_2G_planar.html`.

### Coalition vs pairwise assignment (abstract item (c), Eq. coalition)
**Question.** In 1 Striker vs 2 Guards, how many configurations can the Guards *certify* as wins? Two rules:
- **pairwise:** some single Guard can stop the Striker alone (V_1v1(p_S, p_Gi) > 0 for some i);
- **coalition:** singletons plus the pair (also counts V_2v1(p_S, p_G1, p_G2) > 0).

**Run** (`f1_hj/coalition_study.py`, 28 s):
- 200,000 uniformly sampled valid states.
- The 2-Guard value is the N = 41 Godunov grid.
- The 1-Guard value is evaluated two ways: a 1v1 grid solved at the same resolution and scheme (N = 41, Godunov, g = 5), so both rules share one discretization; and the fine N = 151 grid.

| | pairwise certifies | coalition certifies | gain | share of Guard wins that need the pair | inconsistent (single wins, pair "loses") |
|---|---|---|---|---|---|
| matched grids, all states | 32.6 % | **40.8 %** | +8.2 pts (×1.25) | **20.1 %** | 0 |
| matched grids, Striker ≥ 3.5 m from port center | 46.0 % | **57.9 %** | +11.9 pts | 20.5 % | 0 |
| fine 1v1 grid (N = 151) for singletons, all states | 34.6 % | 41.0 % | +6.3 pts | 15.5 % | 0.16 % |

**What it tells us.**
- Coalition assignment certifies about a quarter more configurations than pairwise matching. One in five (15–20 %) Guard-winning configurations is won *only* by the pair: neither Guard can stop the Striker alone.
- So pairwise decompositions in the style of Chen et al. undercount Guard wins exactly as Sec. III-B argues, and the gap is larger when the Striker starts far out.
- On matched grids the values are perfectly monotone: adding a Guard never turns a Guard win into a loss. The 0.16 % inconsistency with the fine 1v1 grid is resolution error.

### What F1 tells us
- **Prop. 1 is confirmed numerically.**
  - Straight-line test (`f1_hj/straight_line_test.py`): on every certified state, the Striker flies the certified segment at full speed against the HJ lookahead Guards. It wins 99.4 % (1v1, 3883 states) and 99.5 % (1 Striker vs 2 Guards, 2483 states). All 36 losses are ties in the 0.01 s step where the Striker enters the port, which the discrete-time rules give to the Guard.
  - The HJ value agrees with the certificate on 99.8 % (1v1) and 92.7 % (1 Striker vs 2 Guards) of certified states. The rest have V > 0, which is coarse-grid error, not a failure of Prop. 1: the straight-line Striker wins 180 of those 181 two-Guard states (the other is a port-entry tie). The 6-D grid has Δx = d_c, and the same 1v1 game solved at that resolution has 0.77 % instead of 0.21 %.
  - Earlier versions of this table reported "arrives first ⇒ Striker wins" from the HJ lookahead rollouts (100 % / 95.6 %). That measured the V-following Striker policy, which plays badly where the coarse V is wrong, not Prop. 1.
- **The geometric test is a nearly tight inner approximation of the HJ BRT.** The BRT adds only 1.6–2.5 % detour wins. A closed-form geometric check therefore reproduces an exponential-cost PDE solve: 125–142 s on a GPU for one or two Guards, and intractable beyond that. This justifies using the geometry, not HJ, at swarm scale (F2).
- **The HJ value predicts real outcomes.** Under HJ-optimal play the winner matches sign V except in near-ties.
- **Transfer to the quadrotor plant.**
  - 1v1: 88 %, and 93 % away from near-ties.
  - 1 Striker vs 2 Guards: 77 %. The 2-Guard gap is one-sided: 84 states flipped from Guard win (T0) to Striker win (quad), and only 7 the other way.
  - The diagnosis: the P0 value assumes instant velocity changes, but the quad's velocity loop has about 20 m/s² authority. Guard interceptions miss by tens of centimeters (median closest approach 0.39 m against d_c = 0.25 m), and altitude excursions of about 0.2 m make some planar contacts miss in 3-D.
  - The CBF is not the cause: agreement is 80 % with the CBF off.
  - **Next step:** a T1 (double-integrator) value, or a speed/acceleration margin in Ω_G.

### Caveats
- The 6-D grid is coarse (Δx = d_c), and detour regions in 1 Striker vs 2 Guards are below grid resolution.
- The guard-side scaling g_scale is sign-neutral in theory but not numerically. We calibrated it on 1v1 at N = 41: Godunov with g = 5 gives 2.1 % misclassification against the N = 151 reference (`tables/F1_table_f1_gridstudy.tex`).
- The 1 Striker vs 2 Guards lookahead needs a short horizon (τ = 0.05 s). Longer horizons miss Guard–Guard crossings.

---

## 2. F2: Approximate equilibrium for 3 Strikers vs 5 Guards (PSRO vs MAPPO)

### What we ran
The full 3-D game: 3 Strikers vs 5 Guards, M = 1 arrival wins, T_max = 15 s. The payoff is J = E[outcome] ∈ [−1, 1] from the Striker's side, so the Striker win rate is (J + 1)/2. The within-team CBF is in the loop during search, training and evaluation.

1. **Parameterized scripted policy families** (`f2_psro/policies.py`). Both are stochastic and built from the Sec. III game analysis:
   - **Strikers (13 parameters):** split or concentrated attack axes, feints, dominance-bubble skirting (the Prop. 1 test with a margin), stage/orbit probing, critical-Guard sweeps within the budget B_S, evasion, patience.
   - **Guards (12 parameters):** inner and outer layers, greedy coalition assignment (singletons plus pairs, Eq. coalition) with hysteresis, feasible and head-on-gated engagement, critical-Guard protection, leash, lead and anticipation.
   - Four hand-designed seeds per team: Strikers `direct_split`, `feint_split`, `bubble_skirt`, `sweeper`; Guards `layered`, `coalition`, `interceptor`, `goal_tender`.
2. **PSRO** (`f2_psro/psro.py`) on the fast T1 tier (`svg/kin.py`).
   - Each iteration estimates the cross-play matrix (512 matches per entry, common random numbers) and solves the zero-sum meta-game by LP (HiGHS) for the meta-Nash mixtures σ_S\*, σ_G\*.
   - It then trains one best response per team against the opponent's mixture and adds both to the populations.
   - **The best-response oracle is cross-entropy search (CEM) over the scripted parameters**, not MAPPO as the abstract describes: a CPU-scale stand-in (36 candidates × 256 matches × 10–12 iterations). From k = 7 on, the Guard oracle runs twice (warm start and random start) and keeps the better result, because its CEM had collapsed early.
   - 14 iterations (k = 0–13), populations 17 + 17, about 6 h on 18–36 CPU workers.
3. **Independent exploiters** (`f2_psro/final_eval.py`). A fresh CEM per team against the final σ\*, with new seeds and a larger budget (2 restarts × 14 iterations × 36 × 256 matches), re-evaluated on 2048 matches. This is the exploitability test the abstract asks for.
4. **MAPPO baselines** (`f2_psro/mappo.py`). A shared-parameter actor and a centralized critic per team, with the terminal ±1 reward plus potential-based shaping:
   - **Self-play**, 80 min on the GPU. It is league-lite: 50 % self-play, 25 % vs scripted Guards, 25 % vs scripted Strikers.
   - **MAPPO-G(BR)**, 45 min: Guards only, trained as a best response to the PSRO Striker population. It is warm-started by BC + 14 DAgger rounds from σ_G\*, then PPO with a BC regularizer.
5. **Validation on the MuJoCo quadrotor plant** (T2). 13 pairings × 200 matches, on the same initial states in both tiers. We counted win rates, exchanges, friendly fire, boundary exits, deadlocks and CBF interventions, plus the Sec. VII behavior metrics for σ\* vs σ\*.

### Results

| | value |
|---|---|
| PSRO game value (T1) | **J = +0.419** (Striker win 0.71) |
| σ_S\* (Strikers) | BR_S11 0.34, BR_S8 0.32, BR_S4 0.12, BR_S9 0.11, BR_S10 0.10 |
| σ_G\* (Guards) | BR_G12 0.51, BR_G8 0.34, BR_G7 0.12, BR_G6 0.03, BR_G5 0.01 |
| In-loop exploitability Expl_k | 0.76 → 0.12 (k = 2) → 0.85 (k = 7, stronger Guard oracle) → 0.24 → 0.03 → 0.11 → 0.17 → **0.06** (k = 13) |
| **Independent exploiters vs final σ\*** | J(β_S, σ_G\*) = +0.423 (Striker gains +0.004), J(σ_S\*, β_G) = +0.406 (Guard gains +0.013): **Expl = 0.017**, at the sampling error (≈ 0.02) |
| **MAPPO self-play** | J_self = +1.00; exploiters reach +1.00 / −0.11: **Expl = 1.11** |
| MAPPO-S vs σ_G\* / σ_S\* vs MAPPO-G | +0.18 / +1.00 |
| MAPPO-G(BR) vs σ_S\* | J = +0.75 (σ_G\* gives +0.42); a CEM Striker exploiter reaches +0.98 |
| T2 vs T1, σ_S\* vs σ_G\* (200 matches each) | Striker win **0.94 (quad) vs 0.76 (kin)**; exchanges per match 0.90 vs 1.69 |
| Safety, all 13 pairings × 200 quad matches | **0 friendly fire, 0 deadlocks**; boundary exits ≤ 0.01 per match for every scripted pairing; MAPPO self-play 0.68 per match; CBF intervention rate 0.5–0.7 |

**Behavior of σ_S\* vs σ_G\* on the quadrotors (200 matches), against the abstract's Sec. VII predictions:**

| prediction | measured | verdict |
|---|---|---|
| Guards defend in depth, do not chase | 83 % of interdictions head-on or crossing; Guards hold a layer about 1 m outside the port (mean distance 2.05 m from its center) | ✔ |
| Guards intercept in pairs | 18 % of interdictions with ≥ 2 Guards within 1 m | partial |
| Guards spend redundant units, protect critical ones | 84 % of lost Guards were redundant | ✔ |
| Strikers saturate / randomize axes | entry-axis entropy 0.77 (normalized) | ✔ |
| Strikers target critical Guards only, feint | sweeps start 2 % of interdictions; feints 2 % of Strikers | not in the equilibrium at this scale |

(`tables/F2_table_behavior.tex` also has the same metrics for MAPPO vs MAPPO; `tables/F2_table_validation.tex` has every pairing.)

![F2 exploitability](figs/F2_fig_exploitability.png)

**Figure F2-a (`F2_fig_exploitability`): PSRO convergence.**
- **Left.** Black: the in-loop estimate Expl_k. Red and blue: the Striker and Guard best-response gains that make it up.
  - The vertical dashed line is where the Guard oracle was strengthened. The k = 6–8 spike is mostly that stronger oracle finding Guard weaknesses the weak oracle had missed, not instability.
  - After the spike, Expl_k falls to 0.03–0.17 and ends at 0.06.
  - ★ is the final independent-exploiter test (0.017). The purple dotted line is MAPPO self-play under the same test (1.11).
- **Right.** The meta-game Striker win probability settles at about 0.71.

![F2 meta matrix](figs/F2_fig_meta_matrix.png)

**Figure F2-b (`F2_fig_meta_matrix`): the 17 × 17 cross-play matrix** (Striker win probability; red = Striker wins), with σ_G\* above and σ_S\* on the right.
- **Seed Strikers (top rows).** `feint_split`, `bubble_skirt` and `sweeper` lose to most learned Guards (Striker win 0.05–0.3 against BR_G1–G7). `direct_split` wins 0.5–0.6.
- **Learned Strikers.** BR_S6–S12 beat the seed Guards and the early learned Guards at 0.8–1.0.
- **The matrix is non-transitive.**
  - BR_G8 holds the late Strikers BR_S6–S7 to 0.55, but loses 0.84–0.88 to the simple `direct_split`, BR_S1 and BR_S2.
  - BR_G7 holds BR_S6 to 0.50, but loses 0.93 to BR_S8.
- **The equilibrium mixes.** σ_G\* combines BR_G12 (0.51, solid against the early Strikers) with BR_G8 and BR_G7 (0.34 and 0.12, which cover BR_S6–S7). No single policy is an equilibrium; that is what PSRO's mixture captures.

![F2 quad vs kin](figs/F2_fig_quad_vs_kin.png)

**Figure F2-c (`F2_fig_quad_vs_kin`): transfer from the T1 tier (grey) to the MuJoCo quadrotors (green).** Every pairing in which the Guards win by interception shifts toward the Strikers:
- σ\* vs σ\*: 0.76 → 0.94;
- `feint_split` vs σ_G\*: 0.40 → 0.87;
- `bubble_skirt` vs σ_G\*: 0.40 → 0.73.

Pairings where the Strikers already win do not move. This is the same one-sided gap F1 found: the Guards interdict about half as often on the quadrotors.

![F2 MAPPO training](figs/F2_fig_mappo_training.png)

**Figure F2-d (`F2_fig_mappo_training`): MAPPO training curves.**
- **Self-play (purple).** The Guards win early (Striker win about 0.03 at minutes 3–4). Then the Strikers find a fast dash that wins 100 % of self-play games, and the Guards never recover in 80 minutes.
- **MAPPO-G(BR) (orange).** It starts from the BC/DAgger imitation of σ_G\* (Striker win about 0.80) and stays at 0.82–0.90 under PPO with the BC regularizer. The dotted v1 without the regularizer drifted to 0.94; it is kept only as `mappo_gbr_v1`.

**Videos (`videos/F2_*.mp4`, MuJoCo quadrotors, 3-D) and replays (`replay_3S_vs_5G.html`):**
- `equilibrium_match`: σ_S\* vs σ_G\*;
- `split_attack`;
- `feint`;
- `coalition_interception`: a Guard win by pair interception;
- `critical_guard_sweep`.

### Sweep over ρ × N_G/N_S (abstract item (d))
**What we ran** (`f2_psro/sweep.py`, 9 min on 36 CPU workers).
- **Grid.** N_S = 3 and M = 1. The Guard speed is v_G ∈ {3.6, 4.2, 4.8, 5.0, 5.4} m/s with v_S = 6 m/s, so ρ ∈ {0.6, 0.7, 0.8, 0.83, 0.9}. The team size is N_G ∈ {3, 4, 5, 6}. That is 20 settings.
- **Matches per setting.** A 9 × 9 cross-play matrix on the T1 tier, 256 matches per entry with the same initial states for every entry:
  - Strikers: the 4 scripted seeds plus the 5 policies in the support of σ_S\*;
  - Guards: the 4 scripted seeds plus the 5 in the support of σ_G\*.
  
  We also played σ_S\* vs σ_G\* on the MuJoCo quadrotors, 100 matches per setting.
- **Reported quantities:**
  - (a) the value of the 4 × 4 scripted-seed game;
  - (b) the value of the 9 × 9 game, a restricted Nash over seeds plus equilibrium-support policies;
  - σ\* vs σ\* with its weights frozen, on both tiers.
- **Caveat.** The σ\* policies were trained only at ρ = 5/6 with 3 vs 5. Elsewhere they are fixed policies; PSRO was not rerun per setting.

![F2 sweep](figs/F2_fig_sweep.png)

**Figure F2-e (`F2_fig_sweep`): Striker win rate over ρ (x) and team size (y).** The black box is the setting PSRO was trained at. Every number is also in `tables/F2_table_sweep.tex`.
- **(a) Scripted seeds only.** 0.86 (ρ = 0.6, 3 vs 3) down to 0.49 (ρ = 0.9, 3 vs 6).
- **(b) Seeds + equilibrium support.** 0.98 down to 0.66, **monotone in both ρ and N_G**.
  - At the trained setting it gives 0.72, which matches the PSRO value (0.71): a sanity check.
  - The learned policies dominate the seeds everywhere. Guards put weight 0 on the seeds in every setting; Strikers put ≤ 0.11 on them (only at 3 vs 6).
- **(c) σ\* vs σ\* on the quadrotors.** 0.87–0.99 everywhere, with no clear trend. On T1 the same pairing ranges from 0.66 to 0.98.

**What it tells us.**
- **Speed and numbers trade off, as Eq. (asym) suggests.** Making the Guards faster by Δρ = 0.1 is worth one to two additional Guards. For example, ρ = 0.7 with 3 vs 3 (0.92) ≈ ρ = 0.6 with 3 vs 5 (0.91), and ρ = 0.8 with 3 vs 3 (0.87) = ρ = 0.7 with 3 vs 4 (0.87). The exchange rate falls as ρ grows.
- **With M = 1, the Strikers are favored in every setting tested** (≥ 0.66). Matches are decided on the first approach.
- **On the quadrotor plant, the intercept gap (Sections 1 and 2) swamps both parameters.** Neither more Guards nor faster Guards help much until intercepts are planned for the real dynamics.
- **Safety.** There were 0 boundary exits and 0 friendly fire in all 416,720 T1 matches. On the quadrotors, both stay ≤ 0.01 per match in every setting, with no deadlocks.

### What F2 tells us
- **PSRO with the safety layer in the loop reaches an approximate equilibrium at 3 vs 5.** The final mixtures are unexploitable by independent exploiters within the sampling error (0.017, about 0.02). The equilibrium Strikers are favored (J = +0.42) at ρ = 5/6 with M = 1.
- **Plain MAPPO self-play does not.** Under the same filter and a comparable compute budget, it collapses to one degenerate Striker policy that a scripted Guard counter turns into a net loss (Expl 1.11). Even trained directly against σ_S\*, MAPPO Guards do worse than σ_G\* (+0.75 vs +0.42). This is the non-transitivity argument for PSRO from Sec. V, measured.
- **The equilibrium behaves as Sec. VII predicts on the Guard side:** defense in depth, head-on interception, redundant units spent and critical ones kept. Pair interceptions are partial (18 %). Feints and critical-Guard sweeps are *not* part of the equilibrium at this scale: matches last 1–3 s and are decided on the first approach.
- **The safety layer works on the quadrotors:** 0 friendly fire and 0 deadlocks in 2,600 matches. Boundary exits needed an extra braking limit near walls and floor (see caveats).
- **Sim-to-quad gap.** T1-trained Guards are optimistic. Their intercepts miss more on the quadrotor plant, so the T2 equilibrium favors the Strikers more (0.94). The same issue appears in F1, and the same fix applies (a T1 value, or a speed margin).

### Caveats
- **Exploitability is family-restricted.** Every best response and exploiter searches only the scripted parameter families, so 0.017 is a lower bound relative to those families. MAPPO's 1.11 is measured by the same scripted exploiters, so it is also a lower bound.
- **The PSRO oracle is CEM, not MAPPO.** The abstract's pipeline trains best responses with MAPPO; this preliminary run used CEM over scripted parameters, with MAPPO only as a baseline.
- **The Guard oracle changed at k = 7.** This explains the spike in Expl_k. PSRO was also resumed twice from its saved state (worker-count change).
- **Boundary governor.** The core P0 velocity CBF lets a drone approach the floor or a wall faster than a maneuvering quadrotor can stop. F2 policies therefore pass commands through a local braking limit, v_toward ≤ √(2ad + (aτ)²) − aτ with a = 4 m/s² and τ = 0.2 s. It should move into `svg/cbf.py` so F1 and F3 use it too.
- **High CBF intervention rate (about 0.6).** Teammates converge on the port, so the teammate barrier is active most of the time.
- **Single setting.** Only ρ = 5/6, N_S = 3, N_G = 5, M = 1 was run; there is no sweep over ρ × N_G/N_S yet.

---

## 3. F3: Equilibrium-anchored exploitation of an unknown opponent (Props. 2–3)

### What we ran
The planar game again (1v1 and 1 Striker vs 2 Guards), with F1's HJ value V\* as the equilibrium value.

**The one-step matrix game.** Every 0.04 s, each drone picks one of 16 headings at full speed, or hover.
- The payoff of a joint action is Q\*(s, u_ours, u_opp) = V\*(next state). Collisions are checked continuously along the step.
- π\* is the equilibrium (GTO) mixed strategy of this matrix game.

**Two quantities, measured every step (Eqs. 10–11):**
- **Exposure η:** how much the opponent *could* gain against our current mixed policy.
- **Gift g:** how much the opponent actually *gave away* with the action it took.

The payoff then decomposes exactly:

  **J − v\* = Σ res + Σ g − Σ η + noise**

Here res is the Bellman residual from discretizing time and actions.

**Our policies:**
- π\* (GTO).
- **Greedy best response** to the opponent model q.
- **KL-anchored** π_λ ∝ π\* exp(Q q / λ), Prop. 2.
- **Gift-budgeted**, Prop. 3: λ_k is chosen each step so that the cumulative exposure stays ≤ ε₀ + the gifts received so far.

The opponent model q is a Bayesian posterior over a library of opponent types.

**Opponents:**
- **Biased types:** greedy, fixed-axis, pursuit, lagged-interpose.
- **HJ-optimal.**
- **Adaptive:** a best response to our current mixed policy, i.e. the worst case for exposure.

**Scale:** 1024 contested initial states (1v1) and 512 (1 Striker vs 2 Guards), crossed with every policy–opponent pair.

**Quadrotor demos:** five matches on the MuJoCo quadrotor plant.

### Results
- **Accounting identity.** It holds per match to 3.6·10⁻⁷ (1v1) and 2.5·10⁻⁶ (1 Striker vs 2 Guards).
- **Prop. 2.** Tested over every visited state × λ ∈ {0.003 … 1}: 216,060 pairs (1v1) and 151,536 pairs (1 Striker vs 2 Guards). There are **zero violations** of KL(π_λ‖π\*) ≤ Δ_q/λ, or of η(π_λ) ≤ Δ\*·√(Δ_q/2λ). The bounds are conservative: measured values reach at most 0.46–0.63 of the bound.
- **Prop. 3, against the worst-case adaptive opponent.** It never gives gifts, so the budget is ε₀ alone.

| our policy | ε₀ | 1v1 Guard: E[Ση] / E[J−v\*−Σres] | 1v1 Striker | 2 Guards | Striker vs 2 Guards |
|---|---|---|---|---|---|
| gift-budgeted | 0 | 0.000 / +0.000 | 0.000 / −0.001 | 0.000 / +0.000 | 0.000 / +0.001 |
| gift-budgeted | 0.03 | 0.003 / −0.003 | 0.013 / −0.013 | 0.007 / −0.007 | 0.009 / −0.010 |
| gift-budgeted | 0.1 | 0.003 / −0.004 | 0.021 / −0.021 | 0.012 / −0.013 | 0.019 / −0.017 |
| greedy BR to q | – | 0.018 / −0.018 | 0.050 / −0.050 | **0.119 / −0.119** | 0.046 / −0.046 |

  Every gift-budgeted run stays within its budget: the largest per-match violation is ≤ 2.4·10⁻⁷, which is float noise. Greedy BR loses exactly its exposure.

- **Exploitation gains against biased opponents** (ε₀ = 0 budget vs greedy BR). Gain = E[J] − E[J_π\*], in V\* units; the exposure realized against the same opponent is in parentheses.

| | 1v1 budget | 1v1 BR | 1 S vs 2 G budget | 1 S vs 2 G BR |
|---|---|---|---|---|
| Guard(s) vs fixed-axis Striker | +0.015 (0.030) | +0.043 (0.143) | +0.016 (0.021) | +0.040 (0.089) |
| Guard(s) vs greedy Striker | +0.002 (0.014) | +0.015 (0.087) | +0.005 (0.010) | +0.014 (0.042) |
| Striker vs lagged-interpose Guard(s) | +0.002 (0.001) | +0.039 (0.054) | +0.019 (0.004) | +0.061 (0.041) |

  Win rates for Guards vs fixed-axis Striker (π\* / budget / BR): 0.797 / 0.812 / 0.834 in 1v1, and 0.779 / 0.793 / 0.812 with two Guards. Striker vs interpose Guards: 0.973 / 0.992 / 0.998.

- **Belief.** The Bayesian posterior locks onto the true opponent type within 0.1–0.3 s, at 0.91–0.99. Model-based q recovers 80–100 % of the gain obtained with the true (oracle) opponent distribution.

![F3 Prop 2](figs/F3_f3_prop2_k2.png)

**Figure F3-a (`F3_f3_prop2_k{1,2}`): Prop. 2 check.**
- Each dot is one (state, λ) pair: the measured KL(π_λ‖π\*) and exposure, plotted against the Prop. 2 bound.
- Every point lies below the diagonal, so the bounds hold everywhere. The gap of 1–2 decades shows the bound is safe but loose.

![F3 frontier](figs/F3_f3_frontier_k2.png)

**Figure F3-b (`F3_f3_frontier_k{1,2}`): gain vs exposure.**
- **Top row (against the biased opponent).** The KL-anchored family (blue) and the gift-budgeted family (green) gain against the biased opponent while realizing far less exposure than greedy BR (red).
- **Bottom row (against the adaptive opponent).** The x-axis is the exposure that *the same policies* would suffer against the adaptive best-responder. The budgeted family stays at ≤ ε₀, while greedy BR is exposed by up to 0.12.
- This is the safe-exploitation trade-off.

![F3 bars](figs/F3_f3_bars_k2.png)

**Figure F3-c (`F3_f3_bars_k{1,2}`): payoff by opponent and policy.**
- Against biased opponents, every policy beats v\*. Most of the gain comes from *gifts* that even π\* collects, because the opponent plays badly.
- Against the adaptive opponent, greedy BR (red) drops well below π\*, while the budgeted policy (green) stays at the π\* level.
- The black dashes are E[Σ res]: the discretization term. It is negative on the Guard side and positive on the Striker side, because the discrete simultaneous-move game slightly favors the Striker relative to the continuous HJ value.

![F3 traces](figs/F3_f3_traces_k2.png)

**Figure F3-d (`F3_f3_traces_k{1,2}`): inside individual matches.**
- **Top row.** Cumulative gifts received (solid) vs cumulative exposure (dashed).
- **Middle row.** The λ_k the budget allows: small λ means aggressive exploitation, the top line means λ = ∞, i.e. π\*.
- **Bottom row.** The belief on the true opponent type.
- Against biased opponents, gifts accumulate and the policy exploits (λ small).
- Against the adaptive opponent there are no gifts, so λ jumps to ∞ whenever exploiting would expose us, and exposure stays at 0.

**Quadrotor demos** (`videos/F3_*.mp4`, `replay_1S_vs_1G_planar.html`, `replay_1S_vs_2G_planar.html`):
- `guard_budget_vs_fixed_axis_striker`: interdiction.
- `striker_budget_vs_lagged_interpose_guard`: arrival.
- `guard_gto_vs_hj_striker`: the Guard holds until time-out.
- `guards2_budget_vs_greedy_striker`: interdiction.
- `striker_budget_vs_pursuit_guards2`: arrival.

In all five, our side wins on the quadrotor plant.

### What F3 tells us
- The **gift/exposure decomposition is exact**, so safety can be audited online, step by step.
- **The KL anchor (Prop. 2) bounds how far we drift from π\*,** and the bound holds in every state tested.
- **The gift-budgeted schedule (Prop. 3) is safe exploitation.** Against a worst-case adaptive opponent, it never loses more than ε₀ relative to the equilibrium. Against biased opponents it still collects +0.015–0.019 (V\* units) beyond π\* at ε₀ = 0, and lifts the win rate by 1.4–1.9 points. Greedy best response gains about 2.5–3× more against a biased opponent, but loses exactly its exposure (up to 0.12) to an adaptive one.

### Caveats
- **Payoff units.** The payoff is the HJ margin in V\* units, not ±1. The Guard side is scaled ×16 in the 1v1 value and ×5 in the 1 Striker vs 2 Guards value, so magnitudes are not comparable across k.
- **Bellman residual.** The discrete game has a nonzero residual against the continuous HJ value: per step 0.0074 (1v1) and 0.019 (1 Striker vs 2 Guards). It shrinks with heading resolution (K = 32: 0.0047). Props. 2–3 are verified after separating it out.
- **The adaptive opponent is myopic** (a one-step best response). The biased opponents are deterministic types.

---

## 4. Overall takeaways for the abstract

1. **The game-theoretic structure (Sec. III) is numerically confirmed.**
   - The closed-form dominance-region certificate (Prop. 1) is a nearly tight inner approximation of the exact HJI winning region, for one and two Guards.
   - Union-of-bubbles blocking with two Guards is visible directly in the value slices.
   - **Coalitions matter:** coalition assignment certifies 40.8 % of 1-Striker-vs-2-Guard states as Guard wins vs 32.6 % for pairwise matching. One in five Guard wins needs the pair.
   - **Speed and numbers trade off:** in the ρ × N_G sweep, the Striker win rate falls monotonically in both, and Δρ = 0.1 is worth one to two Guards.
2. **Equilibrium learning with the safety layer in the loop works at 3 vs 5, and naive self-play does not.**
   - PSRO reaches exploitability at the noise floor against independent exploiters (0.017, family-restricted).
   - MAPPO self-play under the same filter is exploitable by 1.11.
   - The equilibrium shows the predicted Guard behavior (depth, head-on interception, redundant units spent).
3. **Safe exploitation (Props. 2–3) holds exactly as stated.**
   - The gift/exposure accounting is exact; the KL bound holds at every tested state; the gift budget keeps the worst-case loss at ≤ ε₀.
   - Budgeted exploitation still collects part of greedy BR's gain against biased opponents, while greedy BR is exposed by up to 0.12 to an adaptive one.
4. **Safety on the quadrotor plant.** There was no friendly fire and no deadlock in 2,600 MuJoCo quadrotor matches.
5. **The main open issue is the T0/T1 → T2 gap.**
   - In both F1 and F2, quadrotor Guards miss d_c-scale intercepts that the simplified models count as interdictions. Outcomes shift one-sidedly toward the Strikers (F1: 84 vs 7 flips; F2: Striker win 0.76 → 0.94).
   - Next steps: a T1 (double-integrator) HJI value or a speed/acceleration margin in Ω_G; PSRO best responses trained on the T2 plant or with domain randomization; and moving the braking limit into the shared CBF.

**Not done yet:**
- PSRO re-run at each (ρ, N_G) setting; the sweep reuses the 3 vs 5 policies.
- MAPPO as the PSRO oracle.
- The robust GCBF and the inter-team constraint (Sec. IV); here only the teammate/boundary CBF exists.
