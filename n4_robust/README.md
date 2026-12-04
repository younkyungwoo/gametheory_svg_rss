# N4: Robust opponent constraints (Eq. robust) and the cost of yielding

This folder implements the missing piece of the safety layer, the **robust constraint on non-engaged opponent
edges** from the abstract's Sec. "Safety Layer for Adversarial Swarms" (the table of collision types, Eq. `eq:robust`,
and the engagement mask ε_ij). It then measures what that constraint buys and what it costs at 3 Strikers vs 5 Guards.
Before this, `svg/cbf.py::team_filter` enforced only teammates, walls and the speed limit; nothing constrained
motion relative to the other team.

- **`svg/robust_cbf.py`** (new) holds the robust constraints in a T0 and a T1 form, the engagement masks,
  `RobustFilter` (a `filter_fn` for `svg.runner.run_match`) and an offline emptiness test. The constraints enter
  `team_filter(..., extra=(A, b))`, so they are solved in the same Dykstra QP as the within-team filter. Default
  behaviour of every existing script is unchanged.
- **`n4_robust/`** holds the three studies (feasibility, trade-off, exploitability), figures, videos and this write-up.

All runs: 2026-12-04, at most 8 CPU workers, about 1.5 h wall-clock in total.

---

## 0. The constraint (`svg/robust_cbf.py`)

Eq. `eq:robust` says that for a control-affine opponent x_k' = f + g d_k with ‖d_k‖ ≤ d̄, the worst case of the
opponent's term in ḣ is ∇h·f − d̄‖gᵀ∇hᵀ‖. The robust condition therefore stays linear in our own command, with a
constant offset. We instantiate it twice. In both, κ ∈ [0, 1] scales the capability set D, as in trust-based CBFs.

| | opponent model, D | barrier h_ik | robust condition (halfspace in own velocity command u_i) |
|---|---|---|---|
| **T0** | single integrator, ‖ṗ_k‖ ≤ κ·v_opp | ‖p_i − p_k‖ − D | n·u_i ≥ κ v_opp − α₀ h |
| **T1** | double integrator with *measured* v_k, ‖p̈_k‖ ≤ κ·a_opp; own a_i = k_v(u_i − v_i) | s + √(2ā(ρ − D)), with s = n·(v_i − v_k) and ā = max(0.9 a_own − κ a_opp, 1) | k_v n·u_i ≥ k_v n·v_i + κ a_opp − (‖w‖² − s²)/ρ − ā s/√(2ā(ρ−D)) − α₁ h |

- **T1 barrier.** The T1 form is the braking-distance barrier of Wang, Ames and Egerstedt (2017). The closing speed must
  be one we can cancel before reaching D, while the opponent pushes at κ·a_opp. Here g = [0; I] and ∇_{v_k}h = −n,
  so the worst case of the opponent's term is exactly −κ a_opp: this is Eq. robust with d̄ = κ a_opp.
- **κ = 0.** In T0 the opponents become static obstacles. In T1 they are assumed to keep their current velocity, which
  makes the barrier velocity-obstacle-like but not robust.
- **Parameters.**
  - D = 0.6 m: d_c = 0.25 m plus one 50 Hz control step at the maximum closing speed of 11 m/s.
  - α₀ = α₁ = 4 s⁻¹.
  - k_v = 5.5 on KinSim and 6.0 on the quadrotor (the gain of each velocity loop).
  - a_own = a_opp = 20 m/s², v_S = 6 m/s, v_G = 5 m/s.
  - The 0.9 factor in ā keeps a 10 % acceleration margin.
- **Engagement mask.** Engaged edges (ε_ik = 1) carry no constraint. There are two modes:
  - **`assign`** (default): a Guard's edge to the Striker it is assigned to by the coalition assignment of the
    F2 Guard family (`policies.py: prev`) is engaged. This is the strategic layer's decision.
  - **`ram`** (ablation): only terminal guidance counts (`engaged`).
  For Strikers, an edge is engaged while the Striker is sweeping (ramming) that Guard. The flags are read from the
  policy objects; `f2_psro/policies.py` is not modified.
- **Walls keep priority over opponents.** Walls are pure losses in the table of collision types. Each robust
  right-hand side is clipped to what a single constraint can reach inside the admissible command set: the speed ball,
  a wall box, and for T1 the acceleration limit. The wall box is the P0 wall-CBF bounds of `team_filter` intersected
  with the momentum-aware braking governor that every F2 policy already applies. After the QP, agents with a binding
  robust constraint are clipped to the wall box.
- **Infeasibility is counted, not hidden.** We record two rates:
  - "single edge unreachable": the constraint had to be clipped;
  - "robust constraint violated after QP": the filtered command still violates a robust constraint by more than
    0.05 m/s, for example when several opponents conflict, or a wall and an opponent conflict.

  Without the wall priority, the first prototype pushed fleeing drones out of the arena: 0.45 to 2.75 boundary exits
  per match. With it, there are no boundary exits.

---

## 1. When can robust safety exist? (`feasibility.py`)

### What we ran
- **(a) The h = 0 slice, one opponent, open space.** 4000 states per setting, placed exactly on the boundary of
  the safe set, with velocities drawn at random. There we tested whether the robust set {u : constraint, ‖u‖ ≤ v
  [, ‖u − v_i‖ ≤ a/k_v]} is empty. Robust invariance of {h ≥ 0} is decided on this slice.
- **(b) 3 vs 5 states from σ\* vs σ\* KinSim play.** About 84k Guard and 36k Striker agent-states. Every opponent
  edge was constrained (worst case, no engagement mask), with and without the walls.
- **(c, d) Closed loop.** One filtered agent faced 1 or several pursuers whose capability lies exactly in D:
  - T0: single integrators at κ·v_opp;
  - T1: top speed v_opp and acceleration κ·a_opp, with intercept guidance.

  Each setting was 200 runs of 10 s, in three variants:
  - `open`: a 200 m cube, zero nominal command (the filter alone must keep the agent safe);
  - `dodge`: open space, with a lateral sidestep at full speed as the nominal command;
  - `arena`: the 10×10×5 m arena, with a station-keeping nominal (hold the start point, as a Guard holding its post).
- **Exactness check.** The Dykstra emptiness test agrees with an SLSQP max-slack solve on 99.3–100 % of 1800 checked
  states.

### Results

![feasibility](out/fig_feasibility.png)

**Figure `fig_feasibility`.**
- **Panels.**
  - (a) Fraction of h = 0 boundary states with an empty robust set.
  - (b) Fraction of 3 vs 5 on-policy agent-states with an empty robust set (walls included).
  - (c, d) Fraction of closed-loop runs in which the filtered agent is lost within 10 s against one pursuer whose
    capability lies exactly in D.
- **Encoding.** Blue = Guard, orange = Striker, solid = T0, dashed = T1. In (c), green = Guard with a lateral-dodge
  nominal; a Striker is never caught in (c), with either nominal. The dotted line marks κ = v_G/v_S = 5/6.

| closed loop, lost within 10 s (κ = 0.25 / 0.5 / 0.75 / 0.8 / 0.85 / 1) | T0 | T1 |
|---|---|---|
| Guard vs 1 Striker, open, zero nominal | 0 / 0 / 0 / 0 / **1.00** / 1.00 | 1.00 at every κ ≥ 0.25 |
| Guard vs 3 Strikers, open, zero nominal | 0 / 0 / 0 / 0 / 1.00 / 1.00 | 0.70 / 1.00 / … |
| Guard vs 1 Striker, open, lateral-dodge nominal | 0 / 0 / 0 / 0 / 0 / 1.00 (0.90: 1.00) | 0.01 / 0.01 / **0.99** (0.70: 0.65) / … |
| Striker vs 1 Guard, open (either nominal) | 0 at every κ | 0 at every κ |
| Striker vs 5 Guards, open, zero nominal | 0.03 / 0.12 / 0.15 / 0.17 / 0.17 / 0.18 | 0.03–0.05 |
| Guard vs 1 Striker, arena, station-keeping | 0.41 / 0.93 / 1.00 / … | 0.98 / 1.00 / … |
| Striker vs 1 Guard, arena, station-keeping | 0.34 / 0.78 / 0.99 / 1.00 / … | 0.74 / 0.98 / 1.00 / … |

| pointwise: robust set empty, κ = 0.5 / 0.75 / 1 | Guard T0 | Guard T1 | Striker T0 | Striker T1 |
|---|---|---|---|---|
| one opponent, on h = 0 | 0 / 0 / **1.00** (from κ = 0.85) | 0.005 / 0.013 / 0.15 | 0 / 0 / 0 | 0 / 0.001 / 0.11 |
| 3 vs 5 σ\* states, walls | 0.003 / 0.034 / 0.156 | 0.080 / 0.176 / 0.373 | 0.015 / 0.041 / 0.101 | 0.126 / 0.231 / 0.443 |

### What it tells us
- **The claim holds under T0, with a sharp threshold at κ\* = v_G/v_S = ρ.** For a Guard against a committed Striker
  in open space, the robust set on the boundary is empty for every κ ≥ 0.85 (100 % of h = 0 states) and nonempty for
  every κ ≤ 0.80 (0 %). Closed loop agrees exactly: a pursuer inside D catches the robust Guard in 100 % of runs for
  κ ≥ 0.85, and in 0 % for κ ≤ 0.8, also with 3 pursuers. So D need not shrink to zero; the Guard's robust set
  exists exactly while κ·v_S < v_G. The faster Striker always has a robust set against one Guard. Five surrounding
  Guards catch it in 3–18 % of runs, which is the "surrounded" case the abstract names.
- **Under T1 the picture is different, and the paper should say so.** With D bounding the opponent's *acceleration*,
  the boundary slice is rarely empty (≤ 15 %), yet the closed loop is worse than T0:
  - a pursuer catches the minimally-invasive Guard (zero nominal, which flees radially) for every κ ≥ 0.25;
  - the reason is that the acceleration bound in D does not cap the pursuer's top speed, which stays 6 > 5 m/s;
    the control-affine model of Eq. robust cannot see that speed cap.
  - A Guard whose nominal is a lateral sidestep survives for κ ≤ 0.6 (≤ 1.5 % lost) and is caught for κ ≥ 0.75
    (≥ 97 %).

  So under T1, robust safety for the slower agent comes from *agility* (the less agile pursuer overshoots), not from
  speed. It exists only if the nominal, or a non-myopic barrier, exploits that agility; a pointwise CBF does not.
- **Walls remove robust invariance for both teams.** In the arena with a station-keeping nominal, the filtered agent
  backs away radially until it is pinned against a wall, and is then caught. This holds even for a Striker against one
  Guard at κ = 0.5: 78 % lost in T0 and 98 % in T1. The per-edge set {h_ik ≥ 0} ∩ walls is not control-invariant. A
  robust certificate in a bounded arena must reason jointly about walls and opponents (a backup or HJ set). This is
  the "pinned against a boundary" mechanism of the abstract, measured.
- **In real 3 vs 5 states**, the full robust set (all opponent edges, no engagement mask) is empty in 15.6 % (T0) and
  37 % (T1) of Guard states at κ = 1. It is empty in 10 % / 44 % of Striker states, where several Guards conflict.
  At κ = 0.5 these fall to 0.3 % / 8 % (Guards) and 1.5 % / 13 % (Strikers).

---

## 2. Trade-off: adversarial strength vs safety vs task success (`tradeoff.py`)

### What we ran
- **Setting.** 3 vs 5 on KinSim T1. Each configuration is 512 matches, with the same initial states for every
  configuration (common random numbers).
- **Configurations.**
  - **Guards filtered.** σ_G\* with robust constraints on its non-engaged Striker edges, against (i) σ_S\* and
    (ii) the *rammer* Striker. The rammer uses B_S = 2 rammers that deliberately ram Guards whose edge to them is
    not engaged; it reads the Guards' flags (omniscient worst case), and its third Striker plays σ_S\*.
  - **Strikers filtered.** σ_S\* with constraints on its non-engaged Guard edges, against (i) σ_G\* and (ii) an
    *aggressive* Guard: the main σ_G\* member set to engage any assigned Striker within 4 m from any aspect, with no
    critical-Guard protection.
  - Each setting runs T0 and T1 at κ ∈ {0, .25, .5, .75, 1}, plus the unfiltered baseline (team filter only). The
    engagement masks are recorded in every run, so "unintended" is defined even without the filter.
- **Validation.** 18 settings were re-run on the MuJoCo quadrotors, 100 matches each.
- **Metrics.**
  - Striker win rate.
  - Own unintended losses: collisions on edges that were not engaged in the last 0.1 s, from the filtered team's
    point of view.
  - Boundary exits and friendly fire: 0 to 0.008 per match in every configuration.
  - Deadlocks (`run_match` definition).
  - The two infeasibility rates of §0, per agent-step of the filtered team.

### Results (KinSim, 512 matches each; Striker-win standard error ≤ 0.021)

**Guards filtered** (Guard win = 1 − Striker win)

| filter | vs σ_S\*: Striker win | own unintended / match | vs rammers: Striker win | own unintended / match | P(≥ 1 unintended) | violated after QP |
|---|---|---|---|---|---|---|
| off | 0.662 | 0.023 | 0.551 | **0.338** | 0.305 | 0 |
| T0, κ = 0 | 0.662 | 0.021 | 0.551 | 0.318 | 0.285 | 0 |
| T0, κ = 0.5 | 0.688 | 0.008 | 0.598 | 0.217 | 0.197 | 0.004 |
| T0, κ = 0.75 | 0.738 | 0.002 | 0.674 | 0.111 | 0.105 | 0.012 |
| T0, κ = 1 | 0.811 | 0.002 | 0.730 | 0.072 | 0.064 | 0.026 |
| T1, κ = 0 | 0.693 | 0.008 | 0.637 | **0.107** | 0.102 | 0.003 |
| T1, κ = 0.25 | 0.748 | 0.014 | 0.680 | 0.086 | 0.080 | 0.004 |
| T1, κ = 0.5 | 0.930 | 0.006 | 0.818 | 0.080 | 0.074 | 0.010 |
| T1, κ = 0.75 | 0.994 | 0.000 | 0.922 | 0.039 | 0.037 | 0.078 |
| T1, κ = 1 | **1.000** | 0.000 | **0.959** | **0.014** | 0.012 | 0.260 |
| T1, κ = 0.5, mask = terminal guidance only | 0.990 | 0.000 | 0.936 | 0.043 | 0.039 | 0.027 |
| T1, κ = 1, mask = terminal guidance only | 1.000 | 0.000 | 0.988 | 0.016 | 0.016 | 0.505 |

**Strikers filtered**

| filter | vs σ_G\*: Striker win | own unintended / match | deadlocks / match | vs aggressive G: Striker win | own unintended / match | violated after QP |
|---|---|---|---|---|---|---|
| off | 0.662 | 1.580 | 0 | 0.777 | 1.670 | 0 |
| T0, κ = 0.25 | 0.615 | 0.943 | 0.56 | 0.891 | 1.264 | 0.074 |
| T0, κ = 0.5 | 0.447 | 0.393 | 1.33 | 0.939 | 1.111 | 0.213 |
| T0, κ = 1 | 0.002 | 0.039 | 3.13 | 0.736 | 1.088 | 0.622 |
| T1, κ = 0 | **0.986** | **0.098** | 0 | **0.988** | 0.227 | 0.221 |
| T1, κ = 0.25 | 0.879 | 0.023 | 0 | 0.980 | 0.268 | 0.317 |
| T1, κ = 0.5 | 0.197 | 0.264 | 1.45 | 0.691 | 1.279 | 0.546 |
| T1, κ = 0.75 | 0.000 | 0.018 | 3.96 | 0.000 | **2.896** | 0.835 |
| T1, κ = 1 | 0.000 | 0.008 | 3.40 | 0.000 | 2.889 | 0.796 |

The full tables, with every κ, P(≥ 1 unintended), losses, the clipping rate and match length, are in
`out/tradeoff_log.txt` and `out/tradeoff.json`; `out/table_tradeoff.tex` is the paper version.

![tradeoff](out/fig_tradeoff.png)

**Figure `fig_tradeoff`.**
- **Layout.** Top row: Guards filtered. Bottom row: Strikers filtered. Columns: own unintended losses per match,
  Striker win rate, and the rate at which a robust constraint is still violated after the QP.
- **Encoding.** Blue = against the equilibrium opponent, orange = against the adversary; solid = T0, dashed = T1;
  ★ = no robust filter.

![pareto](out/fig_pareto.png)

**Figure `fig_pareto`.**
- **Axes.** Own unintended losses (x) against own win rate (y), one curve per (opponent, form) as κ runs from 0 to 1.
- **Reading.** Up-and-left is better.
  - Guards: no setting lies up-and-left of the unfiltered ★. Every reduction in unintended losses costs win rate.
  - Strikers: the non-robust T1 filter (κ ≤ 0.25) lies up-and-left of ★, both safer and winning more. Every robust
    setting (κ ≥ 0.5) falls to the bottom.

**Quadrotor validation** (MuJoCo, 100 matches per setting; kin values for comparison):

| setting | Striker win kin → quad | own unintended kin → quad | quad deadlocks |
|---|---|---|---|
| Guards, vs σ_S\*, off | 0.66 → 0.93 | 0.023 → 0.060 | 0 |
| Guards, vs σ_S\*, T1 κ = 0.5 | 0.93 → 1.00 | 0.006 → 0.030 | 0 |
| Guards, vs σ_S\*, T1 κ = 1 | 1.00 → 1.00 | 0 → 0 | 0 |
| Guards, vs σ_S\*, T0 κ = 1 | 0.81 → 0.95 | 0.002 → 0.040 | 0 |
| Guards, vs rammers, off | 0.55 → 0.76 | 0.338 → 0.170 | 0 |
| Guards, vs rammers, T1 κ = 0 | 0.64 → 0.77 | 0.107 → 0.100 | 0 |
| Guards, vs rammers, T0 κ = 0.5 | 0.60 → 0.79 | 0.217 → 0.160 | 0 |
| Guards, vs rammers, T1 κ = 0.5 | 0.82 → 0.82 | 0.080 → 0.050 | 0 |
| Guards, vs rammers, T0 κ = 1 | 0.73 → 0.83 | 0.072 → 0.040 | 0 |
| Guards, vs rammers, T1 κ = 1 | 0.96 → 0.94 | 0.014 → 0.000 | 0 |
| Strikers, vs σ_G\*, off | 0.66 → 0.93 | 1.58 → 0.63 | 0 |
| Strikers, vs σ_G\*, T1 κ = 0 | 0.99 → 0.95 | 0.098 → 0.40 | 0 |
| Strikers, vs σ_G\*, T1 κ = 0.5 | 0.20 → 0.41 | 0.264 → 0.18 | 1.26 |
| Strikers, vs σ_G\*, T1 κ = 1 | 0.00 → 0.00 | 0.008 → 0 | 3.65 |
| Strikers, vs aggr. G, off | 0.78 → 0.90 | 1.67 → 1.21 | 0 |
| Strikers, vs aggr. G, T1 κ = 0 | 0.99 → 0.96 | 0.227 → 0.51 | 0 |
| Strikers, vs aggr. G, T1 κ = 0.5 | 0.69 → 0.80 | 1.28 → 0.98 | 0 |
| Strikers, vs aggr. G, T1 κ = 1 | 0.00 → 0.00 | 2.89 → 2.88 | 0.32 |

### What it tells us
- **Robust yielding buys Guard safety with Guard wins, at an exchange rate that is bad everywhere.**
  - Against the rammer adversary, the T1 filter at κ = 1 removes 96 % of the Guards' unintended losses (0.338 →
    0.014 per match). The Guards then lose the game: Striker win 0.55 → 0.96. T0 at κ = 1 removes 79 % (→ 0.072)
    for Striker win 0.55 → 0.73.
  - Against σ_S\*, which essentially never rams (0.023 unintended per match), the filter has almost nothing to
    protect against, but still raises the Striker win from 0.66 to 0.93 (T1, κ = 0.5) and to 1.00 (κ = 1).
  - The quadrotors reproduce the direction and size of every effect (κ = 1 T1: unintended 0.17 → 0, Striker win
    0.76 → 0.94).
- **Where the cost comes from.** Guards yield to non-assigned Strikers. A Striker that crosses a Guard's zone pushes
  it aside, and an interposing Guard backs off before the strategic layer engages it.
  - The T1 barrier's reach is the braking distance c²/(2ā), which grows with the closing speed c and with κ. At a
    closing speed of 8 m/s it is 1.8 m at κ = 0 and 4 m at κ = 0.5; at κ ≥ 0.85 (ā = 1 m/s²) it spans the arena. The
    T0 barrier forces a retreat only within D + κ v_opp/α of an opponent (2.1 m at κ = 1). This is why T1 costs far
    more than T0 at the same κ.
  - The ablation shows the engagement flag has to come from the strategic assignment: with terminal-guidance-only
    flags the Guards cannot close on their own Striker (Striker win 0.99 at κ = 0.5).
- **The efficient point is non-robust T1 (κ = 0).** Treating opponents as constant-velocity movers already removes
  68 % of the rammer-induced losses (0.338 → 0.107). It costs only +0.09 Striker win (0.55 → 0.64), and +0.03
  against σ_S\*. Each further step of 0.25 in κ removes only 0.006–0.04 losses per match, and costs 4–14 points of win rate.
- **Yielding Strikers are worse off than unfiltered ones.** With κ ≥ 0.75 (T1) or κ ≥ 0.5 (T0), filtered Strikers
  stop at the Guard screen in front of the port: 1.3–4 deadlocks per match, Striker win → 0. Against aggressive
  Guards they lose all three drones (2.9 per match, against 1.67 unfiltered): they back into walls (walls have
  priority) and are rammed there. This is the "pinned against a boundary" failure of §1 in the full game. Robust
  yielding is unsafe as well as losing.
- **Side finding: a non-robust dodge layer is a strong Striker strategy outside the PSRO families.** σ_S\* plus the
  T1 κ = 0 filter (avoid Guards assumed to keep their velocity) beats σ_G\* 0.986 (J +0.97, against +0.32) and the
  aggressive Guards 0.988. The quadrotor effect is smaller (0.93 → 0.95, unintended 0.63 → 0.40), because the quad
  Guards are already weak interceptors (F2 caveat). The F2 exploitability of 0.017 is family-restricted, and an
  avoidance layer is one of the things the families lack.

---

## 3. Is a yielding filter exploitable? (`exploit.py`)

<!-- EXPLOIT -->

---

## 4. Videos (`out/videos/`, MuJoCo quadrotors, 0.5× speed)

<!-- VIDEOS -->

---

## What N4 tells us (for the abstract)

<!-- SUMMARY -->

## Caveats

- **The adversaries are scripted.** The rammer reads the Guards' engagement flags, a deliberately omniscient worst
  case, but it is not optimized against the filter. The CEM exploiter of §3 searches the 13-parameter F2 Striker
  family, which has no "push a yielding Guard aside" behaviour beyond its dash and sweep modes. All exploitability
  numbers are therefore lower bounds.
- **The engagement flags come from the scripted Guard assignment.** The semantics of the mask matter a lot (see the
  `ram` ablation). A learned L1 layer could set ε earlier or later and land elsewhere on the trade-off curve.
- **The T1 form is a velocity-level approximation of an acceleration condition.**
  - Own acceleration is modelled as k_v(u − v). The acceleration limit enters only through the per-constraint
    clipping, not as a joint constraint of the QP. When the plant saturates, the realized acceleration can fall short
    of the one the barrier asked for.
  - The opponent's speed cap is not modelled, which is conservative.
  - On the quadrotor, vertical acceleration is limited to −8…+15 m/s², while the barrier assumes 20 m/s² in every
    direction.
- **Discrete time.** Commands run at 50 Hz and there is no discrete-time CBF guarantee. D = 0.6 m covers one step at
  11 m/s closing speed.
- **Closed-loop tests use simple pursuers and nominals.** Pursuers use intercept guidance, and evaders use zero,
  lateral-dodge or station-keeping nominals. An optimal pursuer would raise the loss rates; a smarter (non-myopic)
  evader would lower them in the arena. The open-space T0 thresholds match the theory exactly, but the arena and T1
  numbers describe *this filter with these nominals*, not the viability kernel of the game.
- **The pointwise 3 vs 5 states come from unfiltered σ\* play**, with every opponent edge constrained. These are not
  necessarily states the filtered team would visit.
- **Sample sizes.** KinSim uses 512 matches per configuration (SE ≤ 0.021 on the win rate). The quadrotors use 100
  per setting (SE ≈ 0.05).
- **Sim-to-quad gap.** As in F2, the quad baseline is already Striker-favoured (0.93 against 0.66 on kin), which
  compresses the effects there.
- **What counts as unintended.** A collision is unintended if the edge was not engaged at any of the last 5 control
  steps (0.1 s).

## Files and rerun

| file | content |
|---|---|
| `../svg/robust_cbf.py` | T0/T1 robust constraints, engagement masks, `RobustFilter` (`filter_fn`), wall priority, `robust_set_empty` |
| `common.py` | event-recording KinSim, `RamStriker`, `ram_guard_spec`, `run_task` (kin or quad batch → per-env metrics incl. unintended losses) |
| `feasibility.py` | §1: pointwise emptiness (h = 0 slice, on-policy 3 vs 5) + SLSQP check; closed-loop chase (`open`, `dodge`, `arena`) |
| `tradeoff.py` | §2: κ sweep (KinSim, 512 matches per config) + quadrotor validation |
| `exploit.py` | §3: CEM Striker exploiter against unfiltered and robust-filtered σ_G\*, with cross-evaluations |
| `videos.py` | §4: quadrotor episodes (`.npz`, `.mp4`, `n4_replay.html`) |
| `figs.py` | `fig_feasibility`, `fig_tradeoff`, `fig_pareto`, `fig_exploit` (PDF + PNG), `table_tradeoff.tex`, `table_quad.tex` |
| `run_all.sh` | the whole pipeline in order |
| `out/*.json`, `out/*_log.txt` | raw results and logs (`feasibility.json`, `tradeoff.json`, `exploit.json`) |

```bash
cd ~/svg_sim && source .venv/bin/activate && export PYTHONPATH=$PWD MUJOCO_GL=egl
nohup n4_robust/run_all.sh > n4_robust/out/run_all_stdout.txt 2>&1 &      # everything, ~1.5 h on 8 workers
# or step by step:
python -m n4_robust.feasibility --workers 8 --E 200 --envs open,arena     # 8 min
python -m n4_robust.feasibility --workers 8 --skip_a --envs dodge         # 1 min
python -m n4_robust.tradeoff --workers 8 --E 512 --n_quad 100             # 6 min kin + 4 min quad
python -m n4_robust.exploit --workers 8 --form t1 --kappas base,0.25,0.5  # ~40 min
python -m n4_robust.exploit --workers 8 --form t0 --kappas 1.0            # ~13 min
python -m n4_robust.videos && python -m n4_robust.figs
```
Use in other code:
```python
from svg.robust_cbf import RobustFilter, guard_family_assignment, striker_family_engagement
filt = RobustFilter(cfg, team="G", form="t1", kappa=0.5,
                    eng_G=guard_family_assignment(pol_g, cfg.n_s), eng_S=striker_family_engagement(pol_s, cfg.n_g))
res = run_match(sim, pol_s, pol_g, cfg, p0, filter_fn=filt)     # filt.diag holds the infeasibility counters
```
