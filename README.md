# Strike vs Guard — MuJoCo simulation for the RSS 2027 extended abstract

Preliminary-results code for *Safe, Game-Theoretic Swarm Confrontation under 1-for-1 Attrition*.

```
source ~/svg_sim/.venv/bin/activate
```

## Setup on a new machine

```
git clone <this repo> svg_sim && cd svg_sim
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```
Tested on Ubuntu 24.04, NVIDIA RTX PRO 5000 Blackwell (48 GB), CUDA 12 wheels for JAX and PyTorch.
Offscreen rendering needs `MUJOCO_GL=egl`; the interactive viewer needs a display (`DISPLAY=:0` on the VNC server).

**Not in git (too large):** the HJ value grids in `f1_hj/out/` (`V_1v1.npz` 1.3 GB,
`V_2v1.npy` 19 GB, `V_2v1_fp16.npy` 9.5 GB). They are not stored anywhere else; regenerate them with the
solver commands in `f1_hj/README.md` (≈2 min for 1v1, ≈3 min and ~29 GB GPU memory for 2v1). Regeneration was
tested on 2026-12-04 and reproduced both grids bit-identically. F3 needs them to rerun. Checksums of the originals
are in the Google Drive folder `gametheory_svg_rss_large_files` in My Drive
(https://drive.google.com/drive/folders/1e87vmKsK4a7WIDt3vnt_LiQNJQl9GEIk).
`preliminary_results/` is the collected bundle (figures, tables, videos, trajectories, HTML replays, and the full results write-up);
rebuild it with `python make_paper.py` after rerunning any formulation.

## Match rules (svg/config.py → `GameConfig`)

| | |
|---|---|
| Arena | 10 × 10 × 5 m (x, y ∈ [−5, 5], z ∈ [0, 5]) |
| Port (target) | sphere, radius 1 m, at (0, 0, 2.5) |
| Speeds | Striker v_S = 6 m/s, Guard v_G = 5 m/s (ρ = 5/6, Striker 1.2× faster) |
| Drones | radius 0.15 m; interdiction distance d_c = 0.25 m (center-to-center) |
| Interdiction | any two drones within d_c are both removed, within or between teams |
| Boundary | leaving the arena or touching the floor removes the drone |
| Win | Strikers win with ≥ M = 1 arrival before T_max = 15 s |
| Safety layer | CBF between teammates + walls only; no CBF between teams (strategy only) |
| Sensing | all positions known (motion capture) |

## Layers

```
strategy policy (50 Hz, P0 single-integrator model) -> velocity command
  -> within-team CBF-QP (svg/cbf.py)
  -> quadrotor cascaded controller (500 Hz): velocity -> thrust vector -> SO(3) attitude -> 4 motors (svg/quad.py)
  -> MuJoCo 6-DoF rigid-body quadrotors (svg/model.py)
  -> referee: interdiction / boundary / arrival every physics step (svg/referee.py)
```
`svg/kin.py` is the fast batched point-mass tier used for search/training (same API); every
headline number is re-validated on the MuJoCo quadrotor plant.

## Layout

| path | content |
|---|---|
| `svg/` | shared core: config, MuJoCo model, quadrotor controller, kinematic sim, CBF, referee, runner, rendering, viewer |
| `f1_hj/` | Formulation 1: HJ reach-avoid values (1v1 4-D, 1 Striker vs 2 Guards 6-D) vs dominance geometry; rollouts |
| `f2_psro/` | Formulation 2: parameterized scripted policies, PSRO with the CBF in the loop, MAPPO comparison (3 vs 5) |
| `f3_exploit/` | Formulation 3: gift/exposure accounting, KL-anchored and gift-budgeted exploitation (Props. 2–3) |
| `*/out/` | figures (PDF/PNG), results.json, LaTeX tables, trajectories (.npz), videos (.mp4) |

Each formulation folder has its own README with rerun commands.

## Watching matches

Interactive MuJoCo viewer on the server's VNC display:
```
DISPLAY=:0 python -m svg.viewer replay f2_psro/out/traj/*.npz       # replay saved matches
DISPLAY=:0 python -m svg.viewer live --striker MOD:Class --guard MOD:Class [--planar --n_s 1 --n_g 2]
```
Keys: SPACE pause, N next, R restart, `]`/`[` speed, TAB show MuJoCo panels.

Self-contained browser replay (no install needed; open the .html file):
```python
from svg.runner import load_traj
from svg.render import export_html, render_video
tr, cfg, _ = load_traj("some_traj.npz")
export_html([("match", tr)], cfg, "replay.html")
render_video(tr, cfg, "match.mp4", speed=0.5)
```
