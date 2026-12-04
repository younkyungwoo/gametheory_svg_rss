#!/bin/bash
# Detached, resumable launch of the long F2 runs (safe to re-run after a restart:
# both jobs resume from out/psro_state.json and out/mappo.pt).
cd ~/svg_sim && source .venv/bin/activate
export OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl
OUT=f2_psro/out; mkdir -p $OUT
if ! pgrep -f "m f2_psro[.]psro " >/dev/null; then
  setsid nohup python -m f2_psro.psro --resume --iters ${PSRO_ITERS:-15} --workers ${PSRO_WORKERS:-36} --E_matrix 512 --cem_iters 10 \
      --cem_pop 36 --cem_iters_G 12 --cem_restarts_G 2 --time_budget_min ${PSRO_MIN:-95} >> $OUT/psro_stdout.txt 2>&1 < /dev/null &
fi
if ! pgrep -f "m f2_psro[.]mappo --minutes" >/dev/null; then
  OMP_NUM_THREADS=2 setsid nohup python -m f2_psro.mappo --minutes ${MAPPO_MIN:-80} --tag mappo --resume \
      >> $OUT/mappo_stdout.txt 2>&1 < /dev/null &
fi
if [ -z "$NO_GBR" ] && ! pgrep -f "m f2_psro[.]mappo --mode gbr" >/dev/null; then
  OMP_NUM_THREADS=2 setsid nohup python -m f2_psro.mappo --mode gbr --tag mappo_gbr --resume --E 256 --T 64 \
      --minutes ${GBR_MIN:-45} --lr 3e-5 --bc_steps 800 --bc_rounds 14 --bc_epochs 20 --bc_epochs_dagger 6 \
      --critic_warm 40 --bc_coef 1.0 \
      >> $OUT/mappo_gbr_stdout.txt 2>&1 < /dev/null &
fi
sleep 2; pgrep -af "f2_psro\.(psro|mappo)" | grep -v pgrep | head -3
