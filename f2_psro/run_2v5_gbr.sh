#!/bin/bash
# The MAPPO Guard best response trains against PSRO's final sigma*, so it starts after PSRO exits.
# out/HOLD keeps run_final.sh waiting until it has started.
cd ~/svg_sim
export SVG_N_S=2
OUT=f2_psro/out
while pgrep -f "m f2_psro[.]psro " >/dev/null || [ ! -f $OUT/psro_state.json ]; do sleep 30; done
echo "[$(date +%T)] PSRO done; starting MAPPO Guard BR" >> $OUT/chain_log.txt
source .venv/bin/activate
export OMP_NUM_THREADS=2 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl
setsid nohup python -m f2_psro.mappo --mode gbr --tag mappo_gbr --E 256 --T 64 \
    --minutes 45 --lr 3e-5 --bc_steps 800 --bc_rounds 14 --bc_epochs 20 --bc_epochs_dagger 6 \
    --critic_warm 40 --bc_coef 1.0 >> $OUT/mappo_gbr_stdout.txt 2>&1 < /dev/null &
sleep 30; rm -f $OUT/HOLD
