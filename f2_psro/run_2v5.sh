#!/bin/bash
# 2 Strikers vs 5 Guards rerun of all of F2 (the 3 vs 5 outputs are archived in f2_psro/out_3v5/).
# PSRO (14 iterations, CPU) runs alongside MAPPO and the MAPPO Guard best response (GPU), then
# final_eval -> figs -> videos (run_final.sh) and the rho x N_G sweep (N_G = 5..8) with its figure.
cd ~/svg_sim
export SVG_N_S=2 PSRO_ITERS=14 PSRO_MIN=240
OUT=f2_psro/out; mkdir -p $OUT
echo "[$(date +%T)] 2v5 chain start" >> $OUT/chain_log.txt
bash f2_psro/run_long.sh >> $OUT/chain_log.txt 2>&1
sleep 20
bash f2_psro/run_final.sh
source .venv/bin/activate
export OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl
python -m f2_psro.sweep --workers 36 >> $OUT/sweep_stdout.txt 2>&1
echo "[$(date +%T)] sweep exit $?" >> $OUT/chain_log.txt
python -m f2_psro.sweep_figs >> $OUT/post_stdout.txt 2>&1
echo "[$(date +%T)] sweep_figs exit $?; 2v5 chain done" >> $OUT/chain_log.txt
