#!/bin/bash
# Detached post-processing chain: waits until the PSRO and MAPPO runs have exited
# (and no out/HOLD file exists), then final_eval -> figs -> videos -> figs.
# Every stage is resumable/idempotent, so this script can simply be re-run after a restart.
cd ~/svg_sim && source .venv/bin/activate
export OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl
OUT=f2_psro/out
while [ -f $OUT/HOLD ] || pgrep -f "m f2_psro[.](psro|mappo|mappo_br) " >/dev/null; do sleep 30; done
echo "[$(date +%T)] final_eval start" >> $OUT/chain_log.txt
python -m f2_psro.final_eval --workers ${FE_WORKERS:-34} >> $OUT/final_eval_stdout.txt 2>&1
echo "[$(date +%T)] final_eval exit $?" >> $OUT/chain_log.txt
python -m f2_psro.figs >> $OUT/post_stdout.txt 2>&1
echo "[$(date +%T)] figs exit $?" >> $OUT/chain_log.txt
[ -f $OUT/videos/index.json ] || python -m f2_psro.videos >> $OUT/post_stdout.txt 2>&1
echo "[$(date +%T)] videos exit $?" >> $OUT/chain_log.txt
python -m f2_psro.figs >> $OUT/post_stdout.txt 2>&1
echo "[$(date +%T)] chain done" >> $OUT/chain_log.txt
