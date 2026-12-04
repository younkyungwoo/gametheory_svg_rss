#!/bin/bash
# Detached, resumable chain for n3 (PSRO with a MAPPO best-response oracle):
#   MAPPO exploiters vs the f2 CEM-PSRO sigma* (alongside PSRO) -> PSRO until DEADLINE ->
#   exploiters vs the new sigma* (MAPPO + CEM) -> exploiter evaluation -> quad validation -> videos -> figures.
# Every stage is resumable; re-running the script continues where it stopped.
# Usage: DEADLINE=<unix time> setsid nohup n3_mappo_psro/run_chain.sh > n3_mappo_psro/out/chain_stdout.txt 2>&1 &
# CPU: 2 trainers + 10 pool workers for PSRO, + 2 exploiter trainers during the first 30 min (= 14 processes).
cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate
export PYTHONPATH=$PWD MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=n3_mappo_psro/out; mkdir -p $OUT
DEADLINE=${DEADLINE:-$(( $(date +%s) + 140*60 ))}
TRAIN_MIN=${TRAIN_MIN:-15}
EXPL_MIN=${EXPL_MIN:-30}
W=${WORKERS:-10}
log(){ echo "[$(date +%F_%T)] $*" | tee -a $OUT/chain_log.txt; }
log "chain start, PSRO deadline $(date -d @$DEADLINE +%T), in-loop BR ${TRAIN_MIN} min, exploiters ${EXPL_MIN} min"

python -m n3_mappo_psro.exploit --target old --stage train --minutes $EXPL_MIN >> $OUT/exploit_old_stdout.txt 2>&1 &
P_OLD=$!
log "MAPPO exploiters vs CEM-PSRO sigma* training (pid $P_OLD)"

python -m n3_mappo_psro.psro_mappo --resume --workers $W --train_min $TRAIN_MIN --deadline $DEADLINE >> $OUT/psro_stdout.txt 2>&1
log "PSRO finished (exit $?)"

python -m n3_mappo_psro.exploit --target new --stage train --minutes $EXPL_MIN >> $OUT/exploit_new_stdout.txt 2>&1 &
P_NEW=$!
log "MAPPO exploiters vs MAPPO-PSRO sigma* training (pid $P_NEW)"
python -m n3_mappo_psro.exploit --target new --stage cem --workers $W --cem_min $EXPL_MIN >> $OUT/exploit_new_stdout.txt 2>&1
log "CEM exploiters vs MAPPO-PSRO sigma* done"
while kill -0 $P_OLD 2>/dev/null; do sleep 5; done
while kill -0 $P_NEW 2>/dev/null; do sleep 5; done
python -m n3_mappo_psro.exploit --target old --stage eval --workers 12 >> $OUT/exploit_old_stdout.txt 2>&1
python -m n3_mappo_psro.exploit --target new --stage eval --workers 12 >> $OUT/exploit_new_stdout.txt 2>&1
log "exploiter evaluation done"
python -m n3_mappo_psro.validate --stage quad --workers 12 >> $OUT/validate_stdout.txt 2>&1
log "quad validation done"
python -m n3_mappo_psro.validate --stage videos >> $OUT/validate_stdout.txt 2>&1
log "videos done"
python -m n3_mappo_psro.figs >> $OUT/figs_stdout.txt 2>&1
log "chain done"
