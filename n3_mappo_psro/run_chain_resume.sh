#!/bin/bash
# Same as run_chain.sh, for resuming after the chain was stopped while the exploiters vs the CEM-PSRO sigma*
# were still training (they are not relaunched; pass their waiter pid as OLD_PID to wait for them).
cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate
export PYTHONPATH=$PWD MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=n3_mappo_psro/out; mkdir -p $OUT
DEADLINE=${DEADLINE:?}
TRAIN_MIN=${TRAIN_MIN:-15}
EXPL_MIN=${EXPL_MIN:-30}
W=${WORKERS:-10}
log(){ echo "[$(date +%F_%T)] $*" | tee -a $OUT/chain_log.txt; }
log "chain resumed, PSRO deadline $(date -d @$DEADLINE +%T); waiting for old-exploiter pid ${OLD_PID:-none}"
python -m n3_mappo_psro.psro_mappo --resume --workers $W --train_min $TRAIN_MIN --deadline $DEADLINE >> $OUT/psro_stdout.txt 2>&1
log "PSRO finished (exit $?)"
python -m n3_mappo_psro.exploit --target new --stage train --minutes $EXPL_MIN >> $OUT/exploit_new_stdout.txt 2>&1 &
P_NEW=$!
log "MAPPO exploiters vs MAPPO-PSRO sigma* training (pid $P_NEW)"
python -m n3_mappo_psro.exploit --target new --stage cem --workers $W --cem_min $EXPL_MIN >> $OUT/exploit_new_stdout.txt 2>&1
log "CEM exploiters vs MAPPO-PSRO sigma* done"
while [ -n "$OLD_PID" ] && kill -0 $OLD_PID 2>/dev/null; do sleep 5; done
while kill -0 $P_NEW 2>/dev/null; do sleep 5; done
python -m n3_mappo_psro.exploit --target old --stage eval --workers 12 >> $OUT/exploit_old_stdout.txt 2>&1
python -m n3_mappo_psro.exploit --target new --stage eval --workers 12 >> $OUT/exploit_new_stdout.txt 2>&1
log "exploiter evaluation done"
python -m n3_mappo_psro.posthoc --workers 12 >> $OUT/posthoc_stdout.txt 2>&1
python -m n3_mappo_psro.validate --stage quad --workers 12 >> $OUT/validate_stdout.txt 2>&1
log "quad validation done"
python -m n3_mappo_psro.validate --stage videos >> $OUT/validate_stdout.txt 2>&1
log "videos done"
python -m n3_mappo_psro.figs >> $OUT/figs_stdout.txt 2>&1
log "chain done"
