#!/bin/bash
# Full N4 pipeline (detached-safe, each stage resumable through its JSON). ~1.5 h on 8 workers.
cd "$(dirname "$0")/.." && export PYTHONPATH=$PWD MUJOCO_GL=egl OMP_NUM_THREADS=1
PY=.venv/bin/python
W=${WORKERS:-8}
if [ "$1" != "--after_tradeoff" ]; then
  $PY -m n4_robust.feasibility --workers $W --E 200 --envs open,arena
  $PY -m n4_robust.tradeoff --workers $W --E 512 --n_quad 100
fi
$PY -m n4_robust.feasibility --workers $W --E 200 --skip_a --envs dodge
$PY -m n4_robust.tradeoff --workers $W --quad_only --n_quad 100 \
    --quad_keys "S|sigma|t1|0.0|assign,S|ram|t1|0.0|assign,G|ram|t1|0.0|assign,G|ram|t0|0.5|assign"
$PY -m n4_robust.exploit --workers $W --form t1 --kappas base,0.25,0.5
$PY -m n4_robust.exploit --workers $W --form t0 --kappas 1.0
$PY -m n4_robust.videos
$PY -m n4_robust.figs
