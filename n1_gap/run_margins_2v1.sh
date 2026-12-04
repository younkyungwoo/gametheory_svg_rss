#!/bin/bash
# Held-out 2v1 margin solves (values at the sample states only; no grid kept). One solve at a time, each
# started only when >= 31 GB of GPU memory is free (the 6-D solve peaks at ~29 GB).
cd "$(dirname "$0")"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
for args in "--dv=-0.25 --ddc=0" "--dv=0.25 --ddc=0" "--dv=0 --ddc=0.05" "--dv=0.5 --ddc=0"; do
  until [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -ge 31000 ]; do sleep 10; done
  echo "$(date) solving 2v1 $args"
  ../.venv/bin/python margin_scan.py --k 2 $args
done
