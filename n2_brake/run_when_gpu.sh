#!/bin/sh
# usage: run_when_gpu.sh FREE_MIB cmd...   (waits until the GPU has FREE_MIB free, then runs cmd)
need=$1; shift
while :; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  tot=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  [ $((tot - used)) -ge $need ] && break
  sleep 10
done
exec "$@"
