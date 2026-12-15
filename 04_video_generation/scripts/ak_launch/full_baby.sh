#!/usr/bin/env bash
. ${SPHERE_ENV:-/datadrive/aryan/misc/sphere/env.sh}
D=$(cd "$(dirname "$0")" && pwd)
MODEL=${MODEL:-pf_flow}
O=${OUT:-$SPHERE_STORE/ak_runs/frameflow_pf_200k}; mkdir -p $O
SIGNAL=${SIGNAL-/mnt/data1tb/aryan/shared/resource_signal.py}
Q=$O/babysit.log
log() { echo "$(date '+%F %T') $*" >> $Q; }
sigok() { [ -z "$SIGNAL" ] || [ ! -f "$SIGNAL" ] || python3 $SIGNAL status >/dev/null 2>&1; }
nohup bash $D/keep_ckpts.sh $O ${KEEP_EVERY:-10000} >> $O/keep_ckpts.log 2>&1 &
KP=$!; crashes=0
while [ ! -e $O/DONE ]; do
  [ -e $O/STOP_RUN ] && { log "STOP_RUN"; break; }
  until sigok; do sleep 60; done
  [ $crashes -gt 10 ] && { log "GIVING UP after $crashes crashes"; break; }
  log "start (crashes so far $crashes)"
  MODEL=$MODEL OUT=$O BS=${BS:-24} GA=${GA:-4} STEPS=${STEPS:-200000} EVAL=${EVAL:-5000} bash $D/full_run.sh \
    --lr 1e-4 --lr_head 1e-3 --warmup 5000 --min_lr_frac 1.0 --ema 0.9999 "$@" < /dev/null &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    if ! sigok; then log "GPU not allowed: pausing"; touch $O/STOP; sleep 100; pkill -TERM -P $pid 2>/dev/null; fi
    [ -e $O/STOP_RUN ] && { log "STOP_RUN: stopping"; touch $O/STOP; sleep 100; pkill -TERM -P $pid 2>/dev/null; }
    sleep 20
  done
  rm -f $O/STOP
  if tail -n 40 $O/train.log | grep -q Traceback && [ ! -e $O/STOP_RUN ]; then crashes=$((crashes + 1)); log "crashed: $(grep -E 'Error' $O/train.log | tail -1 | cut -c1-200)"; sleep 60; fi
done
sleep 40; kill $KP 2>/dev/null
log "finished"
