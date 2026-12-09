#!/usr/bin/env bash
# Login-node babysitter (bash only) for the FrameNet-PF main run (scripts/train_ak_pf.py). Runs until DEADLINE
# (default 21:30 today), then makes the trainer save + exit and stops. Every launch resumes from <out>/state.pt and gets
# --stop_at = min(allocation end(s), DEADLINE + 10 min) -> the trainer saves + exits 10 min before the earliest end.
# Per-GPU batch is always --batch_size (default here 12 windows x K=8), so the global batch = 12 x ranks.
# Each iteration picks, in order:
#   (M) MULTI-NODE, only while <out>/MULTI exists: primary = RUNNING job named $PRIMARY (se2Keep48) + second = RUNNING
#       job named $SECOND (se2Keep48b) with > 60 min left: 8 ranks (torchrun c10d, rendezvous on the primary's node).
#       If a multi-node launch dies within 15 min, MULTI is removed (fallback to single node) and logged.
#   (P) the primary alone (4 ranks).
#   (F) fallback: the first RUNNING job among $FALLBACK (se2Keep48b se2KeepTron se2KeepScav), 4 ranks.
#   else wait WAIT_S.
# While running single-node (P) and MULTI exists and the second job is RUNNING (> 60 min left), the trainer is asked to
# save + exit (touch STOP) and the run is relaunched multi-node. Never touches the shared gpuKeep48 node or its keeper.
# Stop: touch <out>/STOP_BABY (and <out>/STOP to make the trainer save + exit now).
#   nohup bash _setup/pf/pf_baby.sh <out> <trainer args...> > /dev/null 2>&1 &
cd /fs/gamma-projects/audio/aryanvib/cmsc673-sphere-encoder
O=$1; shift; mkdir -p $O
ARGS=("$@")
PRIMARY=${PRIMARY:-se2Keep48}; SECOND=${SECOND:-se2Keep48b}; FALLBACK=${FALLBACK:-"se2Keep48b se2KeepTron se2KeepScav"}
BS=${BS:-12}
DEADLINE=${DEADLINE:-$(date -d 'today 21:30' +%s)}
PID=""
log() { echo "$(date '+%F %T') $*" >> $O/baby.log; }
job_named() { squeue -u $USER -h -t RUNNING -n $1 -o %i | head -1; }
end_epoch() { local e; e=$(squeue -j $1 -h -o %e 2>/dev/null); [ -n "$e" ] && date -d "$e" +%s || echo 0; }
left() { echo $(( $(end_epoch $1) - $(date +%s) )); }
min() { local m=$1; shift; for x; do [ $x -lt $m ] && m=$x; done; echo $m; }
trap 'log "babysitter got a signal"; [ -n "$PID" ] && kill -0 $PID 2>/dev/null && { touch $O/STOP; wait $PID; rm -f $O/STOP; }; exit 0' INT TERM HUP

watch_run() {  # watch_run <mode>
  local mode=$1 asked=0
  while kill -0 $PID 2>/dev/null; do
    sleep 60
    [ $asked = 1 ] && continue
    if [ -e $O/STOP_BABY ] || [ $(date +%s) -ge $DEADLINE ]; then
      log "deadline / STOP_BABY: asking the trainer to save + exit"; touch $O/STOP; asked=1
    elif [ $mode = P ] && [ -e $O/MULTI ] && J2=$(job_named $SECOND) && [ -n "$J2" ] && [ $(left $J2) -gt 3600 ]; then
      log "second node $SECOND ($J2) available + MULTI: save + exit, relaunch multi-node"; touch $O/STOP; asked=1
    fi
    [ $asked = 1 ] && ( sleep 900; kill -0 $PID 2>/dev/null && kill -TERM $PID ) &
  done
  wait $PID; local rc=$?; log "srun ($mode) exited ($rc)"; rm -f $O/STOP; PID=""
}

WMSG=""
while :; do
  [ -e $O/STOP_BABY ] && { log "STOP_BABY: exit"; exit 0; }
  [ -e $O/DONE ] && { log "DONE: exit"; exit 0; }
  [ $(date +%s) -ge $(( DEADLINE - 300 )) ] && { log "deadline reached: exit"; exit 0; }
  JP=$(job_named $PRIMARY); J2=$(job_named $SECOND)
  if [ -n "$JP" ] && [ -e $O/MULTI ] && [ -n "$J2" ] && [ $(left $J2) -gt 3600 ]; then
    E=$(min $(end_epoch $JP) $(end_epoch $J2) $(( DEADLINE + 600 )))
    PORT=$(( 29700 + RANDOM % 200 ))
    log "LAUNCH MULTI $PRIMARY=$JP ($(squeue -j $JP -h -o %N)) + $SECOND=$J2 ($(squeue -j $J2 -h -o %N)) port $PORT, 8 ranks x batch $BS, stop_at $(date -d @$E '+%F %T')"
    t0=$(date +%s)
    CPUS_A=14 CPUS_B=14 MEM_A=110G MEM_B=110G bash _setup/pf/run2.sh $JP 0,1,2,3 $J2 0,1,2,3 $PORT $O/train.log --out $O --stop_at $E --batch_size $BS "${ARGS[@]}" &
    PID=$!; watch_run M
    if [ $(( $(date +%s) - t0 )) -lt 900 ] && [ ! -e $O/DONE ] && [ $(date +%s) -lt $(( E - 900 )) ]; then
      rm -f $O/MULTI; log "multi-node launch died within 15 min: MULTI removed, falling back to single node"
    fi
    sleep 20; continue
  fi
  if [ -n "$JP" ]; then
    E=$(min $(end_epoch $JP) $(( DEADLINE + 600 )))
    log "LAUNCH PRIMARY $PRIMARY job $JP ($(squeue -j $JP -h -o %N), $(squeue -j $JP -h -o %L) left), 4 ranks x batch $BS, stop_at $(date -d @$E '+%F %T')"
    bash _setup/pf/run1.sh $JP 0,1,2,3 14 110G $O/train.log --out $O --stop_at $E --batch_size $BS "${ARGS[@]}" &
    PID=$!; watch_run P; sleep 20; continue
  fi
  JF=""; for n in $FALLBACK; do JF=$(job_named $n); [ -n "$JF" ] && [ $(left $JF) -gt 1800 ] && break; JF=""; done
  if [ -n "$JF" ]; then
    E=$(min $(end_epoch $JF) $(( DEADLINE + 600 )))
    log "LAUNCH FALLBACK job $JF ($(squeue -j $JF -h -o '%j %N'), $(squeue -j $JF -h -o %L) left), 4 ranks x batch $BS, stop_at $(date -d @$E '+%F %T')"
    bash _setup/pf/run1.sh $JF 0,1,2,3 ${CPUS_F:-7} ${MEM_F:-60G} $O/train.log --out $O --stop_at $E --batch_size $BS "${ARGS[@]}" &
    PID=$!; watch_run F; sleep 20; continue
  fi
  msg="no primary / fallback node running: waiting"
  [ "$msg" != "$WMSG" ] && log "$msg"; WMSG=$msg
  sleep ${WAIT_S:-120}
done
