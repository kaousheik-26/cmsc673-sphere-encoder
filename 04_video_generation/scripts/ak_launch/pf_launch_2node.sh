#!/usr/bin/env bash
# ONE COMMAND: switch the FrameNet-PF main run (ak_runs/framenet_pf) to 2 nodes / 8 GPUs with the fast config.
#   bash _setup/ucf/pf_launch_2node.sh            (STEPS=<n> to override the planned final step)
# What it does (login node, bash only):
#   1. checks node B (RUNNING job se2Keep48b = 8647514, gammagpu20) has no busy GPU;
#   2. stops the current babysitter + single-node trainer (touch STOP_BABY + STOP -> state.pt saved, exit);
#   3. touches <out>/MULTI and starts _setup/pf/pf_baby.sh with the fast config: it launches BOTH halves together with
#      _setup/pf/run2.sh (torchrun --nnodes 2 --nproc_per_node 4, c10d rendezvous on node A = se2Keep48 = gammagpu16,
#      port 29700-29899, NCCL over RoCE mlx5_bond_0 / NCCL_SOCKET_IFNAME=bond0, memlock unlimited), 8 ranks x 12
#      windows x K=8, --stop_at = the earlier allocation end (node B ~19:05) -> save + exit 10 min before; then it
#      continues on node A alone (or se2Keep48b / se2KeepTron / se2KeepScav as fallback) and stops at 21:30.
#      Resume from the 4-GPU state: RNG re-seeded (world changed), data position = consumed samples / world.
#      If a 2-node launch dies within 15 min, MULTI is removed and it falls back to one node.
# Fast config (measured, single A6000, 12 windows x 8 frames: 1600 -> 681 ms/step, 7.5 -> 17.6 windows/s, 38.5 -> 23.6 GiB):
#   --pix_frames 4 (user-approved: pixel term on 4 of the 8 frames, latent + trajectory on all 8), --dec_sdpa sdpa
#   (bf16 flash / mem-efficient decoder attention), --lpips_cl 1 (channels_last VGG), --compile 2 (predictor + every
#   decoder block), DDP static_graph + gradient_as_bucket_view (+ --ddp_bf16 1 bf16 gradient all-reduce across nodes).
cd /fs/gamma-projects/audio/aryanvib/cmsc673-sphere-encoder
OUT=/fs/gamma-projects/audio/aryanvib/ak_runs/framenet_pf
B=$(squeue -u $USER -h -t RUNNING -n se2Keep48b -o %i | head -1)
[ -n "$B" ] || { echo "node B (se2Keep48b) not running"; exit 1; }
busy=$(timeout 60 srun --jobid=$B --overlap -n1 -c1 --mem=1G --cpu-bind=none nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits < /dev/null | awk '$1 > 1000' | wc -l)
[ "$busy" = 0 ] || { echo "node B job $B has $busy busy GPUs: wait until they are free"; exit 1; }
BABY=$(ps -u $USER -o pid=,args= | awk -v o="$OUT" '$2=="bash" && $3=="_setup/pf/pf_baby.sh" && $4==o {print $1}')
if [ -n "$BABY" ]; then
  touch $OUT/STOP_BABY $OUT/STOP
  echo "waiting for the single-node trainer to save + exit (babysitter $BABY) ..."
  while kill -0 $BABY 2>/dev/null; do sleep 5; done
  rm -f $OUT/STOP_BABY $OUT/STOP
fi
touch $OUT/MULTI
# planned final step (cosine end) so the run anneals by ~21:25: current step + 2-node steps until node B's save (end - 10
# min) at 0.75 s/step + node-A-alone steps until 21:25 at 0.87 s/step (both measured with this config), minus ~8% for
# evals every 1000 steps, two relaunches with torch.compile warm-up, and data / log overhead.
CUR=$(grep -ho "step [0-9]* loss" $OUT/train.log* 2>/dev/null | awk '{print $2}' | sort -n | tail -1); CUR=${CUR:-0}
NOW=$(date +%s); ENDB=$(( $(date -d "$(squeue -j $B -h -o %e)" +%s) - 600 )); STOPT=$(date -d 'today 21:25' +%s)
[ $ENDB -gt $STOPT ] && ENDB=$STOPT
AUTO=$(awk -v c=$CUR -v a=$(( ENDB - NOW - 300 )) -v b=$(( STOPT - ENDB - 300 )) 'BEGIN { if (a < 0) a = 0; if (b < 0) b = 0; printf "%d", c + 0.92 * (a / 0.75 + b / 0.87) }')
STEPS=${STEPS:-$AUTO}
echo "current step $CUR -> planned final step $STEPS (node B save at $(date -d @$ENDB '+%H:%M'), stop 21:25)"
nohup bash _setup/pf/pf_baby.sh $OUT --steps $STEPS --warmup 500 --eval_every 1000 \
  --lr 4e-4 --lr_head 4e-3 --lr_dec 1e-5 --w_traj 0.6 --w_lat 0.1 --w_mot 0.001 --w_pix 1.0 \
  --param tangent --head_init normal --width 768 --depth 12 --heads 12 --K 8 --workers 4 \
  --pix_frames 4 --dec_sdpa sdpa --lpips_cl 1 --compile 2 --static_graph 1 --ddp_bf16 ${DDP_BF16:-0} > /dev/null 2>&1 &
echo "babysitter started (pid $!), MULTI set: log $OUT/baby.log, trainer $OUT/train.log.A / .B, metrics $OUT/log.jsonl"
