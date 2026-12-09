#!/usr/bin/env bash
# run2.sh <jobA> <gpusA> <jobB> <gpusB> <port> <log> <trainer args...>
# Two-node torchrun (c10d rendezvous on jobA's node). Each node: srun --overlap into its job. Returns when both exit.
JA=$1; GA=$2; JB=$3; GB=$4; PORT=$5; L=$6; shift 6
HA=$(squeue -j $JA -h -o %N)
ARGS=$(printf '%q ' "$@")
one() {  # one <job> <gpus> <cpus> <mem> <tag>
  local NP; NP=$(echo $2 | tr ',' '\n' | wc -l)
  srun --jobid=$1 --overlap -n1 -c $3 --mem=$4 --cpu-bind=none --kill-on-bad-exit=0 bash -c "ulimit -l unlimited; source /fs/nexus-scratch/aryanvib/miniconda3/etc/profile.d/conda.sh; cd /fs/gamma-projects/audio/aryanvib/cmsc673-sphere-encoder; source _setup/env.sh; export OMP_NUM_THREADS=2 PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$2 TORCH_NCCL_ASYNC_ERROR_HANDLING=1 NCCL_SOCKET_IFNAME=bond0 NCCL_DEBUG=\${NCCL_DEBUG:-WARN} NCCL_DEBUG_SUBSYS=INIT,NET; torchrun --nnodes=2 --nproc_per_node=$NP --rdzv_backend=c10d --rdzv_endpoint=$HA:$PORT --rdzv_id=pf$PORT --max-restarts=0 ${SCRIPT:-scripts/train_ak_pf.py} $ARGS" >> $L.$5 2>&1 < /dev/null
}
one $JA $GA ${CPUS_A:-12} ${MEM_A:-100G} A &
PA=$!
one $JB $GB ${CPUS_B:-12} ${MEM_B:-100G} B &
PB=$!
wait $PA; wait $PB
