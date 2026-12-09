#!/usr/bin/env bash
# run1.sh <jobid> <cuda_visible_devices> <cpus> <mem> <logfile> <trainer args...>   (single node, torchrun standalone)
J=$1; G=$2; C=$3; M=$4; L=$5; shift 5
NP=$(echo $G | tr ',' '\n' | wc -l)
ARGS=$(printf '%q ' "$@")
srun --jobid=$J --overlap -n1 -c $C --mem=$M --cpu-bind=none --kill-on-bad-exit=0 bash -c "source /fs/nexus-scratch/aryanvib/miniconda3/etc/profile.d/conda.sh; cd /fs/gamma-projects/audio/aryanvib/cmsc673-sphere-encoder; source _setup/env.sh; export OMP_NUM_THREADS=2 PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$G; torchrun --standalone --nproc_per_node=$NP --master_port=\$((29500 + RANDOM % 1000)) ${SCRIPT:-scripts/train_ak_pf.py} $ARGS" >> $L 2>&1 < /dev/null
