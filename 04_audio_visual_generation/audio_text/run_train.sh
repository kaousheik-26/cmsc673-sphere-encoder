#!/bin/bash
# Usage: bash scripts/run_train.sh <run_name> <ngpu> [extra train.py args]   (run inside a GPU allocation)
#   e.g. bash scripts/run_train.sh text25c_20k 4 --data data25 --steps 20000
# fine-tunes SE2 with train.py on <ngpu> GPUs (torchrun, single node) -> runs/<run_name>/;
# env.sh activates the venv and cd's to se2_audio_text
source /fs/gamma-projects/audio/kajayaku/sphere_encoder_2/se2_audio_text/scripts/env.sh
# run name, number of GPUs; remaining arguments go to train.py
NAME=$1; NG=$2; shift 2
mkdir -p runs/$NAME
# log which GPUs were allocated
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
# warning lines are filtered out; output appended to runs/<run_name>/train.out
torchrun --standalone --nproc_per_node $NG scripts/train.py --out runs/$NAME "$@" 2>&1 | grep -v -i "warn" | tee -a runs/$NAME/train.out
