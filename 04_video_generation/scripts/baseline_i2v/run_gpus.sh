#!/bin/bash
# one baseline worker per listed GPU: run_gpus.sh <keys.tsv> "<gpus>"
export HF_HOME=/fs/gamma-projects/audio/aryanvib HF_HUB_OFFLINE=1
cd /fs/gamma-projects/audio/aryanvib/ak_runs/baseline_i2v
for g in $2; do CUDA_VISIBLE_DEVICES=$g /fs/nexus-projects/brain_project/miniconda3/envs/dwo_fish-drama3/bin/python -u gen_baseline.py $1 out 4 > logs/$(hostname -s)_g$g.log 2>&1 & done; wait
