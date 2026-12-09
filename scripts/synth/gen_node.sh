#!/bin/bash
# one Wan generation worker per visible GPU (queue over prompts.txt)
export HF_HOME=/fs/gamma-projects/audio/aryanvib HF_HUB_OFFLINE=1
cd /fs/gamma-projects/audio/aryanvib/ak_runs/synth
for g in ${GPUS:-0 1 2 3}; do CUDA_VISIBLE_DEVICES=$g /fs/nexus-projects/brain_project/miniconda3/envs/dwo_fish-drama3/bin/python -u gen_wan.py --steps 30 > logs/gen_$(hostname -s)_g$g.log 2>&1 & done; wait
