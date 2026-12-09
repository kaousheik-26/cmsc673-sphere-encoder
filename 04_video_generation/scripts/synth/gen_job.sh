#!/bin/bash
export HF_HOME=/fs/gamma-projects/audio/aryanvib HF_HUB_OFFLINE=1
cd /fs/gamma-projects/audio/aryanvib/ak_runs/synth
/fs/nexus-projects/brain_project/miniconda3/envs/dwo_fish-drama3/bin/python -u gen_wan.py --steps 30
