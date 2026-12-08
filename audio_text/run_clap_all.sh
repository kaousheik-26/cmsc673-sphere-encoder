#!/bin/bash
# CLAP audio embeddings of all local AudioSet-strong clips (+ label text embeddings from shard 0),
# 4 shards in parallel, one per GPU -> data/clap_all/audio_{0..3}.pt, labels.pt; per-shard logs in logs/.
# Needs 4 GPUs (run inside an allocation). Usage: bash scripts/run_clap_all.sh
# env.sh activates the venv and cd's to se2_audio_text
source /fs/gamma-projects/audio/kajayaku/sphere_encoder_2/se2_audio_text/scripts/env.sh
# one background process per GPU
for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$i python scripts/clap_embed_all.py --shard $i --nshard 4 --out data/clap_all > logs/clap_all_$i.log 2>&1 & done
# wait for all four shards
wait; echo ALL_DONE
