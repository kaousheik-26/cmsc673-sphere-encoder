#!/bin/bash
# 1-GPU smoke test of the latent pipeline (small sizes): CLAP embedding, dataset, DiT training + resume, evaluation.
# Outputs go to se2_audio_text/smoke_latent/ (deleted and recreated each run); prints SMOKE_OK on success.
# Usage (inside a 1-GPU allocation): bash scripts/smoke_latent.sh
# env.sh activates the venv and cd's to se2_audio_text; set -e stops at the first failing command
source /fs/gamma-projects/audio/kajayaku/sphere_encoder_2/se2_audio_text/scripts/env.sh
set -e
# fresh scratch dir for all smoke outputs
S=smoke_latent; rm -rf $S; mkdir -p $S
# CLAP embeddings of the first 3000 AudioCaps files (one shard)
python scripts/clap_embed_all.py --shard 0 --nshard 1 --src audiocaps --limit 3000 --out $S/clap_ac 2>&1 | grep -v -i warn | tail -n 2
# small dataset: up to 15 train clips per class (test set still from data25)
python scripts/prep_data1k.py --out $S/data --n_train 15 --workers 8 --clap_ac $S/clap_ac 2>&1 | grep -v -i warn | tail -n 30
# tiny DiT (hidden 256, depth 2), 40 steps, checkpoint + eval every 20
torchrun --standalone --nproc_per_node 1 scripts/train_latent.py --data $PWD/$S/data --out $S/run --bs 8 --hidden 256 --depth 2 --heads 4 \
  --max_steps 40 --save_every 20 --eval_every 20 --log_every 10 --eval_n 2 2>&1 | grep -v -i warn | tail -n 20
# run again to 50 steps: must resume from the step-40 checkpoint
torchrun --standalone --nproc_per_node 1 scripts/train_latent.py --data $PWD/$S/data --out $S/run --bs 8 --hidden 256 --depth 2 --heads 4 \
  --max_steps 50 --save_every 20 --eval_every 1000 --log_every 10 --eval_n 2 2>&1 | grep -v -i warn | grep -E "resumed|TRAIN_DONE|Error"
# small evaluation grid on the smoke checkpoint
python scripts/eval_latent.py --ckpt $S/run/ckpt_last.pt --out $S/run/eval --n 2 --steps 5 --cfg 1,3 --main 5,3 2>&1 | grep -v -i warn | tail -n 8
# show what was written
ls $S/run $S/run/eval/wav | head -30
echo SMOKE_OK
