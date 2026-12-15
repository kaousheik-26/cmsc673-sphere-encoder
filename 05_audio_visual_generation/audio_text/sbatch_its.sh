#!/bin/bash
#SBATCH --job-name=se2_its
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=huge-long
#SBATCH --gres=gpu:rtxa6000:4
#SBATCH --time=1-00:00:00
#SBATCH --mem=120G
#SBATCH -c 15
#SBATCH -o /fs/gamma-projects/audio/kajayaku/sphere_encoder_2/se2_audio_text/logs/its_%j.log
# 'Images that sound' with SE2. Stages skip when done; resubmit to resume.
# Needs data15 and runs/ev15_ae (sbatch_events15.sh) for the zero-shot stage. Usage: sbatch scripts/sbatch_its.sh
#  1. teacher data (SD1.5 + Auffusion, Chen et al.), 4 shards     -> its_data
#  2. zero-shot SE2 (released image SE2 + event audio SE2)        -> runs/its_zeroshot   (GPU 0, in parallel with 3)
#  3. distillation data: top half per pair, frozen released SE2   -> its_distill_data
#  4. distil: flow DiT on the frozen SE2 latents of the canvases  -> runs/its_distill
#  5. evaluate the distilled model against the teacher
# env.sh activates the venv and cd's to se2_audio_text (all paths below are relative to it)
source /fs/gamma-projects/audio/kajayaku/sphere_encoder_2/se2_audio_text/scripts/env.sh
set -o pipefail
# drop warning / download noise from the logs
filt() { grep --line-buffered -v -i "warn\|Loading weights\|Fetching"; }
echo "job $SLURM_JOB_ID on $(hostname) $(date)"
# Stage 1: teacher. 4480 = 84 train pairs x 50 + 14 held-out pairs x 20 samples; one shard per GPU, run in parallel
if [ $(cat its_data/scores_*.jsonl 2>/dev/null | wc -l) -lt 4480 ]; then
  echo "== teacher $(date)"
  for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$i python scripts/its_teacher.py --out its_data --shard $i --nshard 4 > logs/its_teacher_$i.log 2>&1 & done
  wait; grep -h TEACHER_DONE logs/its_teacher_*.log | wc -l
fi
echo "teacher samples: $(cat its_data/scores_*.jsonl | wc -l)"
# Stage 2: zero-shot SE2 in the background on GPU 0 (its PID is kept to wait for it later)
if ! grep -q ZS_DONE logs/its_zeroshot.log 2>/dev/null; then
  echo "== zero-shot SE2 (background, GPU 0) $(date)"
  CUDA_VISIBLE_DEVICES=0 python scripts/its_se2_zeroshot.py > logs/its_zeroshot.log 2>&1 &
  ZS=$!
fi
# Stage 3: select the best half of the teacher samples and encode them with the frozen SE2 (GPU 1)
# (note: its_distill.py's default --ae is runs/text25c_20k, not the released SE2)
if [ ! -f its_distill_data/distill.pt ]; then
  echo "== distil prep $(date)"
  CUDA_VISIBLE_DEVICES=1 python scripts/its_distill.py prep 2>&1 | filt | tail -n 3
fi
# Stage 4: train the canvas DiT on GPUs 1-3; only progress lines every 1000 steps are echoed to this log
if ! grep -q TRAIN_DONE runs/its_distill/train.out 2>/dev/null; then
  echo "== distil train $(date)"; mkdir -p runs/its_distill
  CUDA_VISIBLE_DEVICES=1,2,3 torchrun --standalone --nproc_per_node 3 scripts/its_distill.py train 2>&1 | filt | tee -a runs/its_distill/train.out | grep -E "canvases|TRAIN_DONE|Error|Traceback|step\": [0-9]*000,"
fi
# wait for the zero-shot job (if it was started) so GPU 0 is free, then show its last status lines
[ -n "$ZS" ] && wait $ZS; grep -E "ZS_DONE|Traceback|Error" logs/its_zeroshot.log | tail -n 3
# Stage 5: evaluate the distilled DiT vs the teacher (always rerun)
echo "== distil eval $(date)"
CUDA_VISIBLE_DEVICES=0 python scripts/its_distill.py eval 2>&1 | filt | tee runs/its_distill/eval.out | grep -E "EVAL_DONE|Traceback|Error"
echo "ALL_DONE $(date)"
