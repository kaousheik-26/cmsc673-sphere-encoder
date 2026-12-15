#!/bin/bash
#SBATCH --job-name=se2_events15
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=huge-long
#SBATCH --gres=gpu:rtxa6000:4
#SBATCH --time=1-00:00:00
#SBATCH --mem=120G
#SBATCH -c 15
#SBATCH -o /fs/gamma-projects/audio/kajayaku/sphere_encoder_2/se2_audio_text/logs/events15_%j.log
# 15 classes of recurring sound events (data15). Stages are skipped when done, so resubmitting resumes.
# (data15 actually holds the 14 classes of events_classes.CHOSEN; build it first with prep_data15.py.)
# Usage: sbatch scripts/sbatch_events15.sh        (optional: sbatch --export=ALL,EPOCHS=100,AESTEPS=12000 ...)
# Outputs: runs/ev15_frozen (Strategy 1), runs/ev15_ae, runs/ev15_trained (Strategy 2), runs/ev15_fit; log in logs/.
#  1. Exp 1 (frozen):  SE2 encoder + decoder frozen (audio-fine-tuned text25c_20k EMA); train only the latent DiT.
#  2. Exp 2a:          fine-tune SE2 encoder + decoder on data15 (from the released SE2, text-conditioned).
#  3. Exp 2b (trained): latent DiT on the latents of the Exp-2a SE2.
#  4. Latent fit (only the latent is optimised) on the test clips: released SE2, Exp-1 SE2, Exp-2a SE2.
#  5. Exp-2a SE2's own text-to-sound sampler, for reference.
# env.sh sets up the Python environment (and the working dir: paths below are relative to se2_audio_text)
source /fs/gamma-projects/audio/kajayaku/sphere_encoder_2/se2_audio_text/scripts/env.sh
set -o pipefail
# D = dataset written by prep_data15.py; EPOCHS / AESTEPS can be overridden from the environment
D=$PWD/data15; EP=${EPOCHS:-100}; AESTEPS=${AESTEPS:-12000}
echo "job $SLURM_JOB_ID on $(hostname) $(date)"; nvidia-smi --query-gpu=name --format=csv,noheader | head -1
# drop warning / weight-loading noise from the logs
filt() { grep --line-buffered -v -i "warn\|Loading weights"; }

lat() {  # lat <run> <ae_ckpt>
  # train the latent flow-matching DiT on the latents of SE2 checkpoint $2 (4 GPUs), unless already finished
  if ! grep -q TRAIN_DONE runs/$1/train.out 2>/dev/null; then
    echo "== train $1 $(date)"; mkdir -p runs/$1
    torchrun --standalone --nproc_per_node 4 scripts/train_latent.py --data $D --out runs/$1 --ae_ckpt $2 \
      --epochs $EP --eval_every 1000 --max_hours 20 2>&1 | filt | tee -a runs/$1/train.out
  fi
  # evaluate the DiT (one GPU) unless a complete metrics.json exists
  if [ ! -f runs/$1/eval/metrics.json ] || ! grep -q main_setting runs/$1/eval/metrics.json; then
    echo "== eval $1 $(date)"
    CUDA_VISIBLE_DEVICES=0 python scripts/eval_latent.py --ckpt runs/$1/ckpt_last.pt --out runs/$1/eval 2>&1 | filt | tee runs/$1/eval.out
  fi
}

# Stage 1: DiT on the latents of the text25c_20k SE2 (not trained further on data15)
lat ev15_frozen $PWD/runs/text25c_20k/ckpt_last.pt

# Stage 2: fine-tune SE2 encoder+decoder on data15; the 'done' marker is written only on success
if [ ! -f runs/ev15_ae/done ]; then
  echo "== fine-tune SE2 encoder+decoder $(date)"; mkdir -p runs/ev15_ae
  torchrun --standalone --nproc_per_node 4 scripts/train.py --data $D --out runs/ev15_ae --steps $AESTEPS \
    --eval_every 2000 --save_every 2000 2>&1 | filt | tee -a runs/ev15_ae/train.out && touch runs/ev15_ae/done
fi
[ -f runs/ev15_ae/done ] || { echo "Exp 2a failed"; exit 1; }

# Stage 3: DiT on the latents of the fine-tuned ev15_ae SE2
lat ev15_trained $PWD/runs/ev15_ae/ckpt_last.pt

# Stage 4: latent fit (2 test clips per class) for the three SE2 checkpoints
if [ ! -f runs/ev15_fit/metrics.json ] || ! grep -q '"trained"' runs/ev15_fit/metrics.json; then
  echo "== latent fit $(date)"
  CUDA_VISIBLE_DEVICES=0 python scripts/latent_fit.py --data $D --out runs/ev15_fit --per_class 2 \
    --models base=base,frozen=$PWD/runs/text25c_20k/ckpt_last.pt,trained=$PWD/runs/ev15_ae/ckpt_last.pt 2>&1 | filt
fi

# Stage 5: SE2's own text-conditioned sampler (2 and 4 steps, CFG 0 and 4)
if [ ! -f runs/ev15_ae/eval/metrics.json ]; then
  echo "== Exp-2a SE2 sampler eval $(date)"
  CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py --ckpt runs/ev15_ae/ckpt_last.pt --out runs/ev15_ae/eval --steps 2,4 --cfg 0,4 2>&1 | filt | tee runs/ev15_ae/eval.out
fi
echo "ALL_DONE $(date)"
