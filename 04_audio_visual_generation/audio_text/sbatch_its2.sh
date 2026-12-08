#!/bin/bash
#SBATCH --job-name=se2_its2
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=huge-long
#SBATCH --gres=gpu:rtxa6000:4
#SBATCH --time=0-14:00:00
#SBATCH --mem=120G
#SBATCH -c 15
#SBATCH -o /fs/gamma-projects/audio/kajayaku/sphere_encoder_2/se2_audio_text/logs/its2_%j.log
# Improving the images-that-sound canvas + final metrics. Stages skip when done; resubmit to resume.
# Needs its_data/ and runs/its_distill (sbatch_its.sh) and its_canvas.pt (its_canvas_pt.py).
# Usage: sbatch scripts/sbatch_its2.sh
#  GPU 0  A. sampling-only fixes on the current distilled DiT (proper / dual guidance, seam fix, best-of-n),
#            teacher scored with the same metrics                         -> runs/its_eval2/base
#         C. event-audio metrics (CLAP score, CLAP acc, FAD-CLAP)        -> runs/ev_metrics
#  GPU 1-3 B. fine-tune SE2 encoder+decoder on the teacher canvases      -> runs/its_ae
#            re-encode canvases, retrain the canvas DiT                   -> its_distill_data_ae, runs/its_distill_ae
#            evaluate it like A                                           -> runs/its_eval2/ae
# env.sh activates the venv and cd's to se2_audio_text (all paths below are relative to it)
source /fs/gamma-projects/audio/kajayaku/sphere_encoder_2/se2_audio_text/scripts/env.sh
set -o pipefail
# drop warning / download noise from the logs
filt() { grep --line-buffered -v -i "warn\|Loading weights\|Fetching\|WeightNorm"; }
# guidance configs for its_eval2.py (mode:scale[:image scale]; see its_eval2.py docstring)
CFGS="old:3,joint:3,joint:5,dual:3:3,dual:3:5,dual:3:8,dual:5:5"
echo "job $SLURM_JOB_ID on $(hostname) $(date)"
mkdir -p runs/its_eval2 runs/ev_metrics runs/its_ae runs/its_distill_ae

(  # ---------------- GPU 0 chain ----------------
  # A: evaluate the existing student (runs/its_distill) and score the teacher (writes the cached teacher npz)
  if ! grep -q EVAL2_DONE runs/its_eval2/base.out 2>/dev/null; then
    echo "== A. eval2 base $(date)"
    CUDA_VISIBLE_DEVICES=0 python scripts/its_eval2.py --run runs/its_distill --out runs/its_eval2/base --teacher --configs $CFGS 2>&1 | filt > runs/its_eval2/base.out
    grep -E "CFG|EVAL2_DONE|Traceback|Error" runs/its_eval2/base.out
  fi
  # C: CLAP / FAD-CLAP metrics for the event-class runs
  if ! grep -q EVM_DONE runs/ev_metrics/ev.out 2>/dev/null; then
    echo "== C. event audio metrics $(date)"
    CUDA_VISIBLE_DEVICES=0 python scripts/ev_metrics.py --out runs/ev_metrics 2>&1 | filt > runs/ev_metrics/ev.out
    grep -E "REAL|RECON|cfg|EVM_DONE|Traceback|Error" runs/ev_metrics/ev.out
  fi
  echo "GPU0_DONE $(date)"
) &
# PID of the GPU-0 chain, which runs in the background
G0=$!

# ---------------- GPU 1-3 chain ----------------
# B1: fine-tune SE2 (train.py canvas mode) on random 256x256 crops of the teacher canvases, from text25c_20k
if ! grep -q TRAIN_DONE runs/its_ae/train.out 2>/dev/null; then
  echo "== B1. SE2 fine-tune on canvases $(date)"
  CUDA_VISIBLE_DEVICES=1,2,3 torchrun --standalone --nproc_per_node 3 scripts/train.py --out runs/its_ae --canvas its_canvas.pt \
    --init runs/text25c_20k/ckpt_last.pt --steps 6000 --bs 16 --lr 5e-5 --enc_lr_scale 0.3 --eval_every 1000 --save_every 1000 \
    2>&1 | filt | tee -a runs/its_ae/train.out | grep -E "canvas mode|init|EVAL|TRAIN_DONE|Traceback|Error"
fi
# B2: re-encode the selected teacher canvases with the fine-tuned SE2
if [ ! -f its_distill_data_ae/distill.pt ]; then
  echo "== B2. distil prep on the canvas SE2 $(date)"
  CUDA_VISIBLE_DEVICES=1 python scripts/its_distill.py prep --ae runs/its_ae/ckpt_last.pt --data its_distill_data_ae 2>&1 | filt | tail -n 3
fi
# B3: retrain the canvas DiT on those latents
if ! grep -q TRAIN_DONE runs/its_distill_ae/train.out 2>/dev/null; then
  echo "== B3. distil train $(date)"
  CUDA_VISIBLE_DEVICES=1,2,3 torchrun --standalone --nproc_per_node 3 scripts/its_distill.py train --data its_distill_data_ae --out runs/its_distill_ae \
    2>&1 | filt | tee -a runs/its_distill_ae/train.out | grep -E "canvases|TRAIN_DONE|Error|Traceback|step\": [0-9]*000,"
fi
# B4: evaluate the new student like A (needs A's cached teacher embeddings, hence the wait)
if ! grep -q EVAL2_DONE runs/its_eval2/ae.out 2>/dev/null; then
  echo "== B4. eval2 canvas-SE2 student $(date)"
  wait $G0  # teacher scores (from A) are reused
  CUDA_VISIBLE_DEVICES=1 python scripts/its_eval2.py --run runs/its_distill_ae --out runs/its_eval2/ae --configs $CFGS 2>&1 | filt > runs/its_eval2/ae.out
  grep -E "CFG|EVAL2_DONE|Traceback|Error" runs/its_eval2/ae.out
fi
wait $G0
echo "ALL_DONE $(date)"
