#!/bin/bash
#SBATCH --job-name=se2_latent_fit
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=huge-long
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --mem=48G
#SBATCH -c 6
#SBATCH -o /fs/gamma-projects/audio/kajayaku/sphere_encoder_2/se2_audio_text/logs/latent_fit_%j.log
# Latent fit (latent_fit.py) with its defaults: data25, released SE2 vs. text25c_20k, 1000 Adam steps.
# env.sh activates the venv and cd's to se2_audio_text.
# Outputs: runs/latent_fit/{metrics.json, wav/}. Usage: sbatch scripts/sbatch_latent_fit.sh
source /fs/gamma-projects/audio/kajayaku/sphere_encoder_2/se2_audio_text/scripts/env.sh
set -o pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# 3-step smoke test first; abort if it fails, then delete its output
python scripts/latent_fit.py --steps 3 --out runs/latent_fit_smoke 2>&1 | grep -v -i warn | tail -n 6 || exit 1
rm -rf runs/latent_fit_smoke
# full run
python scripts/latent_fit.py --steps 1000 --out runs/latent_fit 2>&1 | grep -v -i warn
