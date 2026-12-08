#!/bin/bash
# Usage: bash scripts/run_eval.sh <run_name> [extra evaluate.py args]   e.g. bash scripts/run_eval.sh text25c_20k --steps 2,4
# evaluates runs/<run_name>/ckpt_last.pt with evaluate.py -> runs/<run_name>/eval/ (metrics.json, wav/, img/);
# env.sh activates the venv and cd's to se2_audio_text
source /fs/gamma-projects/audio/kajayaku/sphere_encoder_2/se2_audio_text/scripts/env.sh
# first argument = run name; the rest is passed through to evaluate.py
NAME=$1; shift
# warning lines are filtered out; the output is also saved to runs/<run_name>/eval.out
python scripts/evaluate.py --ckpt runs/$NAME/ckpt_last.pt --out runs/$NAME/eval "$@" 2>&1 | grep -v -i "warn" | tee runs/$NAME/eval.out
