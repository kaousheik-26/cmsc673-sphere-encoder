#!/usr/bin/env bash
#SBATCH --job-name=intrinsics-traversal
#SBATCH --account=cbcb
#SBATCH --partition=cbcb
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00

# Run checkpoint traversals on an allocated GPU using the project's inference environment.
set -euo pipefail
if [[ $# -lt 4 ]]; then
    echo 'Usage: sbatch traverse.slurm PROJECT_ROOT CHECKPOINT OUTPUT_DIR IMAGE [IMAGE ...]'
    exit 2
fi
PROJECT_ROOT=$1
CHECKPOINT_PATH=$2
RESULT_DIR=$3
shift 3
cd "$PROJECT_ROOT"
# `experiments` now lives under 01_intrinsic/; `sphere` is importable from the cwd.
export PYTHONPATH="$PROJECT_ROOT/01_intrinsic${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$PROJECT_ROOT/hf-cache"
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
nvidia-smi
"$PROJECT_ROOT/.venv-gpu/bin/python" -m experiments.intrinsics.traverse \
    --checkpoint "$CHECKPOINT_PATH" --image "$@" --output-dir "$RESULT_DIR" \
    --encoder-from-checkpoint --seed 673 --dtype float32
