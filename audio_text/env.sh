# Sourced by every run script: environment for the se2_audio_text project.
# R = project dir (data*, runs, logs, hf cache, .venv); scripts are called as scripts/<name> from it.
R=/fs/gamma-projects/audio/kajayaku/sphere_encoder_2/se2_audio_text
# HF / torch caches inside the project, offline HF hub (models must already be cached),
# 3 OpenMP threads per process, unbuffered Python output for live logs
export HF_HOME=$R/hf TORCH_HOME=$R/torch_cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1
# use the project's uv virtualenv
export PATH=$R/.venv/bin:$PATH
# relative paths in all scripts (data/, runs/, logs/) are relative to R
cd $R
