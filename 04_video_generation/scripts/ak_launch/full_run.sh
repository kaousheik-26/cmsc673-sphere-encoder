#!/usr/bin/env bash
. ${SPHERE_ENV:-/datadrive/aryan/misc/sphere/env.sh}
cd $SPHERE_REPO  # repository root (workspace/ lives here); the trainers are in 04_video_generation/scripts
AK=${AK_DATA:-$SPHERE_STORE/datasets/animal_kingdom}
case $MODEL in
  pf)      TR=04_video_generation/scripts/train_ak_pf.py;      M="--depth 12 --param tangent --head_init normal --pix_frames 4 --w_mot 0.001 --w_traj 0.6" ;;
  pf_flow) TR=04_video_generation/scripts/train_ak_pf_flow.py; M="--depth 12 --head_init normal --pix_frames 4 --w_mot 0.001 --w_traj 0.6 --w_flow 1.0 --sample_steps 30 --guidance 1.5" ;;
  ar)      TR=04_video_generation/scripts/train_ak_ar.py;      M="--depth 6 --head_init normal --pix_frames 1 --w_mot 0.001 --w_traj 0.6" ;;
  ar_flow) TR=04_video_generation/scripts/train_ak_ar_flow.py; M="--depth 4 --head_depth 4 --pix_frames 1 --w_cons 0.001 --w_traj 0.6 --w_flow 1.0 --sample_steps 30 --guidance 1.5" ;;
  *) echo "MODEL must be pf, pf_flow, ar or ar_flow"; exit 1 ;;
esac
mkdir -p $OUT
export PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
env -u HF_TOKEN ${PIN-taskset -c 28-39 nice -n 10} $SPHERE_VENV/bin/torchrun --standalone --nproc_per_node=${NPROC:-1} $TR \
  --out $OUT --latent_dir $AK/se2_base256_fps8 --manifest $AK/se2_base256_fps8/manifest_final.csv \
  --frames_dir $AK/frames256_fps8 --videos_dir $AK/dataset \
  --dec_job sphere2-base-imagenet-256px --dec_ckpt ep0299.pth --dec_dev_dir workspace \
  --pix_last 1 --w_dir 0.2 --w_pix 1.0 --w_lat 0.1 \
  --width 768 --heads 12 --K 8 --lr 4e-4 --lr_head 4e-3 --lr_dec 1e-5 --warmup 500 \
  --batch_size ${BS:-24} --grad_accum ${GA:-4} --steps ${STEPS:-4500} --eval_every ${EVAL:-500} \
  --workers 8 --dec_sdpa sdpa --lpips_cl 1 --compile ${COMPILE:-2} --dec_act_ckpt 0 --eval_raw 0 --ckpt_minutes 10 \
  $M "$@" >> $OUT/train.log 2>&1
