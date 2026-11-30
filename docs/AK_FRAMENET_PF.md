# FrameNet-PF on Animal Kingdom (SE2 latent image-to-video)

Per-frame image-to-video in the SE2 sphere-encoder latent space: from frame 0's SE2 latent `z0` and a frame index
`k ∈ 1..32` (8 fps, 4 s), predict frame k's latent, map it onto the sphere (tangent at `z0` × `s_k`, exp map) and render
it with the SE2 decoder, which is fine-tuned jointly.

## Code

| Path | What |
|---|---|
| `spherevideo/framenet_pf.py` | the predictor (DiT-B-like: width 768, depth 12, heads 12, adaLN-Zero on k; 130.7M params) |
| `scripts/train_ak_pf.py` | trainer (DDP, multi-node via torchrun; losses, eval, best/latest checkpoints, resumable `state.pt`, `--sample_every_eval` renders) |
| `scripts/eval_ak_pf.py` | full val / one-time test evaluation (LPIPS/PSNR/SSIM, FD-DINO, latent error, motion, step cosine, per-horizon charts, videos) |
| `scripts/render_ak_pf_showcase.py` | showcase strips (train / test / val windows) |
| `scripts/ak_launch/` | cluster launch helpers used on UMIACS (SLURM `srun --overlap` on held jobs): `run1.sh` single node, `run2.sh` 2 nodes, `pf_baby.sh` auto-resume babysitter, `pf_launch_2node.sh` one-command 2-node start. Paths and job names are UMIACS-specific: edit them for another cluster. |
| `scripts/ak_*.py` | data pipeline (below) |
| `scripts/train_ak.py`, `scripts/eval_ak_test.py`, `spherevideo/frameflow.py`, `spherevideo/baselines.py` | earlier joint-clip FrameNet/FrameFlow; imported for shared data loading, metrics and the baseline rows |

## Data pipeline (Animal Kingdom video-grounding videos → SE2 latent cache)

1. `ak_probe.py` – ffprobe every video. 2. `ak_encode.py --rank r --world W` – 8 fps, centre crop, 256×256, frozen SE2
`sphere2-base-imagenet-256px` (ep0299) encoder → fp16 `rank{r}/latents.f16 [N,256,384]` + `rank{r}/index.json`.
3. `ak_scenecuts.py` (PySceneDetect), `ak_windowcuts.py` (latent-jump flags), `ak_jumpstats.py`. 4. `ak_manifest.py`
(33-frame windows, first 0.5 s skipped) → `ak_make_split.py` (seeded video-level split: train 15,222 clean 4 s samples;
val 151; test 150) → `manifest_final.csv`. 5. `ak_extract_frames.py` – JPEG cache of the stored frames for the pixel loss
(`ak_frames.load_window`). Cache size: ~240 GB latents + ~37 GB JPEGs.

## Recipe used for the 8-GPU run (2026-11-30)

```
--steps 27247 --warmup 500 --eval_every 1000 --lr 4e-4 --lr_head 4e-3 --lr_dec 1e-5
--w_pix 1.0 --w_lat 0.1 --w_traj 0.6 --w_mot 0.001 --param tangent --head_init normal
--width 768 --depth 12 --heads 12 --K 8 --pix_frames 4 --workers 4
--dec_sdpa sdpa --lpips_cl 1 --compile 2 --static_graph 1 --ddp_bf16 0
--sample_every_eval 1 --ckpt_minutes 5
```

12 samples (4 s windows) per GPU × K=8 frames (4 decoded for the pixel loss); global batch 96 on 8 GPUs.
Measured: 0.68 s/step on one A6000 at 12/GPU; 0.75 s/step on 8 GPUs across two nodes (24.8 GB peak per GPU).
Rough estimate for one 8×H100 SXM node: ~0.25–0.3 s/step, i.e. ~2.5–3 h for 30k steps incl. evals (unmeasured).

Single node, 8 GPUs (generic):

```
torchrun --standalone --nproc_per_node=8 scripts/train_ak_pf.py --out <run_dir> \
  --latent_dir <.../se2_base256_fps8> --frames_dir <.../frames256_fps8> <recipe flags above>
```

Check `scripts/train_ak_pf.py --help` for the data/decoder path flags (defaults point at the UMIACS paths).
SE2 weights: `workspace/experiments/sphere2-base-imagenet-256px/ckpt/ep0299.pth` (not in git).
