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

## FrameFlow-PF (per-frame flow matching)

The generative counterpart of FrameNet-PF: same data, same SE2 latent space, same tangent-plane parameterisation and the
same jointly fine-tuned decoder, but frame k is **sampled** from (z0, k) by flow matching from pure noise instead of
regressed. One frame per row, independently per k (no joint clip model).

| Path | What |
|---|---|
| `spherevideo/frameflow_pf.py` | `FrameFlowPF`: the FrameNet-PF backbone with the noisy frame as extra input tokens; Heun + CFG sampler |
| `scripts/train_ak_pf_flow.py` | trainer (adapted copy of `train_ak_pf.py`: same data, decoder fine-tuning, DDP / multi-node, `--grad_accum`, `--compile`, `state.pt` resume, `--stop_at`, best / latest, `--sample_every_eval`) |
| `scripts/render_ak_pf_flow.py` | showcase strips with 3 fixed-seed samples per window (+ a samples x windows grid), diversity and best-of-n numbers |

### Design

- **Target** (tangent plane at z0, as FrameNet-PF): `y = log_z0(z_k) / s_k`, unit scale per horizon.
- **Source**: `x0 = sigma * P_z0(eps)`, `eps ~ N(0, I)`, projected onto the tangent at z0; per-element std ≈ sigma,
  matching y's ≈ 1 (`--sigma 1`). No frame-0 offset; independent per sampled frame.
- **Path**: `x_tau = (1 - tau) x0 + tau y` (tau = 0 noise, 1 data).
- **Network**: FrameNet-PF backbone (DiT-B-like, width 768, depth 12, heads 12, adaLN-Zero, qk-norm attention,
  N(0, 0.02) head). The 256 z0 tokens and the 256 x_tau tokens get separate input projections, the shared learned
  positions and separate learned type embeddings, and are **concatenated along the token axis (512 tokens)**. adaLN-Zero
  conditioning `c = MLP_k(sinusoid(k/T)) + MLP_tau(sinusoid(tau))`. The head reads the x_tau positions. ~133M params.
- **X-prediction**: the net outputs the clean tangent frame `y^`; velocity `v^ = (y^ - x_tau) / (1 - tau)`.
- **CFG**: with probability `--cond_drop 0.1` (per window) the z0 tokens are replaced by a learned null. The swap is a
  `torch.where` applied at every step, so the null parameter is always in the graph (no DDP unused-parameter issue).
- **tau**: logit-normal(`--tau_mean -0.5`, `--tau_std 1`) mixed with 15% uniform (`--tau_uniform 0.15`). With
  `--tau_shared 1` (default) all K frames of a window share one tau, so the trajectory term compares frames at the same
  noise level.

### Loss (all weights are flags)

| Term | Weight | Form |
|---|---|---|
| flow | `--w_flow 1.0` | `‖P(y^) − y‖² / max(1 − tau, --clamp 0.05)²`, per-element mean = velocity MSE `‖v^ − v‖²`, `v = y − x0`, clipped near tau = 1 |
| pixel | `--w_pix 1.0` × tau | L1 + LPIPS of the decoded x-prediction `exp_z0(s_k P(y^))` on P = 4 of the K = 8 frames |
| latent | `--w_lat 0.1` × tau | R4 SmoothL1(β 0.1) + per-token (1 − cos) on the x-prediction |
| trajectory | `--w_traj 0.6` × window mean tau | FrameNet-PF pairwise geodesic-angle-matrix term on {z0, x-predictions} |
| consistency | `--w_mot 0.001` × window mean tau | FrameNet-PF consistency term |

The FrameNet-PF terms are exactly those of `train_ak_pf.py`, evaluated on the x-prediction and weighted by tau
(`--aux_tau 0` turns the weighting off). They are skipped for CFG-dropped windows (`--aux_on_dropped 1` keeps them).
The log shows the weighted terms and the unweighted ones (`lpips_raw`, `lat_raw`, `xmse`), plus `tau` and `y_rms`.

### Sampling and validation

- Heun, `--sample_steps 50`, time grid `tau_i = (i/N)^2` (`--grid_power`; smaller steps near tau = 0), CFG
  `--guidance 1.5` (the conditional and null passes share one batch). The last interval is a single Euler step that
  lands exactly on the guided x-prediction. Then the exp map takes the sample to the sphere and the run's fine-tuned
  decoder decodes it.
- Validation (EMA net, current decoder): one sample per val window with a fixed per-window seed (`--eval_seed`;
  independent of world size and batch), then every FrameNet-PF metric (decoded LPIPS vs real, freeze / truth baselines,
  pixel and latent motion, step cosine, latent error, FD-DINO, ...). It also reports **diversity** (mean geodesic angle
  between 2 samples of the same window, on a 32-window subset, `--div_windows`; also relative to real motion) and
  **best-of-2 latent error** on the same subset.
- Selection: lowest val LPIPS among evals with pixel motion ≥ 0.5× real (`--motion_floor`), as FrameNet-PF.
- `--eval_raw` is **off** by default here; turning it on doubles the eval time.

### Cost (estimates, not yet measured)

- **Training step**: x_tau doubles the predictor's token count (256 → 512). The predictor's FLOPs roughly double
  (attention is a small part at 512 tokens), but the decoder + LPIPS cost is unchanged, so expect **~1.5–2× the
  FrameNet-PF step time** at the same batch. Rough guess for one H100 at 24 windows × 4 accumulation (global 96):
  ~2.5–3.5 s/step, i.e. ~10–15 h for 15k steps.
- **Validation**: Heun 50 + CFG is 99 × 2 network passes per frame. For 151 val windows plus 32 diversity samples ×
  32 frames, that is ~1.2M row passes at 512 tokens (≈ 1.8e17 FLOP), so roughly **10–20 min per eval on one H100**,
  plus ~1–2 min for the 20 sample strips. To make evals cheaper, use `--sample_steps 25`, `--guidance 1` (one pass per
  step), `--eval_every 2000`, `--val_max 64` or `--compile_eval 1`.
- **Memory**: the predictor's activations at 24 × 8 rows × 512 tokens are 4× FrameNet-PF's 12-window run. Expect
  roughly 60–75 GB at `--batch_size 24` (unmeasured). Fallbacks: `--batch_size 16 --grad_accum 6` (same global batch
  96). If that still does not fit, also add `--grad_ckpt 1`.

### Single H100

```
torchrun --standalone --nproc_per_node=1 scripts/train_ak_pf_flow.py --out runs/frameflow_pf_h100 \
  --latent_dir <.../se2_base256_fps8> --manifest <.../se2_base256_fps8/manifest_final.csv> \
  --frames_dir <.../frames256_fps8> \
  --dec_job sphere2-base-imagenet-256px --dec_ckpt ep0299.pth --dec_dev_dir workspace \
  --batch_size 24 --grad_accum 4 --steps 15000 --warmup 500 --eval_every 1000 \
  --lr 4e-4 --lr_head 4e-3 --lr_dec 1e-5 \
  --w_flow 1.0 --w_pix 1.0 --w_lat 0.1 --w_traj 0.6 --w_mot 0.001 --head_init normal \
  --sigma 1.0 --tau_mean -0.5 --tau_std 1.0 --tau_uniform 0.15 --tau_shared 1 --cond_drop 0.1 --clamp 0.05 \
  --sample_steps 50 --sampler heun --grid_power 2 --guidance 1.5 --div_windows 32 \
  --width 768 --depth 12 --heads 12 --K 8 --pix_frames 4 --workers 8 \
  --dec_sdpa sdpa --lpips_cl 1 --compile 2 \
  --sample_every_eval 1 --sample_out runs/frameflow_pf_h100/samples --ckpt_minutes 5
```

Memory fallback: replace `--batch_size 24 --grad_accum 4` with `--batch_size 16 --grad_accum 6`, and add
`--grad_ckpt 1` if needed. A quick smoke test first: the same command with `--out runs/ffpf_smoke --steps 40
--eval_every 20 --val_max 8 --div_windows 4 --sample_steps 4 --log_every 1` (with 8 val windows FD-DINO is skipped).

The per-eval sample strips need `--sample_showcase` (showcase.json) and/or `--sample_overfit_ref` (old_ref.json).
These are not in git; copy them over or point the flags at them. If neither is found, the strips are skipped with a
logged warning and training goes on. Re-running the same command resumes from `<out>/state.pt` (it will not resume a
FrameNet-PF `state.pt`).

Showcase (3 samples per window):

```
python scripts/render_ak_pf_flow.py --run runs/frameflow_pf_h100 --ckpt best --label best --n_samples 3
```
