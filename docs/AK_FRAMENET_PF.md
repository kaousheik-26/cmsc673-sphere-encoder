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

## FrameNet-AR (autoregressive next-frame regression)

The causal counterpart of FrameNet-PF: same data, same SE2 latent space, same tangent-plane parameterisation, same
jointly fine-tuned decoder and the same loss terms. Instead of predicting frame k from (z0, k) independently, one causal
space-time transformer reads the window frame by frame and predicts the **next** frame. At test time it is rolled out
autoregressively from z0 alone.

| Path | What |
|---|---|
| `spherevideo/framenet_ar.py` | `FrameNetAR`: causal factorised space-time transformer, KV-cached `rollout`, `selfcheck` (causality + cache equivalence); 174.7M params at the default width 768 / 8 block pairs |
| `scripts/train_ak_ar.py` | trainer (adapted copy of `train_ak_pf.py`: same data, decoder fine-tuning, DDP, `--grad_accum`, `--compile`, `state.pt` resume, `--stop_at`, best / latest, `--sample_every_eval`) |

### Design

- **Frames as tangents at z0**: `y_t = log_z0(z_t) / s_t` for t = 1..32 (unit scale per horizon, as FrameNet-PF).
- **Sequence**: positions 0..31, each a frame of 256 tokens (no patchify). Position 0 = z0's own tokens (projection
  `inp0`); position t ≥ 1 = the context tangent `y_t` (projection `inp`). Learned token-position (`pos_s`) and
  frame-position (`pos_t`) embeddings.
- **Output**: position t gives the x-prediction of the next frame, `y^_{t+1}` (head N(0, 0.02)). It maps back to the
  sphere with `z^_{t+1} = exp_z0(s_{t+1} P_z0(y^))`.
- **Backbone**: 8 pairs of (spatial, temporal) adaLN-Zero blocks (`--depth 8`), width 768, 12 heads, qk-norm SDPA, MLP
  ratio 4. Spatial blocks attend over the 256 tokens of one frame. Temporal blocks attend over the frames at one token
  position with a **causal mask** (`is_causal`, lower triangular), so position t sees positions 0..t only.
  Conditioning per frame: `c_t = MLP(sinusoid(t/T)) + MLP(sinusoid(sigma/0.3))`, where sigma is the window's
  context-noise std (`--ctx_noise_cond 1`). Nothing else mixes frames (LayerNorm, MLP and head work per token), so the
  output at t depends only on inputs 0..t.
- **Start-up check**: `FrameNetAR.selfcheck` runs before training (`--selfcheck 1`). It works on a copy of the net with
  its zero-init modulations randomised, in fp32 with TF32 off, and checks two things. (a) Changing the inputs at
  positions ≥ t0 leaves the outputs before t0 unchanged. (b) A step-by-step pass gives the same outputs as the one-pass
  teacher-forced forward, both with the KV cache and with prefix recompute. It raises on failure. A tiny CPU version:
  `python -m spherevideo.framenet_ar`.

### Training

- **Teacher forcing**: one pass per window predicts all 32 targets. The context is the real frames 1..31 (z0 is always
  clean).
- **Context noise** (`--ctx_noise 0.3`): each window draws `sigma ~ U[0, 0.3]`. The context tangents get
  `+ sigma * P_z0(eps)`, and sigma is also an input to the net. This reduces exposure bias: at test time the context is
  the model's own predictions. `--ctx_noise 0` turns it off.
- **Scheduled sampling** (`--ss_prob`, default 0 = off): first a no-grad teacher-forced pass on the clean context. Then
  each context frame is replaced, with probability p, by that pass's own detached prediction `P_z0(y^_t)`, before the
  noise is added. This costs about one extra forward pass.

### Loss (all weights are flags)

| Term | Weight | Over |
|---|---|---|
| pixel L1 + LPIPS of the decoded `z^` | `--w_pix 1.0` | P = 4 target frames per window (`--pix_frames`, one per block of 8) |
| latent R4: SmoothL1(β 0.1) + per-token (1 − cos) | `--w_lat 0.1` | all 32 targets |
| trajectory: pairwise geodesic-angle matrix of {z0, z^_k1..z^_kK} vs real, / mean real angle² | `--w_traj 0.6` | K = 8 targets (`--K`, one per block of 4) + z0 |
| consistency `‖e_k − e_{k−1}‖²`, `e = s_k (P(y^) − y) / mean(s)` | `--w_mot 0.001` | all 32 consecutive targets |

The log also shows `tf_err_deg` (teacher-forced next-frame latent error), `ctx_sigma` and `ss_frac`.

### Inference and validation

- `rollout` (also exposed as `sample`) generates frames 1..32 one at a time. The fed-back context of frame t is
  `P_z0(y^_t)`, which is the exact tangent of the generated frame. The temporal blocks reuse cached keys / values, so a
  whole rollout costs about one teacher-forced pass. `--kv_cache 0` recomputes the prefix instead (~16× slower).
  `--rollout_sigma` (default 0) sets the context-noise level used at inference.
- Validation (EMA net and the current decoder; also the raw net with `--eval_raw 1`) covers the 151 val windows. It
  reports every FrameNet-PF metric, all computed on the **autoregressive rollout**, plus `lat_err_k` (per-horizon
  latent error, which shows drift). It also reports, as diagnostics, `tf_err_deg` / `tf_err_k` (teacher-forced
  next-frame error) next to `copy_err_deg` (copying the previous real frame). Selection rule, checkpoints and
  `--sample_every_eval` strips are as in FrameNet-PF. Sample strips default to `_setup/ucf/page/videos_ak/ar8`, so the
  PF strips are not overwritten.
- Checkpoints are tagged `"model": "framenet_ar"` with an `arch` dict. `eval_ak_pf.py` and
  `render_ak_pf_showcase.py` accept FrameNet-PF checkpoints only.

### Cost (estimates, not yet measured)

- **Predictor**: 32 × 256 = 8192 tokens per window, through 16 blocks of 174.7M params. That is ≈ 9 TFLOP per window
  for forward + backward, about 5× FrameNet-PF's per-window predictor cost (FrameNet-PF uses K = 8 frames). Decoder and
  LPIPS cost is unchanged (4 frames per window).
- **Step time on one H100** at global batch 96: about 3.5–4.5 s/step (+~25% with `--ss_prob > 0`). That is ~15–19 h
  for 15k steps, plus evals. Each run resumes from `state.pt` across 12 h allocations (`--stop_at` or the SLURM end time).
- **Memory without `--grad_ckpt`**: ≈ 7–8 GB of activations per window plus ≈ 6 GB of static state (net + AdamW + EMA +
  decoder + LPIPS / DINO). Estimates by batch size:

  | Batch size | Estimated memory |
  |---|---|
  | `--batch_size 6` | ≈ 50 GB (recommended) |
  | `--batch_size 8` | ≈ 65–70 GB (tight) |

  With `--grad_ckpt 1` the activations drop to ≈ 2 GB per window, at about +30% predictor time.
- **Eval**: the rollout itself is cheap. The cost is dominated by decoding 2 × 33 frames per window, as in FrameNet-PF,
  plus one teacher-forced pass. `--eval_raw 0` halves the eval time.

### Single H100

Global batch = 6 × 16 = 96 windows:

```
torchrun --standalone --nproc_per_node=1 scripts/train_ak_ar.py --out runs/framenet_ar_h100 \
  --latent_dir <.../se2_base256_fps8> --manifest <.../se2_base256_fps8/manifest_final.csv> \
  --frames_dir <.../frames256_fps8> \
  --dec_job sphere2-base-imagenet-256px --dec_ckpt ep0299.pth --dec_dev_dir workspace \
  --batch_size 6 --grad_accum 16 --steps 15000 --warmup 500 --eval_every 1000 \
  --lr 4e-4 --lr_head 4e-3 --lr_dec 1e-5 \
  --w_pix 1.0 --w_lat 0.1 --w_traj 0.6 --w_mot 0.001 --head_init normal \
  --ctx_noise 0.3 --ctx_noise_cond 1 --ss_prob 0 --rollout_sigma 0 \
  --width 768 --depth 8 --heads 12 --K 8 --pix_frames 4 --workers 8 \
  --dec_sdpa sdpa --lpips_cl 1 --compile 2 \
  --sample_every_eval 1 --sample_out runs/framenet_ar_h100/samples --ckpt_minutes 5
```

Memory fallbacks, in order:

1. `--batch_size 4 --grad_accum 24`.
2. `--batch_size 8 --grad_accum 12 --grad_ckpt 1`.
3. `--batch_size 4 --grad_accum 24 --grad_ckpt 1`.

If `peak_gib` at the first log line is under ~45 GB, `--batch_size 8 --grad_accum 12` is worth a try. `--steps 27247`
gives FrameNet-PF parity (same number of windows seen).

Smoke test first: the same command with `--out runs/ar_smoke --steps 40 --eval_every 20 --val_max 8 --log_every 1`. On
UMIACS, `SCRIPT=scripts/train_ak_ar.py scripts/ak_launch/run1.sh ...` launches it on a held job. Re-running the same
command resumes from `<out>/state.pt`.

## FrameFlow-AR (VIBE-style)

An autoregressive **generative** model: a causal planner reads frames 0..t, and a small local flow-matching
transformer (the "LocDiT" head) generates frame t+1 from noise, conditioned on the planner's context. This is the
design of the user's VIBE music model (a causal LM over latent patches + LocDiT), with **video frames** as the
autoregressive steps instead of audio patches. Data, latent space, tangent parameterisation, decoder fine-tuning and
validation metrics are those of FrameNet-PF.

| Path | What |
|---|---|
| `spherevideo/frameflow_ar.py` | `FrameFlowAR` = `Planner` (causal factorised space-time transformer, KV-cached `step`) + optional `FSQ` + `LocalHead` (LocDiT-style DiT); `train_rows` (teacher-forced head rows), `sample` (AR rollout, Heun + CFG); `python -m spherevideo.frameflow_ar` runs a CPU self-test (causality, KV cache == full forward, every parameter gets a gradient, cached and uncached rollouts agree) |
| `scripts/train_ak_ar_flow.py` | trainer (adapted copy of `train_ak_pf.py`: same data, decoder fine-tuning, DDP, `--grad_accum`, `--compile`, `state.pt` resume, `--stop_at`, best / latest, `--sample_every_eval`) |

### What was taken from VIBE (`/fs/gamma-projects/audio/aryanvib/vibe`)

| VIBE | Where in VIBE | Here |
|---|---|---|
| Causal planner LM over latent patches; its hidden state at position t−1 (shifted by one) conditions the generation of patch t | `src/model/vibe_v2m.py`, `VIBEVideo2Music.forward` (`lm_hidden = F.pad(enc_outputs[:, :-1], ...)`) | `Planner`: context `c_t` from frames 0..t generates frame t+1 |
| LocDiT: a small bidirectional transformer over one patch. Inputs: noisy patch, previous patch (`cond`), and planner vector `mu` + time embedding. Velocity is read at the noisy-patch positions | `src/modules/locdit/local_dit.py`, `VIBELocDiT.forward` | `LocalHead`: 256 noisy tokens of frame t+1. Inputs: previous frame, planner context and embeddings of tau and frame index |
| The previous patch is a head input, and the generated patch is fed back to the planner and to the next head call | `vibe_v2m.py`: `feat_cond` in `forward`; `prefix_feat_cond = pred_feat` in `_inference` | `prev` input; the generated `y_{t+1}` is the next planner step's input |
| Flow loss: velocity MSE, `v = noise − data` on a straight path | `src/modules/locdit/unified_cfm.py`, `UnifiedCFM.compute_loss` | velocity MSE with `v = y − x0` (mirrored time convention, below) |
| Logit-normal time sampling (`t_scheduler="log-norm"`, mean −0.4, std 1) | `unified_cfm.py`, `sample_r_t` | logit-normal + 15% uniform (`--tau_mean/--tau_std/--tau_uniform`) |
| CFG training: drop the planner conditioning `mu` with p = 0.1 (`training_cfg_rate`). Inference: conditional and unconditional passes in one batch, `cfg_value` | `unified_cfm.py`, `compute_loss`, `solve_euler` | `--cond_drop 0.1` (learned null tokens, not zeros), `--guidance 1.5` |
| CFG-Zero* (optimised unconditional scale, zero velocity for the first ~4% of steps) | `unified_cfm.py`, `optimized_scale`, `solve_euler` | `--cfg_zero_star 1` (off by default) |
| Noise augmentation of the conditioning (previous) patch (`noise_cond_prob_range`, `noise_cond_scale`; off in the released config class) | `unified_cfm.py`, `CfmConfig`, `compute_loss` | context noise on the planner inputs and on the head's previous frame (`--ctx_noise_p 0.5 --ctx_noise_max 0.3`); the level also conditions the planner |
| FSQ bottleneck (tanh, round to ±9 levels, straight-through) on the planner output | `src/modules/layers/scalar_quantization_layer.py`; applied in `vibe_v2m.py` | `FSQ`, opt-in with `--ctx_fsq 256` (off by default) |
| Inference: planner KV cache (`forward_step`), one LocDiT solve per patch | `vibe_v2m.py`, `_inference` | `Planner.step` with a per-temporal-block KV cache, then one Heun solve per frame |
| Sway sampling (steps concentrated at the noise end) | `unified_cfm.py`, `UnifiedCFM.forward` | front-loaded grid `tau_i = (i/N)^2` (`--grid_power`) |

Not taken:

- The local encoder (`src/modules/locenc/local_encoder.py`) that compresses a patch to one vector. Our planner works
  on all 256 tokens per frame, with `--patch 2` as the cheaper option.
- The residual acoustic LM "RITE" (`vibe_v2m.py`, `self.rite`). The head's previous-frame input carries the fine
  detail instead.
- Depth-wise semantic routing (`local_dit.py`, `routing_weights`).
- The stop head (windows have a fixed length).
- Mean-flow mode (`dit_mean_mode`).

The time convention is mirrored. VIBE uses t = 1 for noise; here tau = 0 is noise and tau = 1 is data, as in
FrameFlow. So VIBE's log-norm(−0.4) corresponds to `--tau_mean 0.4` here. The default −0.5 (from the FrameFlow-PF
recipe) puts more weight on the noisy end.

### Design

- **Representation**: `y_t = log_z0(z_t) / s_t` (unit scale per horizon), as FrameNet-PF / FrameFlow-PF.
- **Planner**: positions 0..31, each a frame of 256 tokens (`--patch 2`: 64 tokens of 2×2). Frame 0 = z0 via its own
  projection `inp_z0`. Frames 1..31 = `y_t` via `inp_y`. Learned spatial and frame positions.
  - `--depth 8` pairs of adaLN-Zero blocks, width 768, 12 heads, qk-norm. Spatial blocks attend within a frame;
    temporal blocks attend across frames at one token position with a **causal mask**.
  - adaLN conditioning is **per frame**: `MLP(sinusoid(t/T)) + MLP(sinusoid(sigma_ctx))`.
  - Output: adaLN norm + linear → per-token context `c_t` [256, 768]. Optional FSQ bottleneck.
  - Only frames 0..31 enter the planner (frame 32 is never context). `c_t` depends on frames ≤ t only.
- **Head (LocDiT)**: 6 adaLN-Zero blocks (`spherevideo.framenet_pf.Block`), width 768, 12 heads, over the 256 tokens
  of frame t+1.
  - Tokens: `inp_x(x_tau) + inp_prev(prev) + inp_c(c_t) + pos`. `prev` is frame t rescaled to frame t+1's units
    (`y_t · s_t / s_{t+1}`), so "copy the previous frame" is the identity; for t = 0, `prev = y_0 = 0`.
  - adaLN conditioning: `MLP(tau) + MLP((t+1)/T) + Linear(mean_tokens inp_c(c_t))`. The last term plays the role of
    VIBE's `mu + t` token.
  - Output layer zero-initialised (`--head_init zero`).
- **Prediction** (`--pred`):
  - `x` (default): `y^ = prev + head(...)` (`--head_residual 1`), projected to the tangent at z0, and
    `v^ = (y^ − x_tau) / max(1 − tau, 0.05)` (`--xclamp`). At init this is the "freeze" predictor.
  - `v`: the head outputs `v^` (VIBE's target), and `y^ = x_tau + (1 − tau) v^`.
- **Flow**: `x0 = P_z0(eps)`, `eps ~ N(0, I)` (sigma 1; y is ≈ unit RMS per element), and
  `x_tau = (1 − tau) x0 + tau y_{t+1}`. tau ~ logit-normal(−0.5, 1), with 15% of rows uniform. Every target frame of a
  window is used, with `--head_repeats 2` independent (tau, x0) draws per frame (MAR / DAR "diffusion batch multiplier",
  which amortises the planner pass). `--head_frames 16` uses one random frame per pair instead of all 32.
- **CFG**: per head row, with p = `--cond_drop 0.1`, `c_t` is replaced by learned null tokens (`torch.where` at every
  step, so the null is always in the graph). The previous frame is kept, as in VIBE.
- **Teacher forcing + context noise**: with p = 0.5 a window's context frames 1..31 get `+ sigma P_z0(eps)` with
  `sigma ~ U(0, 0.3)`. The same noised frames feed the planner and the head's `prev`, and sigma is a planner input.
  At inference, sigma = `--infer_ctx_noise` (default 0).

### Loss (all weights are flags)

All auxiliary terms use the head's one-step clean estimate `y^` of each row, mapped to the sphere as
`z^ = exp_z0(s_{t+1} y^)`. They are weighted by `w = tau^--aux_tau_pow` (default tau) and normalised by the sum of
weights.

| Term | Weight | Over |
|---|---|---|
| flow: velocity MSE `‖v^ − v‖²`, `v = y − x0`. For x-pred both sides use the clamped denominator, so the loss is `‖y^ − y‖² / max(1 − tau, 0.05)²` | `--w_flow 1.0` | all head rows (H × R per window), unweighted |
| pixel: L1 + LPIPS of `D(z^)` vs the real frame, through the jointly fine-tuned decoder | `--w_pix 1.0` | P = 4 frames per window (`--pix_frames`, stratified over the H), repeat 0 |
| latent R4: SmoothL1(β 0.1) + per-token (1 − cos) | `--w_lat 0.1` | all head rows |
| trajectory: pairwise geodesic-angle matrix of {z0, z^_k1..z^_kK} vs real, / mean real angle² (floor s_1). Pair weight min(w_i, w_j), with w = 1 for z0 | `--w_traj 0.6` | K = 8 frames per window (`--K`), repeat 0 |
| consistency `‖e_k − e_{k−1}‖²`, `e = s_k (y^ − y) / mean(s)`. Weight min(w_k, w_{k−1}) | `--w_cons 0.001` | the H consecutive target frames, repeat 0 |

LRs: planner (+ FSQ) `--lr 4e-4`, LocDiT body `--lr_locdit 4e-4`, LocDiT output layer `--lr_head 4e-3`, decoder
`--lr_dec 1e-5`. AdamW (0.9, 0.95), wd 0.05 (none on biases, norms, positions or null tokens), cosine schedule after
`--warmup 500`. EMA 0.999, grad clip 1.0 (net and decoder separately).

Parameters at the defaults (counted by hand from the module definitions; the run logs the exact numbers):

| Part | Parameters |
|---|---|
| planner | ≈ 175.0M (178.4M with `--patch 2`) |
| head | ≈ 69.8M |
| total | ≈ 244.8M |

### Inference and validation

- **Rollout**: for t = 0..31:
  1. Planner step on frame t (KV cache: a temporal block's query attends to cached keys / values of frames < t)
     → `c_t`.
  2. Heun with 30 steps (`--sample_steps`) on the grid `(i/30)^2` from fresh noise, with CFG
     (`--guidance 1.5`; the conditional and null passes share one batch). The last interval is an Euler step that lands
     on the guided x-prediction. This gives `y_{t+1}`, which is appended.

  Then `z_k = exp_z0(s_k y_k)` and the decoder decodes. `--kv_cache 0` recomputes the prefix instead (for checking).
- **Validation** (EMA model, current decoder, every `--eval_every 1000`): the AR rollout of all 32 frames of the 151 val
  windows, with one sample and a fixed per-window seed (`--eval_seed`, independent of world size and batch). It reports
  every FrameNet-PF metric, plus **diversity**:
  - `div_deg` / `div_deg_k`: mean geodesic angle between the first sample and a second sample with a different fixed
    seed, on the first 32 windows (`--div_windows`).
  - `div_rel`: the same, relative to the real angle from frame 0.

  Selection, checkpoints (`"model": "frameflow_ar"`) and `--sample_every_eval` strips (one sample per window, default
  `_setup/ucf/page/videos_ak/ar_flow`) work as in FrameNet-PF. `--eval_raw` is off by default (it would double the
  rollout time).

### Cost (estimates, not measured)

- **Step**: forward + backward with activation checkpointing (on by default) costs ≈ 8 TFLOP per window for the
  planner (32 × 256 tokens, 16 blocks) and ≈ 6 TFLOP for the head (64 rows × 256 tokens, 6 blocks). The decoder and
  LPIPS cost is that of FrameNet-PF (4 frames per window). Rough guess for one H100 at global batch 96: **~5–7 s/step**,
  so 15k steps ≈ 21–29 h, run across several 12 h allocations with resume. Faster options:
  - `--patch 2`: planner ≈ 4× cheaper.
  - `--head_frames 16` or `--head_repeats 1`: head ≈ 2× cheaper.

  Together these give ≈ 2.5–3× faster steps.
- **Memory** (with `--grad_ckpt 1`): ≈ 2 GB of activations per window plus ≈ 8 GB static. Estimates:

  | Batch size | Estimated memory |
  |---|---|
  | `--batch_size 8` | ≈ 25–35 GB |
  | `--batch_size 16` | ≈ 45–60 GB |
- **Eval**: per frame and window, 59 head passes × 2 (CFG) at 256 tokens. That is ≈ 0.7M head-row passes for 151 + 32
  windows, plus decoding as in FrameNet-PF: roughly 5–10 min per eval on one H100. To make evals cheaper, use
  `--sample_steps 15`, `--guidance 1`, `--val_max 64` or `--eval_every 2000`.

### Single H100

Global batch = 8 × 12 = 96 windows:

```
python -m spherevideo.frameflow_ar          # CPU self-test, prints "selftest ok" twice
torchrun --standalone --nproc_per_node=1 scripts/train_ak_ar_flow.py --out runs/frameflow_ar_h100 \
  --latent_dir <.../se2_base256_fps8> --manifest <.../se2_base256_fps8/manifest_final.csv> \
  --frames_dir <.../frames256_fps8> \
  --dec_job sphere2-base-imagenet-256px --dec_ckpt ep0299.pth --dec_dev_dir workspace \
  --batch_size 8 --grad_accum 12 --steps 15000 --warmup 500 --eval_every 1000 \
  --lr 4e-4 --lr_locdit 4e-4 --lr_head 4e-3 --lr_dec 1e-5 \
  --width 768 --depth 8 --heads 12 --patch 1 --head_width 768 --head_depth 6 --head_heads 12 \
  --pred x --head_residual 1 --head_init zero --head_repeats 2 --head_frames 0 \
  --tau_mean -0.5 --tau_std 1.0 --tau_uniform 0.15 --cond_drop 0.1 --ctx_noise_p 0.5 --ctx_noise_max 0.3 \
  --w_flow 1.0 --w_pix 1.0 --w_lat 0.1 --w_traj 0.6 --w_cons 0.001 --K 8 --pix_frames 4 \
  --sample_steps 30 --sampler heun --grid_power 2 --guidance 1.5 --div_windows 32 \
  --grad_ckpt 1 --dec_sdpa sdpa --lpips_cl 1 --workers 8 \
  --sample_every_eval 1 --sample_out runs/frameflow_ar_h100/samples --ckpt_minutes 5
```

If `peak_gib` in the first log lines is under ~40 GB, `--batch_size 16 --grad_accum 6` is worth a try.

Memory fallbacks, in order:

1. `--batch_size 4 --grad_accum 24`.
2. `--batch_size 4 --grad_accum 24 --head_frames 16`.
3. `--batch_size 2 --grad_accum 48`.

`--compile 1` (planner and head blocks) / `2` (+ decoder blocks) is optional and untested for this model.

Smoke test first: the same command with `--out runs/ar_flow_smoke --steps 40 --eval_every 20 --val_max 8
--div_windows 4 --sample_steps 4 --log_every 1` (with 8 val windows FD-DINO is skipped). Re-running the same command
resumes from `<out>/state.pt`.
