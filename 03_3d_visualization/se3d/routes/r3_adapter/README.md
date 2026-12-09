# One image to 3D object: a camera adapter on the SE2 latent

Given **one photo of an object**, this package shows the object from any other camera and
builds a 3D model of it. A frozen **Sphere Encoder 2 (SE2)** turns the photo into a latent; a
small camera-conditioned transformer (the **adapter**, 60.6M parameters) moves that latent to a
new camera; the frozen SE2 decoder renders the new view. A 3D Gaussian splat fitted to the
generated views gives a smooth, 3D-consistent orbit video.

Only the adapter is trained. The SE2 encoder and decoder are never changed.

Result videos: [`../../results/one_image_to_3d/`](../../results/one_image_to_3d/)

## Method

```
photo x_src ──► SE2 encoder E ──► tokens z_src [16x16 x 384]
                                       │
   source camera, target cameras ──►  adapter T_theta (transformer, PRoPE + Plucker rays)
                                       │
                                       ▼
                              tokens z_tgt per target camera
                                       │
           SE2 decoder D( rotate(F(z_tgt), e, alpha) )   (F = projection to SE2's sphere)
                                       │
                                       ▼
                     new views ──► (optional) Gaussian splat ──► 360-degree video
```

- **Tokens.** SE2 encodes a 256x256 image to a 16x16 grid of 384-d DINOv3 tokens. The adapter
  predicts the token grid of the target view.
- **Adapter** (`model.LatentAdapter`, width 640, depth 12, 10 heads). One sequence holds the
  source tokens and one learned query token per target patch. Every token also gets the
  Plucker rays of its 16x16-pixel patch, so it knows where it looks. Attention uses PRoPE: half
  of each head is multiplied by the 4x4 camera projection matrix of its view, so attention
  scores depend only on the relative pose of two views (the result does not change when the
  whole world moves). The other half uses a 2D rotary embedding of the patch position.
- **Identity start.** The output head starts at zero and adds a residual to the source token
  at the same grid position. At step 0 the adapter returns the source tokens unchanged
  ("copy the photo"), and training learns only the change.
- **Cameras.** All cameras are expressed relative to the source camera (its pose becomes the
  identity). The best checkpoint uses `--cam_norm src_dist`: translations are scaled so the
  source camera is at distance 1 from the object centre. This needs nothing that a user with
  one photo does not have.
- **Training, stage 1 (latent).** The adapter predicts the target's own encoder tokens
  E(x_tgt). Loss = SmoothL1 (beta 0.1) + (1 - cosine), per token.
- **Training, stage 2 (image).** Starting from stage 1, the prediction is also decoded by the
  frozen SE2 decoder at a random angle alpha in [0, 40] degrees toward a noise point shared by
  the views of one object, and compared to the true image with LPIPS-VGG + L1.
  Loss = 0.3 x token loss + 3.0 x image loss.
- **Inference.** Decode at alpha = 10 degrees toward one fixed noise point for all views
  (`--alpha 10`); a small angle lets the decoder clean up the prediction.
- **3D model** (`orbit_gs.py`). Generate 360 views on 5 elevation rings, fit a Gaussian splat
  to them (initialised from their visual hull, no ground truth), and render a smooth path.

## Files

| File | What it does |
|---|---|
| `model.py` | Adapter networks: `LatentAdapter` (PRoPE transformer, used for all results), `LatentMLP` (small MLP / MLP-Mixer ablation), `build_adapter` (network from a config dict), `load_train_args` (reads the `config.json` next to a checkpoint). |
| `data.py` | `ObjaverseViews` dataset (S source + T target views of one object), camera normalisation (`camera_scale`, `normalise_cameras`), image loading on white, `held_out_views`, `list_objects`. |
| `train.py` | Stage-1 / stage-2 training with validation, best-checkpoint selection and preemption-safe resume. |
| `eval.py` | Per-object evaluation on held-out views (index % 7 == 3) with several decoding variants, copy-source baseline and the SE2 reconstruction ceiling. |
| `orbit.py` | One photo to a 24-view orbit, scored against the true GSO mesh (camera normalisation read from the checkpoint's `config.json`). Also holds `predict_views`, shared with `orbit_gs.py`. |
| `orbit_gs.py` | One photo to generated views, Gaussian splat and a 360-degree video, scored against the true GSO mesh. Produces the results below. |
| `__init__.py` | Package description. |

## Data

All paths are on the cluster. Every object folder has `NN.png` (RGBA, 256x256) and
`cameras.json` (OpenCV `w2c` per frame and pinhole `K`).

| Data | Path | Made by |
|---|---|---|
| Training list (14,359 entries) | `/fs/nexus-scratch/vinayakg/se3d/data/r3_mix10k_gso3_list.txt` | absolute folder paths, one per line |
| - Objaverse (CC-BY) renders, 9,991 objects | `/fs/nexus-scratch/vinayakg/se3d/data/objaverse_ccby/` | `se3d/data/prep_objaverse.py` |
| - GSO training renders: 728 objects x 2 camera sets (`sd`, `sv`), each listed 3 times = 4,368 entries | `/fs/nexus-scratch/vinayakg/se3d/data/gso_train_renders/` | `se3d/data/render_train_views.py` |
| Validation during training: 10 GSO30 objects, 32-camera ring | `/fs/nexus-scratch/vinayakg/se3d/data/gso_renders/ring32/` | `se3d/data/render_gso.py` |
| Test: 100 held-out GSO objects (SEVA GSO-300 split), 32-camera ring | `/fs/nexus-scratch/vinayakg/se3d/data/gso_renders/ring32_gso300/` | `se3d/data/render_gso.py --gso300` |
| Ground-truth meshes for the test videos | `/fs/nexus-scratch/vinayakg/se3d/data/gso_raw/` | GSO download |

The GSO training objects exclude GSO30 and the SEVA GSO-300 split, so no test object is seen
in training. SE2 weights are loaded by `se3d/se2/wrapper.py` (model `large-fdlite-256`).

## User guide

Run everything from `03_3d_visualization/` with the project environment:

```bash
cd <repo root>/03_3d_visualization
PY=/fs/nexus-scratch/vinayakg/se3d/envs/se3d/bin/python
D=/fs/nexus-scratch/vinayakg/se3d/data
CK=/fs/nexus-scratch/vinayakg/se3d/ckpt
VAL="--val_root $D/gso_renders/ring32 --val_objects alarm backpack bell blocks chicken cream elephant grandfather grandmother hat"
```

Every script needs one CUDA GPU. Every script prints its options with `--help`.

### Train, stage 1 (latent loss)

```bash
$PY -m se3d.routes.r3_adapter.train --root $D --train_list $D/r3_mix10k_gso3_list.txt --all_views \
    --n_val 0 --cam_norm src_dist --width 640 --depth 12 --heads 10 \
    --stage 1 --steps 200000 --batch 8 --lr 2e-4 --val_every 5000 $VAL \
    --save_best --resume --out $CK/BEST_adapter60M_s1
```

### Train, stage 2 (latent + image loss)

```bash
$PY -m se3d.routes.r3_adapter.train --root $D --train_list $D/r3_mix10k_gso3_list.txt --all_views \
    --n_val 0 --cam_norm src_dist --width 640 --depth 12 --heads 10 \
    --stage 2 --init $CK/BEST_adapter60M_s1/adapter_best.pt \
    --steps 60000 --batch 4 --lr 1e-4 --tok_weight 0.3 --img_weight 3.0 --val_alphas 0 10 20 \
    --val_every 2000 $VAL --save_best --resume --out $CK/BEST_adapter60M_s2
```

These are the exact settings of the best checkpoint (recorded in each run's `config.json`).
With `--resume` a preempted job continues from `<out>/resume.pt`. The run folder gets
`adapter_best.pt` (lowest validation LPIPS on the unseen objects), `adapter_last.pt`,
`best.json`, `val_history.json` and validation image grids.

### Evaluate on the 100 held-out GSO objects (videos + metrics)

```bash
mkdir -p results/r3_gso300
for o in $(ls $D/gso_renders/ring32_gso300); do
  $PY -m se3d.routes.r3_adapter.orbit_gs --root $D/gso_renders/ring32_gso300 --object $o \
      --adapter $CK/BEST_adapter60M_s2/adapter_best.pt \
      --sh_degree 0 --rings -5 10 25 40 55 --az_step 5 --gs_iters 6000 --gs_lpips 0.2 \
      --out results/r3_gso300/$o
done
```

Each object gives `<object>.mp4` (input photo | true view | ours direct | ours splat),
`<object>.json` (metrics of `direct`, `gs` and `copy_input` over the 120-frame path) and
`<object>.png`. To average the metrics:

```bash
$PY -c "import glob,json,numpy as np; J=[json.load(open(f))['metrics'] for f in glob.glob('results/r3_gso300/*.json')]; print(len(J), {m:{k:round(np.mean([j[m][k] for j in J]),3) for k in ('psnr','ssim','lpips')} for m in J[0]})"
```

### Other tools

```bash
# held-out views (index % 7 == 3) of one object, many decoding variants
$PY -m se3d.routes.r3_adapter.eval --root $D/gso_renders/ring32 --object alarm \
    --adapter $CK/BEST_adapter60M_s2/adapter_best.pt --out results/r3_eval/alarm

# 24-view orbit without a splat
$PY -m se3d.routes.r3_adapter.orbit --root <renders> --object <gso name> --adapter <run>/adapter_best.pt --out <prefix>
```

Both scripts read the camera normalisation (`--cam_norm`) from the checkpoint's `config.json`,
so cameras are scaled exactly as in training. `orbit_gs.py` made the reported results.

### Use the adapter in Python

```python
import torch
from se3d.routes.r3_adapter.model import build_adapter, load_train_args
ckpt = "/fs/nexus-scratch/vinayakg/se3d/ckpt/BEST_adapter60M_s2/adapter_best.pt"
net = build_adapter(load_train_args(ckpt)).cuda().eval()
net.load_state_dict(torch.load(ckpt, map_location="cpu"))
# tokens [1,1,256,384] from SE2.encode_tokens, cameras in the source frame (see data.py)
tgt_tokens = net(src_tokens, src_K, src_w2c, tgt_K, tgt_w2c)
```

`orbit.predict_views` wraps the full photo-to-images step. Target views passed in one call
attend to each other, so keep its default `chunk=8` to reproduce our numbers.

## Best checkpoint

| | Path | Selected at |
|---|---|---|
| Final model (stage 2) | `/fs/nexus-scratch/vinayakg/se3d/ckpt/BEST_adapter60M_s2/adapter_best.pt` | step 56,000 of 60,000 (validation LPIPS 0.146) |
| Run settings | `/fs/nexus-scratch/vinayakg/se3d/ckpt/BEST_adapter60M_s2/config.json` | |
| Stage 1 (initialisation of stage 2) | `/fs/nexus-scratch/vinayakg/se3d/ckpt/BEST_adapter60M_s1/adapter_best.pt` | step 175,000 of 200,000 (validation LPIPS 0.204) |

Validation LPIPS = decoded target views of the 10 GSO30 validation objects, best decoding
angle. Architecture: width 640, depth 12, 10 heads, PRoPE on; 60,564,736 parameters.

## Results

Test set: 100 GSO objects that are never used in training. Input: one photo (view 0 of the
32-camera ring). Output: 120 frames on a full circle at 25 degrees elevation, scored against
renders of the true mesh (full 256x256 image, white background, mean over frames and objects).
Per-object outputs: `/fs/nexus-scratch/vinayakg/se3d/results/r3_60Mfinal_gso300_ring/`.

| 100 held-out GSO objects | LPIPS (lower is better) | PSNR (dB) | SSIM |
|---|---|---|---|
| Copy the input photo (baseline) | 0.233 | 14.50 | 0.768 |
| Ours, direct (adapter + SE2 decoder) | **0.157** | 18.83 | 0.827 |
| Ours, Gaussian splat of our views | 0.162 | **18.99** | **0.834** |

On the 20 objects with the best direct LPIPS: direct 0.071 LPIPS / 21.86 dB, splat
0.070 LPIPS / 22.27 dB.

The adapter clearly beats copying the photo on every metric. The splat keeps almost the same
quality as the direct views and makes the video 3D-consistent.

Videos: [`../../results/one_image_to_3d/`](../../results/one_image_to_3d/)

## Tests

Unit tests run on CPU in a few seconds, with tiny synthetic inputs and a weight-free SE2
stand-in (`se3d/tests/r3_fakes.py`):

```bash
cd <repo root>/03_3d_visualization
/fs/nexus-scratch/vinayakg/se3d/envs/se3d/bin/python -m pytest se3d/tests/test_r3_*.py -q
```

| Test file | Covers |
|---|---|
| `se3d/tests/test_r3_model.py` | projection matrices, Plucker rays, RoPE, PRoPE world-frame invariance, identity at initialisation, parameter count, checkpoint keys |
| `se3d/tests/test_r3_data.py` | image loading on white, camera normalisation, dataset items and view pools |
| `se3d/tests/test_r3_train.py` | token loss values, CLI defaults, dataset set-up per regime, one stage-1 / stage-2 loss step |
| `se3d/tests/test_r3_eval.py` | source / target pairs, middle camera, relative cameras, variant scoring, cycle refinement |
| `se3d/tests/test_r3_orbit.py` | source-frame cameras, batched view prediction, video frame layout |
| `se3d/tests/test_r3_orbit_gs.py` | camera rings and path, ground-truth mesh choice, metric averaging, SE2 projector, splat rendering (GPU only) |

Tests that need a GPU are marked `gpu` and are skipped on machines without CUDA. The
checkpoint test is skipped when the checkpoint is not on disk.
