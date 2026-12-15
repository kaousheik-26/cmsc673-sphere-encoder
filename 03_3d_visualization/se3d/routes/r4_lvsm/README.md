# R4: 2 posed images -> a new view of a scene, in the SE2 latent (DL3DV)

Given **2 posed input images** of a scene and the **camera of a new view**, an LVSM-style decoder-only
transformer predicts the **SE2 sphere latent** of that view (16 x 16 tokens x 384 channels); the SE2 decoder
turns the latent into pixels. Cameras enter as per-pixel Plücker rays (as in LVSM). The transformer starts
from the released LVSM weights. The best model fine-tunes the transformer and the SE2 decoder jointly
(`train.py --train_decoder`).

Result videos: [`../../results/scene_two_views/`](../../results/scene_two_views/).

## Method

```
input 1, input 2 (RGB + Plücker rays)  ─┐
                                        ├─ LVSM decoder-only transformer (24 blocks, d 768) ─ latent head ─ spherify ─ SE2 decoder ─ image
target camera (Plücker rays)           ─┘
```

- **Tokens.** Each 256 x 256 input view is cut into 8 x 8 patches of [RGB, Plücker ray] (1024 tokens per view);
  the target view gives 1024 tokens of Plücker rays only. Plücker ray of a pixel = [o x d, d] with o the camera
  centre and d the unit ray direction (OpenCV camera axes).
- **Sequences.** Each target view is its own sequence `[tokens of the 2 inputs ; 1024 target-ray tokens]`,
  so target views never attend to each other.
- **Latent head (new).** Every 2 x 2 group of output target tokens (32 x 32 grid) is concatenated and mapped to one
  SE2 latent token (16 x 16 grid, 384 channels). The result is put on the SE2 sphere (`spherify`) and decoded by
  the SE2 decoder.
- **LVSM's own pixel head** is kept, frozen, only to report the released LVSM render as a baseline.
- **Poses.** As in LVSM, every sample (inputs + targets together) is moved to the mean camera and scaled by
  1.35 x the largest |camera centre|.
- **Loss** per target view: `tok_weight * [SmoothL1_0.1 + (1 - cos)]` between the predicted and the SE2-encoded
  true latent, plus `img_weight * [LPIPS-vgg + L1]` between the decoded image and the true image.

## Files

| File | What it does |
|---|---|
| `model.py` | `LVSMSphere`: LVSM scene decoder-only body (same parameter names as the released LVSM checkpoint) + a new latent head (one SE2 token per 2 x 2 group of target tokens); `load_lvsm()` loads the released LVSM weights; `LVSM_CKPT` = path of that checkpoint |
| `data.py` | DL3DV loading (`load_scene` raw, `load_prepped` prepared), pose normalisation (`normalise_poses`), Plücker rays (`plucker`), view sampler (`sample_views`, `SceneViews`: 2 inputs + target frames between them) |
| `train.py` | training (single GPU or `torchrun` DDP); loss = image (LPIPS-vgg + L1 through the SE2 decoder) + latent (smooth-L1 + cosine to the SE2 encoder latent of the true view); `--train_decoder` also fine-tunes the SE2 decoder jointly |
| `eval_unseen.py` | held-out-scene evaluation: ours vs released LVSM (pixels) vs SE2 re-draw of the true view vs copying the nearer input; uses a run's `decoder_last.pt` if present |
| `render.py` | video + image grid along a scene's real camera path (input 1, input 2, true view, ours, LVSM) with PSNR / LPIPS |
| `render_traj.py` | new camera trajectories from 2 input views (along the input path, pan, dolly, orbit, spiral), same camera normalisation as training |
| `../../data/prep_dl3dv.py` | DL3DV-10K (480P) -> 256 x 256 frames + cameras |
| `../../data/dl3dv_split.py` | train / held-out test split of the prepared scenes (`split10k/{train,test}.txt`) |
| `../../tests/test_r4_*.py` | unit tests (one file per code file above) |

External inputs (not in the repo): DL3DV-10K images, the released LVSM checkpoint
`scene_decoder_only_256.pt`, and the SE2 release `sphere2-large-imagenet-fd-lite-256px`
(see `se3d/se2/wrapper.py`). Paths are set at the top of `data.py` (`DL3DV_ROOT`, `PREP_ROOT`),
`model.py` (`LVSM_CKPT`) and `prep_dl3dv.py` (`OUT`). In the commands below, `<prep>` is `PREP_ROOT`
(`/fs/nexus-projects/genwildsplat/vinayakg/se3d/dl3dv256`).

## Data

9,649 DL3DV-10K scenes at 256 x 256 (every 2nd frame); 250 scenes held out for testing (never trained on),
listed in `<prep>/split10k/{train,test}.txt`.

- **Training sample:** 2 input frames 15-30 (stride-2) frames apart, 4 target frames between them;
  batch 3 per GPU x 4 GPUs.
- **Validation** (during training): fixed samples with 6 targets, from training frames and from held-out frames
  (every 8th frame, index % 8 == 4, is never an input or a training target).
- **Held-out evaluation:** 2 samples per test scene, inputs 60 frames apart, 6 targets each.

### Data preparation

1. Convert DL3DV to 256 x 256 frames + cameras (CPU; run several shards in parallel). The fixed scene order is
   written once to `<prep>/scenes.txt`; a scene is complete when its `cams.json` exists, so a re-run resumes.

   ```
   python -m se3d.data.prep_dl3dv --n 10000 --stride 2 --shard <k> --nshards <K> --out <prep>
   ```

2. Make the train / test split (half indoor, half outdoor test scenes by CLIP zero-shot; needs one GPU):

   ```
   python -m se3d.data.dl3dv_split --n 10000 --n_test 250 --protect 1050 --out <prep>/split10k
   ```

## Training

Both runs use 4 GPUs (`torchrun`), batch 3 per GPU. The exact arguments of each run are saved in its
`config.json`:
run 1 `/fs/vulcan-scratch/vinayakg/se3d_ckpt/r4_10kscene/config.json`,
run 2 `/fs/nexus-projects/genwildsplat/vinayakg/se3d/r4_10kscene_dec/config.json`.

**Run 1. Frozen SE2 decoder, 10K scenes** (100K steps; started from a 1,000-scene model)

```
torchrun --standalone --nproc_per_node=4 -m se3d.routes.r4_lvsm.train --data prepped \
  --scene_list <prep>/split10k/train.txt --frame_stride 2 --n_tgt 4 --min_gap 15 --max_gap 30 \
  --batch 3 --steps 100000 --lr 1e-4 --lr_head 1e-3 --img_weight 1.0 --tok_weight 0.1 --tok_target enc \
  --init <1000-scene model> --val_every 2000 --resume --out <run dir>
```

**Run 2. Joint: transformer + SE2 decoder** (4 x A5000, +30K steps; started from run 1 at 100K and the
released SE2 decoder; lr 5e-5, head 5e-4, decoder 1e-5; decoder blocks use activation checkpointing to fit
in 24 GB)

```
torchrun --standalone --nproc_per_node=4 -m se3d.routes.r4_lvsm.train --data prepped \
  --scene_list <prep>/split10k/train.txt --frame_stride 2 --n_tgt 4 --min_gap 15 --max_gap 30 \
  --batch 3 --steps 30000 --lr 5e-5 --lr_head 5e-4 --img_weight 1.0 --tok_weight 0.1 --tok_target enc \
  --init <run 1>/model_last.pt --val_every 1000 --resume --train_decoder --lr_dec 1e-5 --out <run dir>
```

Outputs in `<run dir>`: `config.json`, `model_last.pt` (transformer), `decoder_last.pt` (SE2 decoder, bf16;
run 2 only), `history.json` (validation PSNR / LPIPS), `val_*.jpg` (image grids) and `resume.pt`
(weights + optimiser; `--resume` continues from it).

## Evaluation (held-out scenes)

```
python -m se3d.routes.r4_lvsm.eval_unseen --models <run dir> [<run dir> ...] \
  --scene_list <prep>/split10k/test.txt --frame_stride 2 --gap 60 --samples 2 --out <file prefix>
```

Writes `<file prefix>.json` (means and per-scene values) and prints a table. Each run dir needs
`model_last.pt`; if it also has `decoder_last.pt`, that fine-tuned SE2 decoder is used for this run.

## Rendering videos and camera trajectories

Along a scene's real camera path (inputs = frames `a` and `a + gap`, targets = every frame between; released
SE2 decoder):

```
python -m se3d.routes.r4_lvsm.render --model_dir <run dir> --scene <bucket>/<id> --gap 60 --out <file prefix>
```

Writes `<file prefix>.mp4` (input 1 | input 2 | true | ours | LVSM), `.jpg` (8-frame grid) and `.json` (PSNR / LPIPS
on training and held-out frames).

New camera trajectories from 2 input views (path, pan, dolly, orbit, spiral; uses `decoder_last.pt` if present):

```
python -m se3d.routes.r4_lvsm.render_traj --run <run dir with model_last.pt [+ decoder_last.pt]> --scenes <scene ids> --out <dir>
```

Writes `<dir>/<k>_traj.mp4` and `<dir>/<k>.json` per scene.

## Weights

| Model | Files |
|---|---|
| Best: joint transformer + SE2 decoder (run 2, 30K) | `/fs/nexus-projects/genwildsplat/vinayakg/se3d/r4_10kscene_dec/snap_s30000/{model_last.pt,decoder_last.pt}` |
| Frozen SE2 decoder (run 1, 100K) | `/fs/vulcan-scratch/vinayakg/se3d_ckpt/r4_10kscene/model_last.pt` |

To evaluate or render the best model, pass `--models` / `--run` the folder
`/fs/nexus-projects/genwildsplat/vinayakg/se3d/r4_10kscene_dec/snap_s30000`.

Load in Python:

```python
import torch
from se3d.routes.r4_lvsm.model import LVSMSphere
from se3d.se2.wrapper import SE2

run = "/fs/nexus-projects/genwildsplat/vinayakg/se3d/r4_10kscene_dec/snap_s30000"
net = LVSMSphere()
net.load_state_dict(torch.load(f"{run}/model_last.pt", map_location="cpu", weights_only=True))
se2 = SE2("large-fdlite-256")
se2.model.decoder.load_state_dict({k: v.float() for k, v in torch.load(f"{run}/decoder_last.pt", map_location="cpu", weights_only=True).items()})
```

## Results (all 250 held-out test scenes, 2 samples each, input gap 60 frames)

| Method | PSNR | LPIPS |
|---|---|---|
| LVSM (released, pixels) | 16.98 | 0.450 |
| Ours, frozen SE2 decoder (run 1, 100K) | 18.15 | 0.331 |
| **Ours, joint transformer + SE2 decoder (run 2, final 30K)** | **18.45** | **0.319** |
| SE2 re-draw of the true view (reference) | 20.40 | 0.221 |

The joint model is better than the frozen-decoder model on 205 of the 250 scenes and better than LVSM on 206.
The SE2 re-draw uses the true image, so it is only a reference for the best this decoder can do.

## Tests

From `03_3d_visualization/` (CPU, about 15 s; tests that need the real LVSM / R4 weights skip when the files are
missing):

```
python -m pytest se3d/tests/test_r4_*.py -q
```

| Test file | Covers |
|---|---|
| `test_r4_model.py` | RMSNorm, attention, tokenizer patch order, output shapes, independent target views, 2 x 2 latent grouping, frozen pixel head, checkpointing, `load_lvsm` key mapping and checks |
| `test_r4_data.py` | pose normalisation invariants, Plücker rays (unit d, moment = o x d), sampler gap / held-out rules, `SceneViews`, loading raw and prepared scenes |
| `test_r4_train.py` | CLI defaults, short-scene filter, optimiser groups, activation checkpointing, losses, cached target latents |
| `test_r4_eval_unseen.py` | sample order, result summary |
| `test_r4_render.py` | frame window, train / held-out metric split |
| `test_r4_render_traj.py` | `norm_transform` + `apply` = `normalise_poses`, rotation interpolation, look-at, trajectory endpoints and rotations |
| `test_r4_prep_dl3dv.py` | scene order, scene conversion and read-back |
| `test_r4_dl3dv_split.py` | indoor / outdoor thresholds, candidates, disjoint half-and-half split |
