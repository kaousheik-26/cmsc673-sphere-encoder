# R4: 2-view scene reconstruction in the SE2 latent (DL3DV)

Given **2 posed input images** of a scene and the **camera of a new view**, an LVSM-style decoder-only
transformer predicts the **SE2 sphere latent** of that view (16 x 16 tokens x 384 channels); the SE2 decoder
turns the latent into pixels. Cameras enter as per-pixel Plücker rays (as in LVSM).

| File | What it does |
|---|---|
| `model.py` | `LVSMSphere`: LVSM scene decoder-only body (same parameter names as the released LVSM checkpoint) + a new latent head (one SE2 token per 16 x 16 patch); `load_lvsm()` loads the released LVSM weights; LVSM's own pixel head is kept frozen only to report the original LVSM render as a baseline |
| `data.py` | DL3DV loading, pose normalisation, Plücker rays, `SceneViews` sampler (2 inputs + target frames between them) |
| `train.py` | training (single GPU or `torchrun` DDP); loss = image (LPIPS-vgg + L1 through the SE2 decoder) + latent (smooth-L1 + cosine to the SE2 encoder latent of the true view); `--train_decoder` also fine-tunes the SE2 decoder jointly |
| `eval_unseen.py` | held-out-scene evaluation: ours vs released LVSM (pixels) vs SE2 re-draw of the true view vs copying the nearer input; uses a run's `decoder_last.pt` if present |
| `render.py` | videos / image grids (input 1, input 2, true view, ours, LVSM) |
| `render_traj.py` | new camera trajectories from 2 input views (along the input path, pan, dolly, orbit, spiral), same camera normalisation as training |
| `../../data/prep_dl3dv.py` | DL3DV-10K (480P) -> 256 x 256 frames + cameras |
| `../../data/dl3dv_split.py` | train / held-out test split of the prepared scenes (`split10k/{train,test}.txt`) |

External inputs (not in the repo): DL3DV-10K images, the released LVSM checkpoint
`scene_decoder_only_256.pt`, and the SE2 release `sphere2-large-imagenet-fd-lite-256px`
(see `se3d/se2/wrapper.py`). Paths are set at the top of `data.py`, `train.py` and `prep_dl3dv.py`.

## Data

9,649 DL3DV-10K scenes at 256 x 256 (every 2nd frame); 250 scenes held out for testing (never trained on).
Training sample: 2 input frames 15-30 (stride-2) frames apart, 4 target frames between them.

## Runs and settings

**1. Frozen SE2 decoder, 10K scenes** (4 GPUs, batch 3 per GPU, 100K steps; started from a 1,000-scene model)

```
torchrun --standalone --nproc_per_node=4 -m se3d.routes.r4_lvsm.train --data prepped \
  --scene_list <prep>/split10k/train.txt --frame_stride 2 --n_tgt 4 --min_gap 15 --max_gap 30 \
  --batch 3 --steps 100000 --lr 1e-4 --lr_head 1e-3 --img_weight 1.0 --tok_weight 0.1 --tok_target enc \
  --init <1000-scene model> --val_every 2000 --resume --out <run dir>
```

**2. Joint: transformer + SE2 decoder** (4 x A5000, batch 3 per GPU, 30K steps; started from run 1 at 100K and the
released SE2 decoder; decoder blocks use activation checkpointing to fit in 24 GB)

```
torchrun --standalone --nproc_per_node=4 -m se3d.routes.r4_lvsm.train --data prepped \
  --scene_list <prep>/split10k/train.txt --frame_stride 2 --n_tgt 4 --min_gap 15 --max_gap 30 \
  --batch 3 --steps 30000 --lr 5e-5 --lr_head 5e-4 --img_weight 1.0 --tok_weight 0.1 --tok_target enc \
  --init <run 1>/model_last.pt --val_every 1000 --resume --train_decoder --lr_dec 1e-5 --out <run dir>
```

**Held-out evaluation**

```
python -m se3d.routes.r4_lvsm.eval_unseen --models <run dir> [<run dir> ...] \
  --scene_list <prep>/split10k/test.txt --frame_stride 2 --gap 60 --samples 2 --out <file prefix>
```

## Results (all 250 held-out test scenes, 2 samples each, input gap 60 frames)

| Method | PSNR | LPIPS |
|---|---|---|
| LVSM (released, pixels) | 16.98 | 0.450 |
| Ours, frozen SE2 decoder (run 1, 100K) | 18.15 | 0.331 |
| **Ours, joint transformer + SE2 decoder (run 2, final 30K)** | **18.45** | **0.319** |
| SE2 re-draw of the true view (reference) | 20.40 | 0.221 |

The joint model is better than the frozen-decoder model on 205 of the 250 scenes and better than LVSM on 206.

**Camera trajectories**

```
python -m se3d.routes.r4_lvsm.render_traj --run <run dir with model_last.pt [+ decoder_last.pt]> --scenes <scene ids> --out <dir>
```
