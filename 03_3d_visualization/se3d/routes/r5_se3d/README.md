# SE3D: text → 12 consistent views of a 3D object, in the SE2 latent

SE3D is a second sphere encoder that sits on top of SE2. It generates all **12 ring views** of an object
(G-Objaverse views 27–38, one every 30° at the same height) from noise, guided by a text caption. A
fine-tuned SE2 decoder turns the 12 view latents into images. A 3D Gaussian splat (3DGS) fitted to the
12 images gives a 3D object.

Result images and videos: [`../../results/text_to_3d/`](../../results/text_to_3d/).

## Method

```
12 ring views ─ frozen SE2 encoder ─► 12 view latents [12, 256, 384]
                                            │
                     SE3D encoder (alternating frame / global attention)
                                            │
                                            ▼
                object latent [5 harmonics x 256 tokens x 48], on its own sphere
                                            │  rotate toward noise by angle a (training) / start from noise (sampling)
                                            ▼
          SE3D decoder (+ noise-angle embedding + caption embedding before every block)
                                            │
                                            ▼
                    12 view latents ─ fine-tuned SE2 decoder ─► 12 images ─ (optional) 3DGS fit
```

- **View latents.** The frozen SE2 encoder (DINOv3-S+/16 based, `large-fdlite-256`) turns each 256 × 256 view
  into 16 × 16 = 256 tokens × 384 channels, normalised onto a sphere.
- **Encoder.** Linear 384 → 512, plus a learned view/token position. Then 6 transformer blocks that alternate
  *frame* attention (the 256 tokens of one view) and *global* attention (all 12 × 256 tokens). A linear layer
  maps each token to 48 channels.
- **Fourier object latent.** The 12 view slots are projected onto 5 azimuthal Fourier harmonics (constant,
  cos/sin of 1 and 2 turns). This keeps only the smooth change around the ring. The result is the object
  latent (5 × 256 × 48), normalised onto its own sphere.
- **Decoder.** The same transformer type maps the object latent back to 12 view latents. It is conditioned on
  the noise angle and the caption. The caption is a CLIP ViT-L/14 text embedding of a Cap3D caption.
  `--inject` adds the angle + caption embedding before every decoder block through zero-initialised linear
  layers. During training, 10% of the samples use a learned "no caption" vector, which enables
  classifier-free guidance.
- **Training (Sphere Encoder recipe).** Encode the 12 views, then rotate the object latent toward random noise
  by an angle a ~ U[0°, 90°]. The decoder must return the true 12 view latents:
  - a < 70°: latent L1 + image L1 + LPIPS on 2 random views decoded by SE2;
  - a > 70°: latent consistency (re-encoding the prediction must give the same object latent).

  A soft switch `sigmoid(-(a - 70) / 1.25)` blends the two.
- **Sampling (4 steps).** Decode pure noise at 85°. Then 3 times: re-encode the 12 views, rotate 85° toward
  fresh noise, decode. Every decode uses classifier-free guidance w = 3:
  `null + 3 · (caption − null)`, put back on each view's sphere.
- **Fine-tuned SE2 decoder** (`../../train/ft_decoder_obj.py`). The SE2 decoder is fine-tuned on G-Objaverse
  views with small latent noise; the SE2 encoder stays frozen. It removes most of the per-view decoding
  artefacts. It is used at decode angle 20°.

## Files

| File | What it does |
|---|---|
| `model.py` | `Sphere3D` (encoder / decoder, Fourier latent, caption conditioning, inject, grown decoder), `build_se3d`, `load_se3d`, `sph`, `anchor_w`, `fourier_basis`. `Sphere3DQ` and `MVDisc` are ablations. |
| `data.py` | G-Objaverse object folders, `load_views` (composite on white), `Objects` dataset, `heldout_objects` (the fixed evaluation draw), `caption_embeddings`, train/test split by k-means of SE2 features |
| `train.py` | training (single GPU or `torchrun`); helpers `lr_at`, `rotate_toward`, `build_cond_table`, `ema_decay` |
| `sample.py` | the sampling loop `generate` (guidance, schedules `CONFIGS`), realism score, sweep / generate / select tool |
| `scoreboard.py` | samples N objects with a named method and scores realism + 3D consistency with one fixed protocol; `--shard/--nshard` |
| `gs_consistency.py` | ring cameras, 3DGS fit / render helpers, the 3DGS consistency test on real, reconstructed or generated views |
| `merge_shards.py` | merges scoreboard shards back into one folder |
| `kid_dino.py` | KID on DINOv3 features vs the real held-out objects |
| `textmatch.py` | CLIPScore and top-1 caption retrieval (R@1) |
| `pick_best.py` | picks the best generations of a row by a fixed rule (realistic + right caption first + most consistent) |
| `render_picked.py` | 12-view strips and 3DGS orbit videos of the picked samples |
| `show.py` | showcase: held-out captions, free-text prompts, orbit videos |
| `../../train/ft_decoder_obj.py` | SE2 decoder fine-tune on G-Objaverse ring views |
| `../../data/prep_objaverse.py`, `../../data/caption_embed.py` | G-Objaverse ring-view download; CLIP caption embeddings |
| `../../tests/test_se3d_*.py` | unit tests (one file per code file above) |

## Data

| What | Path on the cluster | Made by |
|---|---|---|
| G-Objaverse objects (`00.png` … `39.png` RGBA 256 × 256 + `cameras.json`) | `/fs/nexus-scratch/vinayakg/se3d/data/objaverse_ccby/` | `se3d/data/prep_objaverse.py` |
| list of all low-ring objects without the 2,000 test objects | `/fs/nexus-projects/genwildsplat/vinayakg/se3d/objaverse_lowring_list_ex2000.txt` | |
| split with 2,000 held-out test objects (caption model, decoder) | `/fs/nexus-scratch/vinayakg/se3d/data/r5_split_2000.json` | `train.py --make_split` |
| split with 250 held-out test objects (base model) | `/fs/nexus-scratch/vinayakg/se3d/data/r5_split_250.json` | `train.py --make_split` |
| Cap3D captions | `/fs/nexus-projects/genwildsplat/vinayakg/se3d/objaverse_lowring_captions.json` | |
| CLIP ViT-L/14 caption embeddings | `/fs/nexus-projects/genwildsplat/vinayakg/se3d/cond_clipL.npz` | `se3d/data/caption_embed.py` |

The training set has ~258K objects; the 2,000 test objects are never trained on, by SE3D or by the decoder.

## Weights

| Model | File |
|---|---|
| **SE3D caption model (best), EMA, 60K steps** | `/fs/nexus-scratch/vinayakg/se3d/ckpt/se3d_clean_inj_ema_s60000.pt` |
| **fine-tuned SE2 decoder (best)** | `/fs/nexus-projects/genwildsplat/vinayakg/se3d/results/decft_obj/decoder_final_best.pt` |
| SE3D base model (no caption), EMA, 42.5K steps (start of the caption model) | `/fs/nexus-scratch/vinayakg/se3d/ckpt/se3d_obj10k_step42500_ema.pt` |
| SE3D base model (no caption), EMA, 100K steps | `/fs/nexus-scratch/vinayakg/se3d/ckpt/se3d_obj10k_step100000_ema.pt` |
| SE2 release (frozen encoder, original decoder) | `sphere2-large-imagenet-256px-fdlite` (see `se3d/se2/wrapper.py`) |

```python
import torch
from se3d.routes.r5_se3d.model import load_se3d
from se3d.routes.r5_se3d.sample import config, generate
from se3d.routes.r5_se3d.data import caption_embeddings
from se3d.se2.wrapper import SE2

m, ck = load_se3d("se3d_clean_inj_ema_s60000.pt")                        # EMA weights, eval mode
se2 = SE2("large-fdlite-256", decoder_ckpt="decoder_final_best.pt")
c = caption_embeddings("cond_clipL.npz", ["135_686229"]).cuda()          # or any CLIP ViT-L/14 text embedding
lat = generate(m, seeds=[0], angles=config("A")[0], clean=False, K=12, c=c, w=3.0)   # [1, 12, 256, 384]
views = se2.to01(se2.decode(lat[0], None, 20.0))                          # [12, 3, 256, 256] in [0, 1]
```

## Commands (best pipeline)

All commands run from `03_3d_visualization/`. `torchrun` lines use 4 GPUs.

```bash
# 1. base SE3D (no caption) on the ~10K-object split, 100K steps (the caption model starts from its 42.5K EMA)
torchrun --standalone --nproc_per_node=4 -m se3d.routes.r5_se3d.train --attn alt \
  --split /fs/nexus-scratch/vinayakg/se3d/data/r5_split_250.json --views 27,28,29,30,31,32,33,34,35,36,37,38 \
  --batch 8 --steps 100000 --eval_every 2500 --n_train_eval 100 --lr 1e-4 --min_lr 1e-5 --ema 0.99985 --warmup 1000 \
  --workers 3 --out <out>/obj10k_low12 --ckpt <ckpt>/r5_obj10k_low12.pt

# 2. caption embeddings (CLIP ViT-L/14 text)
python -m se3d.data.caption_embed --captions /fs/nexus-projects/genwildsplat/vinayakg/se3d/objaverse_lowring_captions.json \
  --out cond_clipL.npz

# 3. caption model on all training objects (Fourier latent, caption injection), 60K steps
torchrun --standalone --nproc_per_node=4 -m se3d.routes.r5_se3d.train --arch fourier --n_harm 5 \
  --cond cond_clipL.npz --cond_drop 0.1 --inject \
  --train_list /fs/nexus-projects/genwildsplat/vinayakg/se3d/objaverse_lowring_list_ex2000.txt --attn alt \
  --split /fs/nexus-scratch/vinayakg/se3d/data/r5_split_2000.json --views 27,28,29,30,31,32,33,34,35,36,37,38 \
  --batch 8 --steps 60000 --eval_every 2500 --eval_limit 50 --n_train_eval 20 --lr 1e-4 --min_lr 1e-5 --warmup 500 \
  --ema 0.9998 --workers 3 --save_every 10000 --init se3d_obj10k_step42500_ema.pt --out <out>/clean_inj --ckpt <ckpt>/se3d_clean_inj.pt

# 4. SE2 decoder fine-tune (encoder frozen), 20K steps
torchrun --standalone --nproc_per_node=4 -m se3d.train.ft_decoder_obj \
  --split /fs/nexus-scratch/vinayakg/se3d/data/r5_split_2000.json \
  --train_list /fs/nexus-projects/genwildsplat/vinayakg/se3d/objaverse_lowring_list_ex2000.txt \
  --steps 20000 --batch 4 --out <out>/decft_obj --ckpt <ckpt>/se3d_decft_obj.pt

# 5. scoreboard on the 2,000 held-out captions (4 shards in parallel, then merge)
for k in 0 1 2 3; do
  python -m se3d.routes.r5_se3d.scoreboard --methods cond:3:A --n 2000 --split /fs/nexus-scratch/vinayakg/se3d/data/r5_split_2000.json \
    --ckpt se3d_clean_inj_ema_s60000.pt --decoder_ckpt decoder_final_best.pt --dec_angle 20 --tag clean60k_newdec \
    --out <genlab>/clean2000 --shard $k --nshard 4 &
done; wait
python -m se3d.routes.r5_se3d.merge_shards <genlab>/clean2000/clean60k_newdec__cond_3_A 4
python -m se3d.routes.r5_se3d.scoreboard --methods real --n 200 --split /fs/nexus-scratch/vinayakg/se3d/data/r5_split_2000.json --out <genlab>/clean200

# 6. text match, KID, best-20 pick and its videos
python -m se3d.routes.r5_se3d.textmatch --genlab <genlab> --split /fs/nexus-scratch/vinayakg/se3d/data/r5_split_2000.json clean2000/clean60k_newdec__cond_3_A
python -m se3d.routes.r5_se3d.kid_dino --genlab <genlab>
python -m se3d.routes.r5_se3d.pick_best <genlab>/clean2000/clean60k_newdec__cond_3_A --split /fs/nexus-scratch/vinayakg/se3d/data/r5_split_2000.json
python -m se3d.routes.r5_se3d.render_picked --samples <genlab>/clean2000/clean60k_newdec__cond_3_A \
  --pick <genlab>/clean2000/clean60k_newdec__cond_3_A/best20.json --out <out>/best_gen20_of2000
```

`train.py` writes `--ckpt` (resumable training state), `<ckpt>_best.pt`, `<ckpt>_ema_s<step>.pt` (with
`--save_every`), `<out>/history.json` and `<out>/grid_<step>.jpg`. A restarted job resumes from `--ckpt`.

## Results (held-out captions)

| | text match (top-1 of 200) ↑ | KID ↓ | 3DGS held-out LPIPS ↓ |
|---|---|---|---|
| real objects | 65.0% | 0.00 | 0.127 |
| SE3D + released SE2 decoder | 38.5% | 0.17 | 0.273 |
| **SE3D + fine-tuned SE2 decoder** | 38.0% | **0.09** | **0.202** |

200 of the 2,000 held-out captions. Over all 2,000: 205 generations are judged realistic and retrieve their own
caption first among the 2,000; the 20 most consistent of them reach 3DGS held-out LPIPS 0.093 (all 2,000:
0.209). Details, images and videos: [`../../results/text_to_3d/`](../../results/text_to_3d/).

**Known limit.** The 12 generated views are not fully 3D consistent: the 3DGS held-out LPIPS of the
generations (0.20) is higher than that of real objects (0.13). Ablations that put a 3DGS fit inside the sampling
loop (`scoreboard.py --methods gs:… / gsc:…`) lower it to about 0.16, but lose detail and caption match.

## Tests

```bash
python -m pytest se3d/tests/test_se3d_*.py -q
```

CPU only, a few seconds. The tests use a tiny `Sphere3D` and synthetic object folders
(`se3d/tests/se3d_fakes.py`). The one 3DGS test needs a CUDA GPU and is skipped without one.
