# SE3D: text → 12 consistent views of a 3D object, in the SE2 latent

An object is described by **12 ring views** (G-Objaverse views 27-38: one every 30° at the same height).
The frozen SE2 encoder turns each 256 x 256 view into a latent (16 x 16 tokens x 384 channels).
**SE3D** is a second sphere encoder on top of these 12 latents:

- **encoder**: 12 view latents → linear 384 → d, learned view/token position → transformer with alternating
  *frame* attention (one view's 256 tokens) and *global* attention (all 12 x 256 tokens) → 48 channels per token →
  projected onto 5 azimuthal Fourier harmonics → **object latent** (5 x 256 x 48), normalised onto its own sphere.
- **decoder**: object latent → 12 view latents (same transformer type), conditioned on the noise angle and on a
  **text caption** (CLIP ViT-L/14 text embedding, added before every decoder block; 10% of training samples use a
  learned "no caption" vector, for classifier-free guidance).
- **training** (Sphere Encoder recipe): rotate the object latent toward random noise by an angle a ~ U[0, 90] deg;
  the decoder must return the true 12 view latents (latent loss + image loss through the SE2 decoder on 2 views).
- **generation** (4 steps): start from noise → decode at 85 deg with the caption (guidance 3) → re-encode the 12
  views → mix with fresh noise at 85 deg → decode, 4 times in total → SE2 decoder → 12 images; optionally fit a 3D
  Gaussian splat to the 12 images.
- **fine-tuned SE2 decoder** (`se3d/train/ft_decoder_obj.py`): the SE2 decoder fine-tuned on G-Objaverse views
  (encoder frozen); it removes most of the per-view decoding artefacts.

| File | What it does |
|---|---|
| `r5_sphere3d.py` | SE3D model + training (`--arch fourier --n_harm 5`, `--cond`, `--inject`, `--d_depth`, `--decoder_ckpt`) |
| `se3d_gen_select.py` | sampler (`generate`: noise schedule, classifier-free guidance) |
| `se3d_genlab.py` | scoreboard: realism (DINO nearest neighbour), 3D consistency (GS fit on 8 views, held-out 4), samples; `--shard/--nshard` |
| `se3d_gs_consistency.py` | ring cameras + GS consistency test used by the scoreboard |
| `se3d_cond_show.py`, `se3d_render_picked.py` | result images and GS orbit videos |
| `../data/prep_objaverse.py`, `../data/caption_embed.py` | G-Objaverse ring views download, CLIP caption embeddings (Cap3D captions) |
| `../train/ft_decoder_obj.py` | SE2 decoder fine-tune on G-Objaverse |
| `../eval/se3d_kid.py`, `../eval/se3d_textmatch.py` | KID (DINO features) and text match (CLIP: top-1 caption retrieval) |
| `../eval/se3d_pick_best.py`, `../eval/se3d_merge_shards.py` | pick the best generations by a fixed rule; merge scoreboard shards |

## Best pipeline (commands)

Data: ~260K G-Objaverse objects; 2,000 held out for testing (never trained on).

```
# 1. base SE3D (no caption) on ~10K objects
torchrun --nproc_per_node=4 -m se3d.routes.r5_sphere3d --attn alt --split <split> --views 27,...,38 \
  --batch 8 --steps 100000 --lr 1e-4 --min_lr 1e-5 --warmup 1000 --ema 0.99985 --out <dir> --ckpt <ckpt>
# 2. caption embeddings
python -m se3d.data.caption_embed --captions <captions.json> --out cond_clipL.npz
# 3. caption model on all training objects (starts from the base model at 42.5K)
torchrun --nproc_per_node=4 -m se3d.routes.r5_sphere3d --arch fourier --n_harm 5 --cond cond_clipL.npz --cond_drop 0.1 \
  --inject --train_list <train objects> --attn alt --split <2000-test split> --views 27,...,38 --batch 8 --steps 60000 \
  --lr 1e-4 --min_lr 1e-5 --warmup 500 --ema 0.9998 --save_every 10000 --init <base ema> --out <dir> --ckpt <ckpt>
# 4. SE2 decoder fine-tune
torchrun --nproc_per_node=4 -m se3d.train.ft_decoder_obj --split <2000-test split> --train_list <train objects> \
  --steps 20000 --batch 4 --out <dir> --ckpt <ckpt>
# 5. evaluation on held-out captions (200 or all 2000 via shards)
python -m se3d.routes.se3d_genlab --methods cond:3:A --n 200 --split <2000-test split> --ckpt <caption ema> \
  --decoder_ckpt <decoder_ema_best.pt> --dec_angle 20 --out <dir>
```

## Results (200 of the 2,000 held-out objects; prompts = their captions)

| | Text match (top-1 of 200) | KID (lower = more real) | GS held-out LPIPS (lower = more 3D-consistent) |
|---|---|---|---|
| Real objects | 65.0% | 0.00 | 0.127 |
| SE3D caption model + released SE2 decoder | 38.5% | 0.17 | 0.273 |
| **SE3D caption model + fine-tuned SE2 decoder** | 38.0% | **0.09** | **0.202** |

Over all 2,000 held-out captions: 205 generations are judged realistic and retrieve their own caption first among
the 2,000; the 20 most consistent of them reach GS held-out LPIPS 0.093 (all 2,000: 0.209).
