# Inverse problems with the Sphere Encoder

Can a pretrained Sphere Encoder repair a damaged image by looping

```
encode  ->  add a little noise to the latent  ->  decode
```

starting from the damaged image? We test four kinds of damage (blur, noise, haze, overexposure) at increasing strength, using the `sphere2-large-flowers-512px` checkpoint on Flowers-102.

Two versions of the loop are compared:

- **No anchor:** the plain encode, noise, decode loop.
- **Anchored:** the same loop, plus a data-consistency step after every decode. This is the closed-form proximal step from SP³ ([arXiv 2606.16396](https://arxiv.org/abs/2606.16396)):

  ```
  x <- argmin_x  mu * ||A(x) - y||^2 + ||x - decoded||^2
  ```

  Here `y` is the damaged image, `A` is the known damage, and `mu` (the *data weight*) sets how strongly the input is trusted. The step finds the image closest to the decoder's output that, damaged the same way, matches the input. The model can fill in what the damage erased, but it can't change what the input still shows.

For haze and overexposure we also report **undo, no model**: the known damage reversed by formula, with no model at all.

For a page with these results, charts and figures (one tab per approach), run `python 02_image_restoration/inverse/serve.py` (from the repository root) and open http://localhost:8000.

## The damage

| Task | Strength | What the damage is |
| --- | --- | --- |
| Blur | Gaussian std 2 to 12px | Fine detail erased, shapes intact |
| Noise | Gaussian std 0.1 to 0.5 (pixels in [0, 1]) | Grain over every pixel |
| Haze | densest patch keeps 50% to 10% of the image | Patchy white haze (thickness varies smoothly across the image, a random pattern per image) + sensor noise std 0.02 |
| Too bright | exposure ×1.5 to ×4 | Brightness multiplied, then clipped at white + sensor noise std 0.01. At ×4 everything above 25% gray clips |

## At a glance

PSNR (dB, higher is better) / LPIPS (lower is better) against the clean image, 32 Flowers-102 validation images. "Ideal passes" is the pass with the lowest LPIPS for the recommended setting, across all strengths. The best result is at the heaviest strength.

| Damage | Use the anchor? | Ideal passes | Heaviest tested | Damaged | Best result |
| --- | --- | --- | --- | --- | --- |
| Blur | **yes**, weight 1000 | 3, up to 5 or 6 for heavy blur | 12px | 19.9 / 0.629 | 22.2 / 0.362 |
| Noise | **no**, it hurts | 1 | std 0.5 | 9.2 / 1.457 | 17.2 / 0.372 |
| Haze | **yes**, weight 25 | 2 to 5 | densest 10% | 11.3 / 0.366 | 28.2 / 0.254 |
| Too bright | **yes**, weight 10 | 1 or 2 | ×4 | 7.0 / 0.563 | 17.8 / 0.355 |

**Anchor or not.** The anchor helps exactly when the damage erases or hides information in a known way (blur, haze, clipping), so the input can pin down what it still shows. Noise corrupts every pixel equally, so there's nothing reliable to anchor to. There the anchor just mixes noise back in, and the model's single pass does all the work.

**Number of passes.** Without the anchor, every pass drifts toward "a typical flower", so the first pass is (almost) always best. With the anchor the curve improves, then flattens, and it never collapses. The heavier the damage, the more passes help. Light blur is done by pass 3, while 12px blur is still improving slowly at pass 6. Most of the gain always comes by pass 3.

**Strength.** All gains shrink as the damage grows, because more of the image is the model's guess. Light blur and light overexposure come back nearly perfect (34.8 dB at 2px blur, 29.7 dB at ×1.5). At the heaviest settings the results are clearly better than the input, but fine detail and clipped colors are invented.

## Results by task

All tables use 32 validation images and show PSNR / LPIPS, with the best pass in parentheses. The figures show the first 10 validation images (one per flower class) at the heaviest strength. Each tile is labeled with its own PSNR / LPIPS.

### Blur

| Blur std | Damaged | No anchor: best (pass) | Anchored, weight 1000: best (pass) |
| --- | --- | --- | --- |
| 2px | 28.6 / 0.249 | 20.5 / 0.216 (1) | **34.8 / 0.044** (3) |
| 4px | 24.4 / 0.435 | 19.5 / 0.285 (1) | **28.0 / 0.144** (3) |
| 6px | 22.5 / 0.526 | 17.9 / 0.412 (1) | **25.3 / 0.221** (4) |
| 8px | 21.3 / 0.575 | 15.8 / 0.490 (2) | **23.9 / 0.278** (5) |
| 12px | 19.9 / 0.629 | 14.2 / 0.568 (3) | **22.2 / 0.362** (5) |

- **The anchor is essential.** Without it, PSNR falls 4 to 8 dB *below* the blurred input at every strength, and the flower turns into a different one. With it, the result beats the input on both metrics at every strength.
- **Heavier blur needs more passes** (3 at 2 to 4px, 5 or 6 at 8 to 12px), with most of the gain by pass 3.
- **Trust the input strongly.** Weight 1000 beats weight 25 at every strength. This relies on the blurred image having no noise of its own. With noise added, a weight around 5 was best in an earlier test.

![blur 12px](figures/deblur_12.jpg)

### Noise

| Noise std | Damaged | No anchor: best (pass) | Anchored, weight 0.05: best (pass) |
| --- | --- | --- | --- |
| 0.1 | 20.5 / 0.621 | 20.4 / **0.230** (1) | 20.8 / 0.237 (1) |
| 0.2 | 15.1 / 0.991 | 19.6 / **0.260** (1) | 19.9 / 0.293 (1) |
| 0.3 | 12.2 / 1.236 | 18.7 / **0.295** (1) | 19.0 / 0.355 (1) |
| 0.4 | 10.3 / 1.379 | 17.9 / **0.333** (1) | 18.1 / 0.417 (1) |
| 0.5 | 9.2 / 1.457 | 17.2 / **0.372** (1) | 17.4 / 0.473 (1) |

- **One pass, no anchor, at every strength.** Even at std 0.5 one pass gives a clean image.
- **The anchor hurts.** PSNR rises by 0.2 to 0.4 dB, but LPIPS gets worse, and the gap grows with the noise (0.007 at std 0.1, 0.10 at std 0.5).
- **Each extra pass costs about 1 dB and 0.03 LPIPS** as colors and shapes drift.

![noise std 0.5](figures/denoise_0.5.jpg)

### Haze

| Densest patch keeps | Damaged | Undo, no model | No anchor: best (pass) | Anchored, weight 25: best (pass) |
| --- | --- | --- | --- | --- |
| 50% | 16.4 / 0.206 | 31.4 / 0.168 | 19.7 / 0.231 (1) | **31.7 / 0.161** (2) |
| 30% | 13.5 / 0.273 | 29.7 / 0.212 | 18.9 / 0.243 (1) | **30.2 / 0.200** (4) |
| 20% | 12.3 / 0.316 | 28.6 / 0.242 | 18.5 / 0.252 (1) | **29.3 / 0.225** (5) |
| 10% | 11.3 / 0.366 | 26.9 / 0.282 | 18.0 / 0.262 (1) | **28.2 / 0.254** (4) |

- **Knowing the haze does most of the work.** Undoing it by formula, with no model, already gives 27 to 31 dB.
- **The anchored loop adds a modest gain that grows with the haze** (+0.3 dB at 50%, +1.3 dB at 10%), by cleaning up the sensor noise that undoing dense haze amplifies.
- **Without the anchor the model barely dehazes** (18 to 20 dB) and drifts after pass 1.
- Weight 5 gives a better LPIPS than 25 but loses PSNR, falling below the no-model undo in dense haze.
- The haze pattern is synthetic, because flower close-ups have no real depth to derive haze from.

![haze, densest 10%](figures/dehaze_0.1.jpg)

### Too bright

| Exposure | Damaged | Undo, no model | No anchor: best (pass) | Anchored, weight 10: best (pass) |
| --- | --- | --- | --- | --- |
| ×1.5 | 15.0 / 0.144 | 23.7 / 0.111 | 20.6 / 0.215 (1) | **29.7 / 0.071** (1) |
| ×2 | 11.1 / 0.285 | 17.2 / 0.245 | 19.6 / 0.241 (1) | **24.6 / 0.148** (2) |
| ×3 | 8.2 / 0.459 | 12.7 / 0.415 | 17.3 / 0.311 (1) | **20.2 / 0.269** (2) |
| ×4 | 7.0 / 0.563 | 10.9 / 0.518 | 15.7 / 0.375 (1) | **17.8 / 0.355** (2) |

- **The anchor helps most for mild overexposure.** At ×1.5 the result is close to the original. At ×4 it only edges out the plain loop on LPIPS.
- **Clipped colors can't be recovered.** Wherever a region blew out to pure white, its color is the model's guess (the pink evening primrose comes back white). Where only some color channels clipped, the guess can leave color streaks.
- **1 or 2 passes.** Later passes slowly get worse.
- Undoing the exposure with no model turns blown-out regions flat gray.

![too bright, x4](figures/overexpose_4.jpg)

## One-step latent fix

```
damaged image  ->  encode  ->  subtract the damage direction  ->  decode
```

Each kind of damage moves an image's latent in a partly shared direction (for blur, noise and haze, one image's shift lines up with the average shift of the others by about 0.24 to 0.37, where 0 means unrelated). So we subtract that shared direction once and decode, with no added noise, no anchor and no second pass.

**Finding the damage direction.** One direction per damage type and strength, with no training:

1. Take 64 clean training images and damage each one the same way.
2. Encode both versions and scale each latent (16 × 16 tokens of 384 numbers) to length 1, the way the model places latents on its sphere.
3. For each image, the shift is the damaged latent minus the clean latent.
4. The damage direction is the average of the 64 shifts, one fixed array the size of a latent. What is specific to each image mostly cancels out.

To fix an image, subtract α times the direction (scaled to the latent's length) and decode. α was chosen among 0 to 4 on 32 other training images (1 for blur, 1.5 for the rest).

| Damage (heaviest) | Damaged | Encode, decode | Encode, subtract, decode | Best restoration loop |
| --- | --- | --- | --- | --- |
| Blur 12px | 19.9 / 0.629 | 16.8 / 0.517 | 17.0 / 0.406 | **22.2 / 0.362** (anchored) |
| Noise std 0.5 | 9.2 / 1.457 | 17.3 / 0.365 | **18.3 / 0.312** | 17.2 / 0.372 (1 pass) |
| Haze, densest 10% | 11.3 / 0.366 | 18.0 / 0.254 | 19.0 / **0.229** | **28.2** / 0.254 (anchored) |
| Too bright ×4 | 7.0 / 0.563 | 16.6 / 0.331 | **18.1 / 0.310** | 17.8 / 0.355 (anchored) |

32 validation images, PSNR / LPIPS.

- **Too bright and noise:** the one-step fix is the best method we have, on both metrics. Blown-out flowers get their color back, which no version of the loop managed.
- **Haze:** the haze is visibly removed and LPIPS is the best of all methods, but PSNR is far below the anchored loop, because brightness and colors don't match the original exactly.
- **Blur:** the result looks sharp but isn't the right image. PSNR falls below the blurred input and colors shift. The anchored loop is clearly better.
- **The subtraction always helps** compared with encoding and decoding the damaged image unchanged.
- **What must be known:** the damage type. The strength doesn't have to be (next section), and a clean version of the image being fixed isn't needed.

![one-step latent fix](figures/direct_fix.jpg)

### When the strength is unknown

Here every image gets its own random strength, drawn uniformly over the range tested above, and the fix is told only the damage type. The fix is the same (encode, subtract the direction once with α = 1, decode), with one of these directions:

- **Random-strength direction:** one per damage type, the average shift over 64 training images damaged at random strengths. It needs no strength.
- **Heaviest-strength direction:** the direction from the section above, used for every image.
- **Exact strength (oracle):** a direction built at each image's true strength. This is the best case, which needs the strength.

| Damage, random strength | Damaged | No fix | Random-strength direction | Heaviest-strength direction | Exact strength (oracle) |
| --- | --- | --- | --- | --- | --- |
| Blur, 2 to 12px | 23.5 / 0.511 | 19.5 / 0.338 | **19.8 / 0.299** | 19.3 / 0.299 | 19.9 / 0.288 |
| Noise, std 0.1 to 0.5 | 13.1 / 1.195 | 19.1 / 0.307 | 20.0 / 0.274 | **20.1 / 0.272** | 20.0 / 0.272 |
| Haze, densest patch 10% to 50% | 13.6 / 0.306 | 20.0 / 0.227 | 20.6 / 0.213 | **20.6 / 0.212** | 20.6 / 0.214 |
| Too bright, ×1.5 to ×4 | 9.5 / 0.392 | 19.1 / 0.274 | 19.7 / 0.266 | **19.8 / 0.263** | 19.8 / 0.264 |

| Blur, split by strength | Damaged | No fix | Random-strength direction | Heaviest-strength direction | Exact strength (oracle) |
| --- | --- | --- | --- | --- | --- |
| Mild (2 to 4.8px) | 26.1 / 0.391 | 21.4 / 0.219 | **21.1 / 0.216** | 20.2 / 0.238 | 21.5 / 0.214 |
| Medium (4.9 to 8.8px) | 22.6 / 0.545 | 19.2 / 0.342 | **19.5 / 0.295** | 19.0 / 0.300 | 19.6 / 0.289 |
| Heavy (8.9 to 12px) | 21.7 / 0.599 | 17.9 / 0.452 | 18.6 / 0.388 | **18.6 / 0.359** | 18.7 / 0.361 |

96 validation images, PSNR / LPIPS. Bold: the best of the columns that don't need the strength.

- **The strength doesn't need to be known.** The random-strength direction gets almost all of the benefit of the exact-strength direction, for every damage type.
- **Noise, haze and too bright:** the strength barely matters. All three directions are within about 0.1 dB and 0.003 LPIPS of each other at every strength.
- **Blur is the one case where it matters.** The heaviest-strength direction makes mild blur worse than no fix, oversharpening and oversaturating it. The random-strength direction avoids this and is close to the oracle on medium and heavy blur.
- The damage type still has to be known.

![blur at random strengths](figures/random_deblur.jpg)

#### More training images

The random-strength direction above is the average over 64 training images. Here it is built from up to all 7,169, each still at its own random strength, and used on the same 96 validation images (PSNR / LPIPS, α = 1).

| Training images | Blur | Noise | Haze | Too bright |
| --- | --- | --- | --- | --- |
| none (no fix) | 19.5 / 0.338 | 19.1 / 0.307 | 20.0 / 0.227 | 19.1 / 0.274 |
| 64 | 19.8 / 0.299 | 20.0 / 0.274 | 20.6 / 0.213 | 19.7 / 0.266 |
| 256 | 19.8 / 0.300 | 20.0 / 0.274 | 20.5 / 0.214 | 19.7 / 0.266 |
| 1,024 | 19.8 / 0.301 | 20.0 / 0.274 | 20.6 / 0.214 | 19.7 / 0.265 |
| 4,096 | 19.8 / 0.301 | 20.0 / 0.274 | 20.6 / 0.214 | 19.7 / 0.265 |
| 7,169 | 19.8 / 0.300 | 20.0 / 0.273 | 20.5 / 0.214 | 19.7 / 0.266 |

- **More training images don't help.** Every row is within 0.03 dB and 0.002 LPIPS of the others, for all four damage types and also within the mild, medium and heavy thirds.
- The direction itself barely changes after 64 images (cosine 0.88 to 0.95 with the one from all 7,169). The limit is the method, since one shared direction covers only part of each image's damage, not how well the direction is estimated.

The figure shows the fix with the direction from all 7,169 training images, on the two validation images per damage type where it lowers LPIPS the most compared with no fix. These are the best cases, not typical ones. In the second row the yellow flowers turn orange with and without the fix, so that color error comes from the model.

![most improved images, direction from 7,169 training images](figures/random_ntrain_best.jpg)

## Comparison with baselines

Our two methods next to three published all-in-one restoration models, all at 256px on the same 32 validation images, using the Sphere Encoder's flowers 256px checkpoint. All-in-one models handle several kinds of damage with one network without being told the exact damage, like our one-step fix. Blur is halved (2 and 6px) to match the relative amount at 512px.

| Method | Knows | Settings |
| --- | --- | --- |
| Ours: anchored loop | exact damage | as above (blur 5 passes, noise 1 pass without the anchor, haze 3, too bright 2) |
| Ours: one-step fix | damage type only | random-strength direction from 64 training images, α 1 |
| [PromptIR](https://arxiv.org/abs/2306.13090) | nothing | official all-in-one weights, trained on noise, rain and haze |
| [DA-CLIP](https://arxiv.org/abs/2310.01018) | nothing | official weights (diffusion model guided by a damage-aware CLIP), 100 steps, trained on 10 damage types including motion blur, noise, haze and low light |
| [InstructIR](https://arxiv.org/abs/2401.16468) | damage type only | official weights, told the damage in a sentence, trained on 7 tasks including motion blur, noise, haze and low light |

| Damage | Damaged | Undo, no model | Ours: loop | Ours: one-step | PromptIR | DA-CLIP | InstructIR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Blur 2px | 24.9 / 0.353 | | **29.0 / 0.070** | 20.1 / 0.138 | 24.0 / 0.350 | 24.9 / 0.303 | 26.7 / 0.246 |
| Blur 6px | 20.0 / 0.617 | | **22.3 / 0.266** | 17.1 / 0.366 | 19.5 / 0.610 | 20.5 / 0.577 | 20.6 / 0.587 |
| Noise 0.2 | 15.0 / 0.789 | | 17.3 / 0.262 | 18.8 / 0.201 | 28.4 / 0.112 | 26.3 / **0.093** | 28.4 / 0.104 |
| Noise 0.5 | 9.2 / 1.333 | | 13.7 / 0.542 | 14.7 / **0.456** | 18.1 / 0.585 | 12.3 / 1.265 | 18.1 / 0.705 |
| Haze 30% | 13.8 / 0.175 | 29.8 / 0.095 | **30.2 / 0.089** | 19.3 / 0.148 | 14.1 / 0.130 | 15.4 / 0.160 | 20.6 / 0.109 |
| Haze 10% | 11.6 / 0.262 | 26.8 / 0.146 | **27.9 / 0.130** | 18.6 / 0.163 | 11.8 / 0.208 | 13.0 / 0.226 | 17.1 / 0.168 |
| Too bright ×2 | 11.0 / 0.232 | 17.3 / 0.215 | **24.5 / 0.102** | 20.2 / 0.151 | 11.1 / 0.229 | 11.2 / 0.240 | 10.9 / 0.265 |
| Too bright ×4 | 7.0 / 0.492 | 10.9 / 0.490 | 17.3 / 0.282 | 17.3 / **0.246** | 7.0 / 0.484 | 7.1 / 0.493 | 7.4 / 0.486 |
| **Seconds per image** | | 0.000 | 0.019 | 0.007 | 0.084 | 2.3 | 0.016 |

PSNR / LPIPS, bold: the lowest LPIPS per row. Seconds per image on one RTX A5000.

- **Blur:** our anchored loop is best on both metrics at both strengths. The all-in-one models barely change Gaussian blur, since they were trained on motion blur. Among the methods told only the damage type, our one-step fix has the best LPIPS but a lower PSNR than InstructIR.
- **Noise:** the all-in-one models win at std 0.2, the level they were trained on. At std 0.5, beyond their training range, our one-step fix has the best LPIPS and DA-CLIP breaks down.
- **Haze:** our anchored loop is best, but it is told the haze map. Of the methods that aren't, InstructIR does best at 30% and our one-step fix at 10%. PromptIR and DA-CLIP remove little of this patchy haze.
- **Too bright:** our methods win clearly. None of the all-in-one models handles overexposure, and InstructIR read the request as low light.
- **Speed:** our methods are faster than PromptIR, about as fast as InstructIR, and 120 to 340 times faster than DA-CLIP.
- **None of these methods was trained on this damage.** Our Sphere Encoder wasn't trained for restoration at all. It only learned to encode and decode clean flower photos. The all-in-one models were trained for restoration, but on other damage (motion rather than Gaussian blur, real haze rather than this patchy synthetic haze, no overexposure) and on general photos rather than flowers. Noise at std 0.2 is the one setting squarely in their training range. Our model has one advantage: it was trained on Flowers-102, the same kind of images as the test set.

![blur 6px, all methods](figures/baselines_deblur.jpg)

![noise std 0.5, all methods](figures/baselines_denoise.jpg)

![haze 10%, all methods](figures/baselines_dehaze.jpg)

![too bright x4, all methods](figures/baselines_overexpose.jpg)

## Gaussian-splat artifacts (a go/no-go check)

Could the one-step fix also clean up the artifacts of a Gaussian splat trained from a few photos? We trained a splat of each of the 9 mip-NeRF 360 scenes from 6, 12 and all training photos (7,000 steps each), rendered the 246 held-out test views, and compared each render with the real photo through the ImageNet 512px checkpoint. The fix subtracts the mean shift (render minus photo) of the *other* scenes, so no scene is fixed with its own artifacts.

| Training photos | Render | Angle to the photo | Shared across scenes | Encode, decode | One-step fix | Residual fix |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | 15.8 / 0.423 | 26.8° | 0.39 | 15.0 / 0.491 | 15.2 / 0.487 | 15.5 / 0.426 |
| 12 | 19.5 / 0.300 | 18.7° | 0.33 | 16.9 / 0.405 | 16.9 / 0.404 | 19.1 / 0.301 |
| all | 28.1 / 0.140 | 8.5° | 0.20 | 18.7 / 0.309 | 18.6 / 0.313 | 27.5 / 0.140 |

PSNR / LPIPS against the real photo. *Shared across scenes* is the cosine between an image's shift and the mean shift of the other scenes (1 means one shared direction). *Residual fix* keeps the render and adds only what the subtraction changes in the decoded image.

For scale, on the same photos: blur 4px moves the latent 16.4° with 0.41 sharing, noise std 0.2 15.9° with 0.33, haze 30% 11.0° with 0.41. Photos of different scenes are 41° apart, and a photo passed once through the model scores 18.9 / 0.283.

- **The artifacts do shift the latent in a shared direction**, about as consistently as known damage at 6 and 12 photos (0.39 and 0.33 against 0.33 to 0.41).
- **But the fix doesn't help.** Subtracting the direction changes the decoded image by at most 0.11 dB and 0.005 LPIPS, while decoding at all costs 0.8 to 9.4 dB against the render: the ImageNet model reconstructs these photos at only 18.9 dB. The residual fix stays close to the render (0.3 to 0.6 dB lower PSNR, LPIPS within 0.004) but never improves on it.
- **Verdict: no-go with this checkpoint.** A model whose reconstruction is better than the renders would be needed first.

## Setup

```bash
conda create -n sphere python=3.10 -y && conda activate sphere
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt rich lpips torchmetrics pytest   # rich is missing from requirements.txt
```

Data and weights go under `workspace/` at the repository root (not inside `02_image_restoration/`), which is gitignored:

- **Checkpoint:** `workspace/experiments/sphere2-large-flowers-512px/` (`cfg.json` + `ckpt/ep1999.pth`), from [tomg-group-umd/sphere2](https://huggingface.co/tomg-group-umd/sphere2).
- **Flowers-102:**
  - unpack [102flowers.tgz](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz) into `workspace/datasets/flowers-102/` (giving `jpg/`)
  - add `train.json` and `val.json` from `flowers.json/` in the same HF repo
- **DINOv3 access:** the encoder is built on `facebook/dinov3-vits16plus-pretrain-lvd1689m`, which is gated. Request access on its HF page, then point to your token:

  ```bash
  export HF_TOKEN_PATH=/path/to/your/hf/token
  ```
- **Baselines** (only for `02_image_restoration/baselines/compare.py`), each cloned into `workspace/baselines/`:
  - [PromptIR](https://github.com/va1shn9v/PromptIR), with `model.ckpt` from its v1.0 release in `ckpt/`
  - [DA-CLIP](https://github.com/Algolzw/daclip-uir), with `daclip_ViT-B-32.pt` and `universal-ir.pth` from [weblzw/daclip-uir-ViT-B-32-irsde](https://huggingface.co/weblzw/daclip-uir-ViT-B-32-irsde) in `pretrained/`, plus `pip install opencv-python-headless ftfy regex ema_pytorch`
  - [InstructIR](https://github.com/mv-lab/InstructIR), with `im_instructir-7d.pt` and `lm_instructir-7d.pt` from [marcosv/InstructIR](https://huggingface.co/marcosv/InstructIR) in `models/`
- **Gaussian-splat check** (only for `02_image_restoration/splat/`):
  - the `sphere2-large-imagenet-512px` checkpoint in `workspace/experiments/`
  - [mip-NeRF 360](https://jonbarron.info/mipnerf360/) (`360_v2.zip` and `360_extra_scenes.zip`) unpacked into `workspace/datasets/mipnerf360/`, one folder per scene
  - a separate env for training the splats: `conda create -n gsplat python=3.10`, then torch 2.4 (cu124), `gsplat==1.5.3` and `imageio`

## Tests

The unit tests cover every module of `sphere_ir/` and every script with logic of its own, one test file each in `02_image_restoration/tests/`. They run on the CPU in under a minute with no checkpoint, dataset or GPU: the Sphere Encoder is replaced by a tiny stand-in (`FakeModel` in `tests/conftest.py`) whose latent is the image itself.

```bash
cd 02_image_restoration                  # in the sphere env
python -m pytest
python -m pytest tests/test_degradations.py -q
# or, from the repository root: python -m pytest 02_image_restoration
```

`02_image_restoration/tests/test_train_sparse.py` needs `gsplat`, so it is skipped in the sphere env. Run it in the gsplat env (with pytest installed there).

## Reproducing

Each command runs on one GPU, from the repository root. The analysis takes a few minutes per task, and a figure about 30 seconds.

```bash
A="python 02_image_restoration/inverse/run_inverse.py --split val --num_images 32 --num_grid 0"
$A --tasks deblur --levels 2 4 6 8 12 --mus 0 25 1000 --schedules 10x6 --eval_steps 1 2 3 4 5 6 --run_name analysis/deblur
$A --tasks denoise --levels 0.1 0.2 0.3 0.4 0.5 --mus 0 0.05 --schedules 10x5 --eval_steps 1 2 3 4 5 --run_name analysis/denoise
$A --tasks dehaze --haze_map patchy --meas_noise 0.02 --levels 0.5 0.3 0.2 0.1 --mus 0 5 25 --schedules 10x5 --eval_steps 1 2 3 4 5 --run_name analysis/dehaze
$A --tasks overexpose --meas_noise 0.01 --levels 1.5 2 3 4 --mus 0 10 --schedules 10x5 --eval_steps 1 2 3 4 5 --run_name analysis/overexpose

# averages over the 10 figure images (batch size 10 draws the same noise as the figure)
V="python 02_image_restoration/inverse/run_inverse.py --split val --num_images 10 --batch_size 10 --num_grid 0"
$V --tasks deblur --levels 12 --mus 0 1000 --schedules 10x5 --eval_steps 1 3 5 --run_name strong10/deblur_12
$V --tasks denoise --levels 0.5 --mus 0 0.05 --schedules 10x3 --eval_steps 1 2 3 --run_name strong10/denoise_0.5
$V --tasks dehaze --haze_map patchy --meas_noise 0.02 --levels 0.1 --mus 0 25 --schedules 10x5 --eval_steps 1 3 5 --run_name haze/val10_undo
$V --tasks overexpose --meas_noise 0.01 --levels 4 --mus 0 10 --schedules 10x5 --eval_steps 1 3 5 --run_name exposure/over_val10

# figures (defaults match the ones above)
for t in deblur denoise dehaze overexpose; do python 02_image_restoration/inverse/make_figure.py --task $t; done

# one-step latent fix: numbers and figure (writes to <workspace>/inverse/<checkpoint>/latent/)
python 02_image_restoration/inverse/shift_direct.py
# the same at random strengths (per-image csv, summary json, a figure per damage type)
python 02_image_restoration/inverse/shift_random.py
# its direction from 64 up to all 7,169 training images
python 02_image_restoration/inverse/shift_random_ntrain.py

# how each damage moves the latent, and the direction inside the loop
python 02_image_restoration/inverse/latent_analysis.py
python 02_image_restoration/inverse/latent_shift.py
for t in deblur denoise dehaze overexpose; do python 02_image_restoration/inverse/shift_figure.py --task $t; done

# comparison with baselines at 256px (needs the flowers 256px checkpoint in
# workspace/experiments/sphere2-large-flowers-256px/ and the baseline repos, see Setup)
python 02_image_restoration/baselines/compare.py

# gaussian-splat check: train in the gsplat env, then check in the sphere env
for s in bicycle bonsai counter flowers garden kitchen room stump treehill; do
  for v in 6 12 all; do python 02_image_restoration/splat/train_sparse.py --scene $s --views $v; done
done
python 02_image_restoration/splat/latent_check.py

# tables above + the data blocks of index.html
python 02_image_restoration/inverse/summarize.py
```

`run_inverse.py` writes `summary.md`, `summary.csv` and `metrics.csv` (per image) to `workspace/inverse/<checkpoint>/<run_name>/`. A schedule string sets the latent noise angle of each pass: `"10x6"` is 6 passes at 10°, `"60-15x4"` is 4 passes going from 60° down to 15°. `--mus 0` is the plain loop. Without `--levels`, each task runs at its own analysis strengths (the ones in the tables above).

`run_inverse.py` also supports `--tasks underexpose` (too dark: exposure ×0.15 to ×0.05 + sensor noise). It behaves like noise, because brightening amplifies the sensor noise, so one pass with no anchor is best.

## Project layout

Everything here lives in `02_image_restoration/` (paths in the table are relative to it); the shared `sphere/` package and `workspace/` stay at the repository root. Shared code lives in a small library, `sphere_ir/`. The scripts only parse arguments, run an experiment and save its results, and none imports another script. A new damage type needs an entry in `sphere_ir/tasks.py` and its operator in `sphere_ir/degradations.py`, and every script picks it up.

| File | What it does |
| --- | --- |
| `sphere_ir/tasks.py` | the table of damage types: strengths, recommended settings, labels, figure titles |
| `sphere_ir/degradations.py` | the damage operators, their exact anchor step, drawing damaged images |
| `sphere_ir/model.py` | loading a checkpoint, encoding and decoding |
| `sphere_ir/restoration.py` | the restoration loop and the one-step latent fix |
| `sphere_ir/latents.py` | latent math: damage directions, angles, consistency |
| `sphere_ir/data.py` | picking and loading Flowers-102 images |
| `sphere_ir/metrics.py` | PSNR, SSIM and LPIPS |
| `sphere_ir/figures.py` | labeled comparison figures and image grids |
| `inverse/run_inverse.py` | sweeps of the restoration loop over strengths, schedules and anchor weights |
| `inverse/make_figure.py` | the labeled figures above |
| `inverse/shift_direct.py` | the one-step latent fix |
| `inverse/shift_random.py` | the one-step latent fix when each image has a random, unknown strength |
| `inverse/shift_random_ntrain.py` | the same, with the direction built from more training images |
| `inverse/latent_analysis.py` | how far and in which direction each damage moves the latent (and figures of it) |
| `inverse/latent_shift.py` | the damage direction subtracted inside the restoration loop |
| `inverse/shift_figure.py` | figures of the direction inside the loop |
| `inverse/summarize.py` | the tables above, and the data blocks of `index.html` |
| `inverse/index.html` | results page, with a tab per approach and one for the baselines |
| `inverse/serve.py` | serves the results page locally |
| `inverse/figures/` | the figures above (JPEG copies of the full-size PNGs) |
| `baselines/wrappers.py` | PromptIR, DA-CLIP and InstructIR behind one call each |
| `baselines/compare.py` | the comparison with them |
| `splat/colmap.py` | reading a scene's COLMAP cameras, poses and points |
| `splat/training.py` | splat setup and losses that need no rasterizer |
| `splat/train_sparse.py` | trains a splat from a few photos and renders the test views |
| `splat/latent_check.py` | the Gaussian-splat go/no-go check |
| `tests/` | unit tests, one file per module or script |
