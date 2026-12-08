# Text → multi-view 3D object generation (SE3D)

SE3D generates all **12 ring views** of an object (one every 30° around it) from noise in 4 steps, guided by a
text caption. It is a second sphere encoder over the 12 SE2 view latents; a fine-tuned SE2 decoder turns the
latents into images, and a 3D Gaussian splat (3DGS) fitted to the 12 views gives a 3D object.
Code: [`se3d/routes/r5_se3d/`](../../routes/r5_se3d/).

- **Training data:** ~258K G-Objaverse objects with Cap3D captions (CLIP ViT-L/14 text embeddings).
- **Test set:** 2,000 held-out objects. Their captions are the prompts; neither SE3D nor the decoder saw them.
- **Sampling:** 4 steps at 85°, classifier-free guidance 3, fine-tuned SE2 decoder at decode angle 20°.

## Metrics

- **Text match:** CLIP ViT-L/14 image embedding of 4 views vs the caption embeddings; top-1 = the object's own
  caption is the nearest of all prompts.
- **KID:** realism. DINOv3 features of 4 views vs the real held-out objects; lower is more real.
- **3DGS held-out LPIPS:** 3D consistency. Fit a 3DGS on 8 of the 12 views, render the other 4, compare;
  lower is more consistent.

## Results (200 of the 2,000 held-out captions)

| | text match (top-1 of 200) ↑ | KID ↓ | 3DGS held-out LPIPS ↓ |
|---|---|---|---|
| real objects | 65.0% | 0.00 | 0.127 |
| SE3D + released SE2 decoder | 38.5% | 0.17 | 0.273 |
| **SE3D + fine-tuned SE2 decoder** | 38.0% | **0.09** | **0.202** |

Over all 2,000 held-out captions: KID 0.08 and 3DGS held-out LPIPS 0.209. 205 generations are judged
realistic **and** retrieve their own caption first among all 2,000 captions.

## Best 20 of 2,000 generations

**Rule:** keep the generations that are realistic (DINO nearest-neighbour score) and whose own caption CLIP
ranks first among all 2,000 (205 pass). Then show the 20 most 3D-consistent (lowest 3DGS held-out
LPIPS). Each JPG shows the 12 generated views. Each video shows: nearest generated view · 3DGS at ring height ·
3DGS 10° higher (a height the 12 views never show). Mean 3DGS held-out LPIPS of these 20:
0.093. Full list with seeds and object ids:
[`best20_of2000.json`](best20_of2000.json).

| # | prompt (caption of a held-out object) | 3DGS held-out LPIPS | CLIPScore | files |
|---|---|---|---|---|
| 1 | A white floor lamp with a square base and pole. | 0.062 | 29.5 | [12 views](best20/00.jpg) · [3DGS orbit](best20/00.mp4) |
| 2 | A palm tree (royalty-free) | 0.065 | 30.8 | [12 views](best20/01.jpg) · [3DGS orbit](best20/01.mp4) |
| 3 | A red and black hammer with a red handle, resembling Thor's hammer. | 0.074 | 26.8 | [12 views](best20/02.jpg) · [3DGS orbit](best20/02.mp4) |
| 4 | An irregularly shaped, elongated object with a wider, rounded section at one end and a narrower, forked section at the opposite end. | 0.078 | 26.8 | [12 views](best20/03.jpg) · [3DGS orbit](best20/03.mp4) |
| 5 | Matte white plunger with a smooth, dome-shaped base and a straight, vertical handle. | 0.080 | 30.2 | [12 views](best20/04.jpg) · [3DGS orbit](best20/04.mp4) |
| 6 | White plastic bone and a bone-shaped spoon. | 0.086 | 25.8 | [12 views](best20/05.jpg) · [3DGS orbit](best20/05.mp4) |
| 7 | Human figure standing upright with distinct limb and head shapes. | 0.089 | 24.0 | [12 views](best20/06.jpg) · [3DGS orbit](best20/06.mp4) |
| 8 | A red triangular pyramid with one curved edge. | 0.089 | 28.1 | [12 views](best20/07.jpg) · [3DGS orbit](best20/07.mp4) |
| 9 | A wooden and stone pillar or column. | 0.091 | 27.9 | [12 views](best20/08.jpg) · [3DGS orbit](best20/08.mp4) |
| 10 | Pink cone-shaped vase. | 0.095 | 30.3 | [12 views](best20/09.jpg) · [3DGS orbit](best20/09.mp4) |
| 11 | A gray cylinder resembling a lampshade. | 0.095 | 31.7 | [12 views](best20/10.jpg) · [3DGS orbit](best20/10.mp4) |
| 12 | White microphone on a stand. | 0.097 | 29.6 | [12 views](best20/11.jpg) · [3DGS orbit](best20/11.mp4) |
| 13 | A futuristic sniper rifle with an integrated scope and a skeletal stock design. | 0.100 | 24.9 | [12 views](best20/12.jpg) · [3DGS orbit](best20/12.mp4) |
| 14 | A curvy glass bottle with a green cap and a label featuring nutritional facts and fruit imagery. | 0.103 | 25.1 | [12 views](best20/13.jpg) · [3DGS orbit](best20/13.mp4) |
| 15 | A small gun with a blue and green handle and a triangle on it. | 0.103 | 26.8 | [12 views](best20/14.jpg) · [3DGS orbit](best20/14.mp4) |
| 16 | A pink and grey spaceship-like plane with a gun feature. | 0.107 | 27.1 | [12 views](best20/15.jpg) · [3DGS orbit](best20/15.mp4) |
| 17 | A blocky, pixelated Starship Enterprise from Star Trek with twin nacelles and a saucer-shaped main body. | 0.109 | 27.0 | [12 views](best20/16.jpg) · [3DGS orbit](best20/16.mp4) |
| 18 | A modern pendant light with a black, hat-shaped shade. | 0.109 | 32.3 | [12 views](best20/17.jpg) · [3DGS orbit](best20/17.mp4) |
| 19 | A fossilized bone fragment with a robust, slightly curved shaft and an irregular, textured end. | 0.111 | 27.9 | [12 views](best20/18.jpg) · [3DGS orbit](best20/18.mp4) |
| 20 | A weathered, elongated stone tool with a rounded broad end tapering to a narrower, slightly pointed tip. | 0.111 | 28.6 | [12 views](best20/19.jpg) · [3DGS orbit](best20/19.mp4) |

## Effect of the fine-tuned SE2 decoder

Each image has 3 rows of 12 views:

1. SE3D generation decoded with the fine-tuned SE2 decoder.
2. The same SE3D latents (same noise, same caption) decoded with the original SE2 decoder.
3. The real held-out object with that caption.

The fine-tuned decoder removes most of the per-view decoding artefacts. These examples come from an earlier
caption checkpoint (50K steps) with the same sampling settings.

| # | prompt | image |
|---|---|---|
| 1 | A small bowl with geometric and zigzag designs. | [image](decoder_comparison/00.jpg) |
| 2 | A tree stump surrounded by green foliage and moss. | [image](decoder_comparison/01.jpg) |
| 3 | A futuristic, stylized rifle with glowing teal accents and intricate mechanical details. | [image](decoder_comparison/02.jpg) |
| 4 | A brown pickup truck. | [image](decoder_comparison/03.jpg) |
| 5 | A pair of shoes with straps, holes, and pink soles in gray and black variations. | [image](decoder_comparison/04.jpg) |
| 6 | A teal tea cup with a handle. | [image](decoder_comparison/05.jpg) |
| 7 | A deer with green antlers and a cactus on its back. | [image](decoder_comparison/06.jpg) |
| 8 | A small white cubic structure with a wooden staircase leading to an open rooftop platform, surrounded by a railing. | [image](decoder_comparison/07.jpg) |
| 9 | A small, red, rounded robot with yellow legs and a black eye-like feature stands on a flat, dark surface. | [image](decoder_comparison/08.jpg) |
| 10 | A complex, irregular shape with multiple protrusions and indents, resembling an abstract geometric form. | [image](decoder_comparison/09.jpg) |
| 11 | A stylized robotic bear figure with exposed skeletal structures on its limbs and torso, featuring a top hat, blue eyes, and a yellow-and-white color scheme. | [image](decoder_comparison/10.jpg) |
| 12 | A green and white Game Boy, a blue robot, and a blue box with legs. | [image](decoder_comparison/11.jpg) |
