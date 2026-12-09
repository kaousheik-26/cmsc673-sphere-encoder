# Methodology animations (Manim Community)

Presentation clips for the SE2-latent image-to-video project, one Manim `Scene` class per deck slot. All scenes use
the same look: deep navy background (`#14213D`), warm amber accent (`#FCA311`), soft white text, MathTex for every
equation. Each scene is 1920×1080 at 30 fps, has no sound, and draws everything itself (no external assets).

| Scene (output) | Deck slot | Length | What it shows |
|---|---|---|---|
| `SE2Sphere` | slide 3 | ~28 s | A frame goes through the frozen encoder and becomes 256×384 tokens. The tokens lie on the √L sphere, L = 98,304, and the frozen decoder maps them back to an image. Then a 3-D sphere of frames appears, with frame 0's point z₀ and the tangent plane at z₀. The log map unrolls an arc into a tangent vector, and the exp map wraps one back onto the sphere (both formulas are shown). A clip is drawn as a path on the sphere and as a curve in the plane, y_k = log(z_k)/s_k and ẑ_k = exp(s_k ŷ_k). |
| `FrameNetMean` | slide 7 | ~17 s | The FrameNet v1 pipeline: z₀ → f_θ → ŷ₁…ŷ₃₂ → exp map → frozen decoder. Five plausible futures fan out from frame 0 in the tangent plane. MSE regression lands on E[y given z₀], a short step to their average, and the decoded output is drawn as a ghost (the "haze"). |
| `TangentFlow` | slide 8 | ~20 s | Flow matching in the tangent plane. The source is x⁰ = σε (frame 0 plus noise, σ = 0.5). The straight path is x_τ = (1−τ)x⁰ + τy, with a live τ readout. The network uses x-prediction, ŷ = f(x_τ, τ, z₀), and the velocity is computed as v = (ŷ − x_τ)/(1−τ). Sampling takes 25 Euler steps. The scene ends with x- vs v-prediction: v-prediction has to copy the noise, and the one-clip latent error is 1.2° vs 7.7°. |
| `ThreeLosses` | slide 10 | ~12 s | Three cards for right place (L_sphere), right look (L_pixel, L1 + LPIPS against the real frame) and right movement (L_motion with Δy_k). The total is L = L_sphere + λ·w·L_pixel + μ·L_motion with λ = 0.3 and μ = 1. The pixel weight is w = 1 for FrameNet and w = τ for FrameFlow. |
| `SpaceTimeST` | slide 13 | ~13 s | ClipFlowNet, the 309 M space-time transformer (width 1024, 16 heads, 8 spatial+temporal block pairs). Its input is a 32-frame × 256-token grid, with z₀'s tokens added to every frame. A cursor walks the 16-block strip while the attention pattern alternates: within one frame (spatial) and across frames at one token position (temporal). FrameNet-ST uses x = 0, τ = 1 and FrameFlow-ST uses x = x_τ. All 32 frames come out in one pass. |
| `MeanCollapse` | slide 16 | ~13 s | The diagnosis, with both models on one tangent plane. FrameNet's regression arrow lands on E[y given z₀]. FrameFlow at τ≈0 sees almost pure jitter, so ŷ ≈ E[y given z₀], and its Euler trails from six noisy starts all converge on that mean. The result is six seeds, six samples and one haze. |
| `FrameNetPF` | slide 18 | ~11 s | The per-frame pipeline: (z₀, k) → adaLN-Zero DiT (12 blocks, width 768, with k fanning into every block) → ŷ·s_k → exp map → fine-tuned decoder D → x̂_k, 130.7 M parameters. Below it, one 4 s clip (32 frames at 8 fps) has K = 8 frames sampled, one per block of 4, and 4 of them are ringed as decoded for the pixel loss. |
| `TrajectoryMatrix` | slide 19 | ~20 s | The four FrameNet-PF losses with weight bars: pixel 1.0, latent 0.1 (SmoothL1 + per-token cosine), trajectory 0.6 and consistency 0.001, then the total. Next, a real path and a predicted path that sit at the same distance from frame 0 but point the wrong way. Their 9×9 pairwise-angle matrices A and Â are built cell by cell, with row 0 = distance from frame 0 and the cells beside the diagonal = steps. In \|Â − A\|, row 0 is ≈ 0 and everything else is not. The scene closes with the step-direction cosine (logged as a diagnostic, not trained). |
| `Journey` | extra | ~18 s | Timeline: AI-generated video probes → FrameNet (UCF-101 HorseRiding) → FrameFlow (UCF-101) → Animal Kingdom FrameNet-ST / FrameFlow-ST → FrameNet-PF. |

Outputs (after `render.sh`): `out/<Scene>.mp4` (1080p30) and `out/<Scene>.png` (last frame, the poster still), for
example `out/SE2Sphere.mp4` and `out/SE2Sphere.png`.

## Files

- `se2_scenes.py`: the nine scenes.
- `se2_style.py`: palette, fonts, the LaTeX template, the caption mixin and the drawing helpers.
- `render.sh`: creates the Manim env, checks LaTeX, renders the videos and stills, and copies them to `out/`.

## Rendering

Run it on a compute node inside an allocation you already hold. It needs no GPU, and it refuses to run outside SLURM.

```bash
srun --jobid=<job> --overlap -c 8 --mem=16G \
     bash /fs/gamma-projects/audio/aryanvib/cmsc673-sphere-encoder/presentation/manim/render.sh

# some scenes only
srun --jobid=<job> --overlap -c 8 --mem=16G bash .../presentation/manim/render.sh ThreeLosses MeanCollapse

# quick 480p15 preview
QUALITY=l FPS=15 srun --jobid=<job> --overlap -c 8 --mem=16G bash .../presentation/manim/render.sh SE2Sphere
```

What it does:

1. **Env, first run only.** It runs `conda create -p /fs/nexus-scratch/aryanvib/pylibs/manim` from conda-forge only, with
   python 3.11 and `manim>=0.18.1,<0.20` (cairo, pango and ffmpeg come along). If that fails, it falls back to
   conda-forge python + cairo/pango/pycairo/ffmpeg plus `pip install manim` inside the same new prefix. No existing env is
   modified. Package and pip caches go to `/fs/nexus-scratch/aryanvib/cache/`. This step needs internet on the compute
   node and about 1.5 GB of scratch.
2. **LaTeX.** It compiles the scenes' exact TeX template with `/usr/bin/latex` and `dvisvgm`. If that fails, it exports
   `SE2_NO_LATEX=1` and the scenes draw every equation with plain unicode `Text`. The fallback is uglier, but the scenes
   still render.
3. **Render.** It runs `manim render -qh --fps 30` per scene, `JOBS` at a time (default: half the allocated CPUs). Each
   scene gets its own media dir under `/fs/nexus-scratch/aryanvib/manim_media/se2/<Scene>`, with logs in `.../logs/`. It
   copies `<Scene>.mp4` to `out/`, then runs `manim render -qh -s` for the poster still, which becomes `out/<Scene>.png`.

Note: `-qh` alone is 1080p **60** in Manim CE. The script adds `--fps 30` to get 1080p30.

## Notes

- The cluster's TeX Live has no `standalone.cls` or `preview.sty`, which Manim's default template needs. `se2_style.py`
  therefore sets `config.tex_template` to an `article` + `amsmath`/`amssymb` + `\pagestyle{empty}` template. dvisvgm
  crops to the glyphs, and this was checked with latex + dvisvgm on the login node.
- Fonts: the scenes register Inter from `/fs/nexus-scratch/aryanvib/fonts/inter` when it is there (override with
  `SE2_FONT_DIR`) and otherwise use DejaVu Sans.
- `SE2Sphere` is a `ThreeDScene` (Cairo renderer, a 32×16-face sphere) and is the slowest to render.
