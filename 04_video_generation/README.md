# 04 · Video generation from a single frame

Every picture the Sphere Encoder 2 (SE2) sees becomes a point on a sphere, so a video becomes a path on that sphere.
This study asks: **shown only the first frame of a video, can a small model guess where the later frames go**, and
render them with the SE2 decoder?

- **First runs (16 new generated clips).** FrameNet (one-arrow predictor, 10 M and 106 M parameters) and RotNet
  ("how far" and "which way" heads). The models learn how far a video moves but not which way (direction about 82°
  off, where 90° is a blind guess), so on new clips they lose to simply freezing the first frame (13.6° vs 20.4° to
  21.9° angle error). Given the true direction, RotNet drops to 4.5°. See [`pages/README.md`](pages/README.md).
- **Animal Kingdom, per-frame models.** FrameNet-PF (regression) and FrameFlow-PF (flow matching) predict each of 32
  frames (8 fps, 4 s) from frame 0's latent on the tangent plane, with the SE2 decoder fine-tuned jointly; FrameNet-AR
  and FrameFlow-AR are autoregressive variants. The 200k-step FrameFlow-PF run turns one real frame into 4 s of
  plausible animal motion: test clips improve as much as train clips, FD-DINO is well below freezing (27.8 vs 41.7),
  but LPIPS stays above freezing (0.394 vs 0.345) and the motion direction is about 74° off. See
  [`docs/AK_FRAMENET_PF.md`](docs/AK_FRAMENET_PF.md).
- **Half-image completion (`halfsphere`).** Given half an image, find SE2 latents that complete it (Repaint, Ridge Map,
  Steer; optimisation only). The set of answers is huge (about 97,600 of 98,303 directions leave the observed half
  unchanged), Repaint is not contractive, and Steer fits the observed half best. See
  [`docs/HALFSPHERE.md`](docs/HALFSPHERE.md) and [`docs/RESULTS.md`](docs/RESULTS.md).

| Folder | What |
|---|---|
| [`spherevideo/`](spherevideo/) | video models on the SE2 sphere: FrameNet, RotNet, FrameFlow, FrameNet/FrameFlow-PF, -AR, -CAR, joint, LVSM-PF; UCF-101 data, baselines |
| [`halfsphere/`](halfsphere/) | SE2 backbone wrapper, sphere geometry, masks, metrics, run records; Repaint / Ridge Map / Steer |
| [`scripts/`](scripts/) | data pipelines (`ucf101_*`, `ak_*`), trainers (`train_*`), evaluation and rendering; `ak_launch/` cluster launchers, `review/` diagnostics, `ak_analysis/`, `baseline_i2v/`, `synth/` |
| [`tests/`](tests/) | unit tests (CPU, dummy backbone) |
| [`docs/`](docs/) | write-ups: Animal Kingdom models and results, halfsphere guide and results, reconciliation with the SE2 code |
| [`pages/`](pages/) | HTML results pages with clips and animations ([`pages/README.md`](pages/README.md)) |
| [`presentation/manim/`](presentation/manim/) | Manim animations of the method ([README](presentation/manim/README.md)) |

## Running

Run commands from the **repository root** (where `workspace/` and `_setup/` live; the scripts' default data,
checkpoint and output paths are relative to it) with this folder on `PYTHONPATH`. The packages add the root to
`sys.path` themselves, so the shared `sphere` package is found automatically:

```bash
export PYTHONPATH=04_video_generation
python 04_video_generation/scripts/train_ak_pf_flow.py --help     # every script prints its options
python -m spherevideo.frameflow_ar                                  # CPU self-test
python -m pytest 04_video_generation/tests -q                       # unit tests (CPU, ~15 s)
```

The tests also run from inside this folder (`cd 04_video_generation && python -m pytest tests -q`). `test_video.py`
needs `ffmpeg` on `PATH`. Full training and evaluation commands are in [`docs/AK_FRAMENET_PF.md`](docs/AK_FRAMENET_PF.md)
and [`docs/HALFSPHERE.md`](docs/HALFSPHERE.md). To view the results pages: `cd 04_video_generation/pages && python -m
http.server 8000 --bind 127.0.0.1`.
