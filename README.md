## Working code for CMSC673 Capstone in Machine Learning

What can a pretrained **Sphere Encoder 2 (SE2)** latent do beyond generating images? This repository collects five
threads of the project. Each one lives in its own numbered folder with its own README (user guide), code and unit
tests. The shared SE2 code (`sphere/`, `train.py`, `sample.py`, `edit.py`, `scripts/`) stays at the repository root
and is used by all five.

**Website:** https://kaousheik-26.github.io/cmsc673-sphere-encoder/ (one project page covering all five studies, with figures,
videos and audio). Its source is in [`website/`](website/); rebuild and publish it with `bash website/build.sh --publish`.

| # | Folder | Question | Start here |
|---|---|---|---|
| 01 | [`01_intrinsic/`](01_intrinsic/) | **Intrinsic properties of the latent.** Can a latent edit turn an RGB image into depth, normals or segmentation? Is the latent space biased toward one direction? Is the content code stable across an A → B → A class round trip? | [`01_intrinsic/README.md`](01_intrinsic/README.md) |
| 02 | [`02_image_restoration/`](02_image_restoration/) | **Image restoration / inverse problems.** Can SE2 repair damaged images (blur, noise, haze, overexposure) and Gaussian-splatting artifacts, compared with restoration baselines? | [`02_image_restoration/README.md`](02_image_restoration/README.md) |
| 03 | [`03_3d_visualization/`](03_3d_visualization/) | **3D with the SE2 latent.** One image → 3D object, a scene from 2 posed views, text → multi-view 3D object. | [`03_3d_visualization/README.md`](03_3d_visualization/README.md) |
| 04 | [`04_video_generation/`](04_video_generation/) | **Video generation from a single frame.** A video is a path on the SE2 sphere: shown only the first frame, can a small model (FrameNet, RotNet, FrameFlow) predict where later frames go, on generated clips and Animal Kingdom? Plus half-image completion (`halfsphere`). | [`04_video_generation/README.md`](04_video_generation/README.md) |
| 05 | [`05_audio_visual_generation/`](05_audio_visual_generation/) | **Audio and audio-visual generation.** Text → sound as mel spectrograms in the SE2 image/latent space, and "images that sound" (one canvas that is both a picture and a spectrogram). | [`05_audio_visual_generation/README.md`](05_audio_visual_generation/README.md) |

```
.
├── 01_intrinsic/                 depth / normals / segmentation probes, latent bias, round-trip prior
├── 02_image_restoration/         inverse problems: sphere_ir library, inverse/, baselines/, splat/, tests/
├── 03_3d_visualization/          se3d package: image->3D, two-view scenes, text->3D
├── 04_video_generation/          spherevideo / halfsphere: single-frame -> video, result pages
├── 05_audio_visual_generation/   audio_text: text-to-audio and images that sound
├── sphere/  train.py  sample.py  edit.py  cli_utils.py  scripts/  fdr6/   shared SE2 code (upstream)
└── workspace/                    (git-ignored) checkpoints, datasets and outputs used by all folders
```

**Tests** run per folder (each folder has its own requirements):

```bash
PYTHONPATH=01_intrinsic python -m pytest 01_intrinsic/experiments
python -m pytest 02_image_restoration
cd 03_3d_visualization && python -m pytest se3d/tests -q && cd ..
python -m pytest 04_video_generation/tests -q
cd 05_audio_visual_generation/audio_text && python -m pytest && cd -
```

Each team member works on a separate branch (`dev-<member_name>`); finished work is merged into `main` and placed
in the matching numbered folder.

## Sphere Encoder 2

### Installation

```bash
pip install -r requirements.txt
```

### Model Zoo

Download checkpoints from [here](https://huggingface.co/tomg-group-umd/sphere2) and place each folder under `workspace/experiments`.

| Model | flowers-256px | flowers-512px | imagenet-256px | imagenet-512px |
| :---- | :-----------: | :-----------: | :------------: | :------------: |
| Base  | [ckpt](https://huggingface.co/tomg-group-umd/sphere2/tree/main/sphere2-base-flowers-256px) | [ckpt](https://huggingface.co/tomg-group-umd/sphere2/tree/main/sphere2-base-flowers-512px) | [ckpt](https://huggingface.co/tomg-group-umd/sphere2/tree/main/sphere2-base-imagenet-256px) | [ckpt](https://huggingface.co/tomg-group-umd/sphere2/tree/main/sphere2-base-imagenet-512px) |
| Large | [ckpt](https://huggingface.co/tomg-group-umd/sphere2/tree/main/sphere2-large-flowers-256px) | [ckpt](https://huggingface.co/tomg-group-umd/sphere2/tree/main/sphere2-large-flowers-512px) | [ckpt](https://huggingface.co/tomg-group-umd/sphere2/tree/main/sphere2-large-imagenet-256px) | [ckpt](https://huggingface.co/tomg-group-umd/sphere2/tree/main/sphere2-large-imagenet-512px) |

Models trained with $\mathcal{L}_{\mathrm{fd\text{-}lite}}$:

| Model | imagenet-256px | imagenet-512px |
| :---- | :------------: | :------------: |
| Base  | [ckpt](https://huggingface.co/tomg-group-umd/sphere2/tree/main/sphere2-base-imagenet-256px-fdlite) | [ckpt](https://huggingface.co/tomg-group-umd/sphere2/tree/main/sphere2-base-imagenet-512px-fdlite) |
| Large | [ckpt](https://huggingface.co/tomg-group-umd/sphere2/tree/main/sphere2-large-imagenet-256px-fdlite) | [ckpt](https://huggingface.co/tomg-group-umd/sphere2/tree/main/sphere2-large-imagenet-512px-fdlite) |

### Sampling

```bash
bash scripts/sample_flowers.sh
```

---

### ImageNet

Organize [ImageNet](https://image-net.org/download) dataset as follows:

```
workspace/datasets/imagenet
├── train.json
├── val.json
└── images
    ├── train
    │   ├── n01440764
    │   └── ...
    └── val
        ├── n01440764
        └── ...
```

Json files can be downloaded from [here](https://huggingface.co/tomg-group-umd/sphere2).

### Training

```bash
bash scripts/train_imagenet_512px.sh
```

### Evaluation

