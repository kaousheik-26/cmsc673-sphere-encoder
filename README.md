## Working code for CMSC673 Capstone in Machine Learning
All team members have a separate branch (dev-<member_name>), making progress on different threads of the same project parallely.

### Inverse problems (branch dev-apoorva)

Can the pretrained Sphere Encoder repair damaged images (blur, noise, haze, overexposure)? The user guide, results, setup and commands to reproduce everything are in [inverse/README.md](inverse/README.md). In short:

- `sphere_ir/` is the shared library (damage models, the restoration loop, the one-step latent fix, metrics, figures)
- `inverse/`, `baselines/` and `splat/` hold the experiments, one script each
- `python inverse/serve.py` shows the results page at http://localhost:8000
- `python -m pytest` runs the unit tests (CPU only, no checkpoint needed)


## Sphere Encoder 2

> **3D tasks with the SE2 latent** (one image → 3D object, scene from 2 posed views, text → multi-view 3D object)
> live in [`se3d/`](se3d/). Start with [`se3d/README.md`](se3d/README.md); results are in [`se3d/results/`](se3d/results/).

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
