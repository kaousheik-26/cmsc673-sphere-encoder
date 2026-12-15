# se3d: 3D with a frozen Sphere Encoder 2 latent

This package builds 3D tasks on top of the **Sphere Encoder 2 (SE2)** latent. SE2 turns a 256 × 256 image into
a latent of 16 × 16 = 256 tokens × 384 channels on a sphere, and its decoder turns such a latent back into an
image. We keep the SE2 encoder frozen and learn small models that work **inside this latent**:

| # | Task | Input → output | Code | Results |
|---|---|---|---|---|
| 1 | **One image → 3D object** | one photo + any camera → the view from that camera, then a 3D Gaussian splat | [`routes/r3_adapter/`](routes/r3_adapter/) | [`results/one_image_to_3d/`](results/one_image_to_3d/) |
| 2 | **Scene from 2 posed views** (DL3DV) | 2 posed images + a new camera → the new view | [`routes/r4_lvsm/`](routes/r4_lvsm/) | [`results/scene_two_views/`](results/scene_two_views/) |
| 3 | **Text → multi-view 3D object** (SE3D) | a caption → 12 consistent views around an object, then a 3D Gaussian splat | [`routes/r5_se3d/`](routes/r5_se3d/) | [`results/text_to_3d/`](results/text_to_3d/) |

Earlier experiments with a fully frozen SE2 (warp-and-fill, latent search) are documented in
[`docs/early_routes_r1_r2.md`](docs/early_routes_r1_r2.md).

## Headline results (test data never seen in training)

| Task | Test set | Ours | Reference |
|---|---|---|---|
| One image → 3D object | 100 held-out GSO objects | PSNR 18.83 dB, LPIPS 0.157 (3DGS: 18.99 / 0.162) | copy the input photo: 14.49 / 0.233 |
| Scene from 2 views | 250 held-out DL3DV scenes | PSNR 18.45 dB, LPIPS 0.319 | released LVSM: 16.98 / 0.450 |
| Text → 3D object | 2,000 held-out captions (200 scored in full) | text match 38.0%, KID 0.09, 3DGS held-out LPIPS 0.202 | real objects: 65.0%, 0.00, 0.127 |

Each results folder has the tables, per-item metrics (JSON), images and videos.

## Repository layout (what is where)

```
se3d/
├── README.md                 this file: overview, setup, user guide, tests
├── requirements.txt          extra Python packages for se3d (on top of the root requirements.txt)
├── docs/
│   ├── code_map.md           one line per code file: what it does and which task uses it
│   └── early_routes_r1_r2.md Route 1 (warp-and-fill) and Route 2 (latent search): method, results, commands
├── se2/                      SE2 access: frozen encoder / decoder wrapper, sphere maths
├── routes/
│   ├── r3_adapter/           task 1: camera adapter (model, data, train, eval, orbit videos) + README
│   ├── r4_lvsm/              task 2: LVSM-style scene model (model, data, train, eval, render) + README
│   ├── r5_se3d/              task 3: SE3D (model, data, train, sample, scoreboard, metrics) + README
│   └── r1_*.py, r2_*.py      early routes (see docs/early_routes_r1_r2.md)
├── train/ft_decoder_obj.py   SE2 decoder fine-tune on object views (used by task 3)
├── data/                     dataset preparation: G-Objaverse, GSO renders, DL3DV, CO3D, captions
├── geometry/                 cameras, Plücker rays, depth, point clouds, warping, mesh rendering
├── gs/                       3D Gaussian splat fitting and rendering (gsplat)
├── eval/                     image metrics (PSNR, SSIM, LPIPS), KID, video panels, visual hull
├── probes/                   small diagnostic scripts used while debugging the early routes
├── results/                  result tables, metric JSONs, images and videos for every task
└── tests/                    unit tests (pytest), one test file per code file; see tests/README.md
```

Each task folder has its own README with the method, every file, data paths, exact training and evaluation
commands, weights, results and tests. [`docs/code_map.md`](docs/code_map.md) lists every code file of the
package in one table.

## Setup

```bash
pip install -r ../requirements.txt       # SE2 requirements (repository root)
pip install -r se3d/requirements.txt     # se3d extras: gsplat, lpips, trimesh, ...
```

- Tested with Python 3.11, PyTorch 2.6 + CUDA 12.4, gsplat 1.5.3.
- SE2 weights: download the Large ImageNet 256px fd-lite checkpoint from the Model Zoo in the root
  [`README.md`](../../README.md). `se3d/se2/wrapper.py` loads it as `SE2("large-fdlite-256")` from
  `<DEFAULT_WORKSPACE>/experiments/sphere2-large-imagenet-fd-lite-256px`; set `DEFAULT_WORKSPACE` at the top of
  that file.
- Data and weight paths of our runs are cluster paths (`/fs/...`). They are set at the top of the files that use
  them and listed in each task README.

## User guide (short)

All commands run from `03_3d_visualization/` (the folder that contains `se3d/`):
`cd 03_3d_visualization`. The shared `sphere` package at the repository root is found automatically.

```bash
# Task 1: one photo -> new views + 3D Gaussian splat + 360-degree video, scored against the true mesh
python -m se3d.routes.r3_adapter.orbit_gs --help

# Task 2: 2 posed views -> new views; held-out evaluation and new camera paths
python -m se3d.routes.r4_lvsm.eval_unseen --help
python -m se3d.routes.r4_lvsm.render_traj --help

# Task 3: caption -> 12 views of an object; showcase with free-text prompts
python -m se3d.routes.r5_se3d.show --ckpt <se3d_ckpt> --decoder_ckpt <decoder_ckpt> --dec_angle 20 --w 3 --out <dir>
```

Every script prints its options with `--help`, and every file starts with a header that says what it does,
how to run it and what it writes. Training commands that reproduce our models are in the task READMEs:

- task 1: [`routes/r3_adapter/README.md`](routes/r3_adapter/README.md#user-guide)
- task 2: [`routes/r4_lvsm/README.md`](routes/r4_lvsm/README.md#training)
- task 3: [`routes/r5_se3d/README.md`](routes/r5_se3d/README.md#commands-best-pipeline)

## Tests

```bash
python -m pytest se3d/tests -q            # all unit tests, CPU, under a minute
python -m pytest se3d/tests -q -m gpu     # only the tests that need a CUDA GPU (3DGS, mesh rendering)
```

The tests check single functions with tiny synthetic inputs (fake SE2, tiny models, synthetic object folders
and scenes). They need no dataset, no GPU and no downloads. Tests that need a GPU or real weights are skipped
when those are missing. See [`tests/README.md`](tests/README.md) for the list of test files.
