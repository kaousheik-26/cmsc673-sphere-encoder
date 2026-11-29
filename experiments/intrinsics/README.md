# Scene-property offsets in spherical latent space

**Can one learned latent transformation make a frozen RGB autoencoder output depth,
surface normals, or segmentation?** We encode an RGB image, move its representation
on the global latent sphere, and decode with the original frozen decoder. A shared
edit learns one direction and one movement size across images; it receives no target
at inference. Geodesic edits project the learned direction onto each input's tangent
plane, so the local movement depends on the input even though the learned parameters
are shared. We compare these with addition followed by normalization, conditioned
edits, direction dictionaries, and separate prediction heads.

**The strongest evidence is approximate teacher-depth extraction and binary sky-mask
extraction.** Normal improvements are modest, full 150-class segmentation fails,
and transfer to fresh categories and measured geometry is limited. Geodesic movement
does not consistently outperform normalized addition. The results do not establish
a universal scene-intrinsic direction or calibrated metric depth.

This README consolidates the original study and the completed follow-up. Its
companion script is [reproduce.py](reproduce.py). Existing detailed reports and
figures remain the source evidence; the PPT is a separate later deliverable.

## What was tested

| Study | Data and protocol |
| --- | --- |
| Depth feasibility | 12 images; supply each teacher depth map to the frozen autoencoder and test reconstruction. No RGB-to-depth offset is learned. |
| Original property study | 144 images: 72 train, 24 validation, 24 held-out images from familiar categories, 24 images from categories absent from edit training. |
| Fresh follow-up | Retain the 72/24 train/validation images; evaluate 96 fresh familiar-category and 96 fresh new-category images. Normals and binary training comparisons retain the original splits; sky edits also receive a fresh-image audit without retraining. |
| Follow-up training | 66 runs: 42 depth, 12 normals, 12 binary sky; three seeds per configuration, 400 optimizer steps. |
| Independent measured-depth pilot | All 42 depth checkpoints evaluated without adaptation on 80 DIODE images, four per scan across six scenes. |

The Sphere2 base ImageNet 256px checkpoint uses strict EMA loading, null class
conditioning, decoder angle zero, `[B,256,384]` latents, and the global sphere.
Encoder and decoder remain frozen. A shared editor has 98,305 learned parameters.
Validation selects checkpoints; evaluation targets never condition the deployed edit.
Per-image target-informed optimization is a diagnostic reference, not a shared model.

Image paths and exact cropped-image overlaps are rejected. Near duplicates and
encoder-pretraining overlap were not audited. Category-held-out ImageNet images
are not an independent-domain benchmark.

## Important results

### 1. Depth maps are representable; shared RGB edits recover approximate depth

On the 12-image feasibility pilot, supplying the depth map to the autoencoder gives
RGB MSE **0.005325**, versus **0.087314** for a target-mean constant, and grayscale
Pearson **0.987227**. Reconstruction beats that constant on 12/12 images. This tests
the target encoding, not depth inference from RGB.

Original shared-edit results, means over three seeds; lower MSE is better:

| Method | Familiar held-out MSE (24) | Original new-category MSE (24) | New-category Pearson |
| --- | ---: | ---: | ---: |
| Training depth template | 0.08411 | 0.05311 | 0.7445 |
| Random geodesic edit at learned size | 0.22598 | 0.20097 | -0.1305 |
| Shared geodesic edit | 0.03951 | 0.02690 | 0.8782 |
| Shared normalized addition | 0.03691 | 0.02585 | 0.8813 |

The geodesic edit's own-target MSE is 0.02690 versus 0.06752 with cyclically shuffled
targets, supporting image-specific agreement beyond a fixed template. Targets are
Depth Anything V2 predictions, normalized per image by 1st/99th percentiles and
repeated in RGB. Values are relative, not meters. Texture and geometric errors remain.

[Feasibility figure](assets/depth-feasibility/overview.png) ·
[Shared-depth figure](assets/shared-depth/geodesic_seed673_overview.png) ·
[Detailed original report](FINAL_REPORT.md)

### 2. More elaborate edits do not consistently improve fresh depth transfer

Fresh teacher-target RGB MSE, means over three seeds:

| Method | Fresh familiar (96) | Fresh new categories (96) |
| --- | ---: | ---: |
| Shared geodesic | 0.03246 | 0.05444 |
| Geodesic, conditioned size | 0.03491 | 0.05738 |
| Geodesic, compact four-direction dictionary | 0.03038 | 0.05696 |
| Shared addition | 0.03153 | 0.05469 |
| Linear probe | 0.06105 | 0.10542 |
| Nonlinear probe | 0.04060 | 0.07135 |

The compact four-direction geodesic improvement on familiar categories has a paired
category-bootstrap 95% difference interval **[-0.003989, 0.000077]**, including zero;
its new-category result is worse. This exploratory interval is not corrected for
multiple comparisons. Factorization changes dictionary structure as well as parameter
count. Original and fresh evaluation sets differ in composition; their scores are
not interchangeable. Matched tangent addition is mathematically equivalent to the
geodesic construction here, not a separate empirical competitor.

![Depth complexity comparison](../followup/assets/05-depth-complexity.png)

### 3. Binary sky extraction works, with a clear category-transfer drop

Sky is ADE20K label ID 2, versus every other pixel. Threshold the mean RGB decoder
output at 0.5. Raw outputs retain texture. Pooled sky-class IoU below averages three
seeds for learned/random methods; fixed controls are evaluated once.

| Method | Original unseen (24) | Fresh familiar (96) | Fresh new categories (96) |
| --- | ---: | ---: | ---: |
| Zero edit | 0.2934 | 0.4241 | 0.1421 |
| Training template | 0.1013 | 0.1133 | 0.0560 |
| Random addition at learned size | 0.2218 | 0.3063 | 0.1073 |
| Shared geodesic | 0.8011 | 0.7547 | 0.3705 |
| Shared addition | 0.8077 | 0.7547 | 0.4129 |
| Linear probe | 0.7337 | 0.7505 | 0.3562 |
| Nonlinear probe | 0.7691 | 0.7997 | 0.3720 |

Fresh new-category addition IoU is 0.4129 against its own targets versus 0.2096
against shuffled targets. This supports image-specific extraction, while the large
transfer drop and bright-background false positives constrain generality. Binary
sky masks do not establish general foreground extraction or 150-class segmentation.
Probes bypass the decoder and are not exactly matched in capacity to the editor.

![Sky successes and failures](../followup/assets/01-sky-successes-and-failures.png)

[Full fresh audit](../followup/assets/02-fresh-sky-audit.png) ·
[Aggregate sky chart](../followup/assets/04-sky-performance.png)

### 4. Normals improve modestly; multiclass segmentation remains unsuccessful

| Normal method | Original held-out mean angular error | Original new-category error |
| --- | ---: | ---: |
| Training spatial template | 27.91° | 30.83° |
| Shared geodesic, original RGB loss | 24.08° | 27.35° |
| Shared addition, original RGB loss | 23.29° | 27.63° |
| Shared geodesic, matched cosine loss | 24.01° | 27.43° |
| Shared addition, matched cosine loss | 23.34° | 27.14° |
| Nonlinear probe, cosine loss | 22.79° | 26.93° |

These are exploratory Marigold teacher-normal comparisons on the original images,
without measured normal ground truth. Matched loss does not materially change the
picture; a nonlinear prediction head is competitive or slightly better.

For **150-class segmentation**, original new-category mIoU is **0.00234** for the
geodesic RGB-loss edit and **0.00418** for addition with categorical loss. A separate
linear probe reaches **0.08427** (39.22% pixel agreement), indicating accessible label
information but weak overall segmentation. Shared edits have negligible overlap;
colored decoder output alone is not evidence of successful segmentation.

[Normal examples](assets/surface-normals/geodesic_unseen_overview.png) ·
[Segmentation failure](assets/segmentation-categorical-loss/addition_unseen_overview.png) ·
[Separate linear probe](assets/segmentation-probe/unseen_120.png)

### 5. Measured-depth transfer is weak

DIODE results, three-checkpoint means for trained methods; lower normalized inverse
MSE and higher correlation are better:

| Method | Normalized inverse MSE | Inverse Pearson |
| --- | ---: | ---: |
| Training template | 0.11185 | 0.1350 |
| Shared geodesic | 0.12104 | 0.2202 |
| Shared addition | 0.11831 | 0.2225 |
| Linear probe | 0.09504 | 0.3683 |
| Nonlinear probe | 0.08582 | 0.3955 |
| Pinned depth teacher reference | 0.08227 | 0.5926 |

Every tested editor has worse normalized inverse MSE than the training template on
this pilot, despite higher correlation. Direct probes transfer better. Measured
inverse-depth metrics use valid pixels and a 256px center crop; these are not
calibrated metric-depth scores or standard full-DIODE results. Oracle affine
alignment diagnostics must not be confused with deployable predictions.

[Measured-depth figure and display caveats](../followup/assets/README.md#3-measured-depth-transfer)

## Reproduce and audit

Run from the repository root. The script has four modes:

```sh
# Standard library only: verify the 66-row run ledger and all 25 figure files.
python experiments/intrinsics/reproduce.py verify

# Installed torch, NumPy, pytest required; no checkpoint or GPU needed.
python experiments/intrinsics/reproduce.py test

# Original ignored source PNGs plus matplotlib, NumPy, Pillow required.
# Rewrites the five follow-up figure files in place; does not retrain models.
python experiments/intrinsics/reproduce.py figures
```

`verify` checks ledger completeness, unique expected configurations, frozen-weight
flags, figure counts, and absence of exact duplicates of original figures. It
prints SHA-256 hashes; it does **not** independently recompute metrics from model
outputs or certify that image bytes match a separately signed historical release.
Charts use the rounded report tables; their generator records source provenance.

### Inputs and environment for training

Use a separate CUDA environment. [requirements-inference.txt](requirements-inference.txt)
and the [recorded environment](../followup/FOLLOWUP_ENVIRONMENT.json) document the
original Linux GPU run. Choose a compatible PyTorch/CUDA build and install pytest
for CPU tests. Figure generation additionally needs matplotlib. The historical
source hashes predate the folder move and are provenance, not current-code hashes.

The full follow-up rerun requires external inputs, not distributed in Git:

- Sphere2 base ImageNet 256px EMA checkpoint, with `cfg.json` one directory above
  `ckpt/` (for example `model/ckpt/ep0299.pth` and `model/cfg.json`).
- Fresh depth `pairs.pt`: 72 train, 24 validation, 96 test, 96 unseen images.
- Original normal `pairs.pt`: original 72/24/24/24 split and teacher targets.
- Original segmentation `pairs.pt`: same original split, including integer labels;
  the script derives binary sky targets from label 2.
- Fresh segmentation `pairs.pt`: retained train/validation labels and fresh 96/96
  evaluation labels aligned to the fresh depth manifest.
- Official DIODE validation RGB, depth arrays, and validity masks; the reported
  archive MD5 is `5c895d09201b88973c8fe4552a67dd85`.
- The original image files for regenerating caches, and a teacher-model cache.
  The fresh segmentation preparation currently uses `local_files_only=True`, so
  its pinned teacher weights must already be downloaded.

Caches contain trusted tensor data, manifest paths, split membership, and crop
hashes. The published metrics CSV records pair-file hashes. Preserve original caches
for faithful membership; supplying different data does not reproduce the reported
numbers. Exact bitwise reproducibility across devices and software is not promised.

### Plan and run the 66-run follow-up

```sh
python experiments/intrinsics/reproduce.py followup \
  --checkpoint /data/model/ckpt/ep0299.pth \
  --depth-pairs /data/fresh-depth/pairs.pt \
  --normal-pairs /data/original-normals/pairs.pt \
  --binary-pairs /data/original-segmentation/pairs.pt \
  --fresh-binary-pairs /data/fresh-segmentation/pairs.pt \
  --diode-root /data/diode/val \
  --cache-dir /data/teacher-cache \
  --output-dir /data/new-followup-run
```

The default prints a plan without writing files, loading models, or requiring the
example paths to exist. **Append `--execute` to launch training.** Use a new output
directory. Execution is sequential and stops on the first failure; failed outputs
are retained for diagnosis, and restarting requires a new directory. Each child
process writes a numbered log. `reproduction.json` records input and source hashes,
Git revision/status, installed packages, device, exact commands, progress, and errors.
`SUMMARY.md` and `SUMMARY.json` aggregate completed outputs. Final checks require
66 training runs and 42 evaluations on the 80-image DIODE pilot.

The plan runs six depth editors with both movements plus two probes; shared
normal/sky edits with both movements plus two probes each; original/fresh sky
controls; DIODE evaluation of all depth checkpoints; and the pinned teacher reference.
Seeds are 673/674/675, with 400 Adam steps, validation every 50 steps, microbatch one
and accumulation four. Only validation selects checkpoints. The existing trainer
sets learning rates and gradient clipping; this wrapper does not replace it.

This is a **cached-data follow-up rerun**, not an automatic regeneration of every
original experiment. It does not rebuild the original 12-image feasibility pilot,
original normal/multiclass results, or original input selection from a fresh checkout.
Those require original manifests, images, and recorded teacher revisions. Their
entry points remain available:

| Stage | Module (`python -m … --help`) |
| --- | --- |
| Supplied-depth feasibility | `experiments.intrinsics.depth_feasibility` |
| Original shared depth and initial pairs | `experiments.intrinsics.train_shared_depth` |
| Original normals, depth category audit, segmentation pairs | `experiments.intrinsics.complete_properties` |
| Categorical segmentation / separate probe | `experiments.intrinsics.categorical_segmentation` / `experiments.intrinsics.segmentation_probe` |
| Original diagnostic controls | `experiments.intrinsics.audit_controls` |
| Fresh depth cache | `experiments.followup.prepare_followup_pairs` |
| Fresh segmentation cache | `experiments.followup.prepare_binary_followup` |

Fresh depth uses sampler seed **20261027**, eight new images per category, retaining
original train/validation and excluding prior paths/exact crops. Pinned depth teacher:
`5426e4f0f36572d16453bbda7a8389317b1bef99`. Pinned fresh segmentation teacher:
`489d5cd81a0b59fab9b7ea758d3548ebe99677da`. Original normal/segmentation preparation
resolves teacher revisions at execution and records them; without the original
revision/cache it cannot guarantee historical targets. `pilot12.json` has
cluster-specific paths and must not be treated as a portable data distribution.

## Evidence index

- [Original final report](FINAL_REPORT.md) and [depth feasibility](DEPTH_RESULTS.md).
- [Full follow-up findings](../followup/FOLLOWUP_FINDINGS.md),
  [66-run metrics](../followup/FOLLOWUP_METRICS.csv), and
  [original execution environment](../followup/FOLLOWUP_ENVIRONMENT.json).
- [20 original figures](assets/README.md) and
  [5 follow-up figures with captions and provenance](../followup/assets/README.md).

Generated datasets, caches, checkpoints, and full run outputs remain outside Git.
The local follow-up protocol is not required by this README or wrapper and remains
excluded from the release as requested.
