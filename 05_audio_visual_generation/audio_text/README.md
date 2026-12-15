# audio_text: text-to-sound with the Sphere Encoder (SE2)

User guide for the `audio_text/` code: text-conditioned sound generation in the image / latent space of
Sphere Encoder 2, and a distilled "images that sound" model.

Contents

1. [Overview](#1-overview)
2. [Requirements and setup](#2-requirements-and-setup)
3. [Data](#3-data)
4. [Experiments, step by step](#4-experiments-step-by-step)
5. [Outputs](#5-outputs)
6. [Results summary](#6-results-summary)
7. [Testing](#7-testing)
8. [File map](#8-file-map)
9. [Known limitations](#9-known-limitations)

---

## 1. Overview

SE2 (`sphere2-large-imagenet-fd-lite-256px`) is a class-conditional ImageNet image generator: an encoder maps a
256 x 256 image to a latent on a sphere (256 tokens x 384 channels), and a decoder maps a (noised) latent back to an
image. This project uses it for **sound**:

```
AudioSet / AudioCaps clip -> mono 22.05 kHz -> BigVGAN log-mel (80 bands, hop 256)
  -> 768 frames (8.9 s) laid out as 3 stacked 80 x 256 strips in one 256 x 256 grey image   (audiomel.py)
  -> SE2 encoder / decoder (or a model in the SE2 latent space)
  -> image -> mel -> BigVGAN v2 22 kHz vocoder -> audio
```

The image mapping is exactly invertible, with one global loudness scale (log-mel `LO = log 1e-5` ... `hi = 1.5`),
so loudness is part of what the model learns. Text conditioning uses 512-d CLAP (`laion/clap-htsat-unfused`) text
embeddings.

Three model families are built on SE2:

| Approach | What is trained | Sampler |
|---|---|---|
| **A. SE2 fine-tuning with text** (`train.py`, `textse2.py`) | SE2 encoder + decoder; the class embedding is replaced by `base + MLP(CLAP text)` (zero-init last layer, 10% caption dropout for CFG) | SE2's own few-step sampler with angle CFG |
| **B. Latent flow DiT** (`train_latent.py`, `latent_dit.py`) | only a 174M DiT, with flow matching on the spherified latent of a **frozen** SE2 | Euler + CFG -> frozen SE2 decoder |
| **C. Images that sound** (`its_*.py`) | a canvas DiT on frozen-SE2 latents of 256 x 1024 spectrogram canvases, distilled from an SD1.5 + Auffusion teacher (Chen, Geng, Owens 2024) | Euler + CFG -> 4 SE2 tiles -> Auffusion vocoder |

"Images that sound" are spectrograms that look like a picture (image prompt, e.g. "a painting of dogs") and
sound like a sound prompt ("a dog barking") at the same time. The teacher needs 100 DDIM steps with two
diffusion models; the distilled SE2 student samples in 50 Euler steps of one DiT.

## 2. Requirements and setup

### Layout on disk

| Path | Content |
|---|---|
| `sphere2-test/05_audio_visual_generation/audio_text/` (this folder) | the code (git-tracked) |
| `/fs/gamma-projects/audio/kajayaku/sphere_encoder_2/se2_audio_text/` (`ROOT`) | working project dir: `scripts/` (a copy of this folder), `.venv`, `hf/` cache, `BigVGAN/`, `its_repo/`, `workspace/` (released SE2 + LPIPS weights), `data*/`, `runs/`, `logs/`, `page/` |
| `sphere2-test/` (`SE2_REPO`) | SE2 code: the `sphere` package (`sphere.builder`, `sphere.model`, `sphere.loss`, `sphere.lpips`) |

`ROOT` and `SE2_REPO` are hard-coded in `textse2.py`, `env.sh` and several scripts. All commands below are run
from `ROOT` as `python scripts/<name>.py ...` (or `torchrun` / `sbatch` / `bash scripts/<name>.sh`), after
copying the code into `ROOT/scripts/`.

### Python environment

Python 3.11 in a uv virtualenv. Key packages (pinned in `requirements.txt`): torch 2.6 (CUDA 12.4),
torchvision 0.21, torchaudio 2.6, transformers, diffusers, librosa, soundfile, scipy, pandas, Pillow, matplotlib,
timm, einops; pytest for the tests; imageio-ffmpeg for the slide videos.

```bash
cd /fs/gamma-projects/audio/kajayaku/sphere_encoder_2/se2_audio_text
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r scripts/requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu124
```

BigVGAN (`ROOT/BigVGAN`, clone of NVIDIA/BigVGAN) and the images-that-sound repo (`ROOT/its_repo`, clone of
IFICL/images-that-sound, for the Auffusion vocoder) are imported from their folders, not installed.

### Environment and model cache

`source scripts/env.sh` (done by every run script) sets

* `HF_HOME=$ROOT/hf`, `TORCH_HOME=$ROOT/torch_cache`, **`HF_HUB_OFFLINE=1`** (no downloads: every model must already be
  in the cache), `OMP_NUM_THREADS=3`, `PYTHONUNBUFFERED=1`;
* `PATH` with the uv venv first;
* the working directory to `ROOT`, so relative paths (`data/`, `runs/`, `logs/`) resolve.

Cached models: released SE2 (`workspace/experiments/sphere2-large-imagenet-fd-lite-256px`), BigVGAN v2
`nvidia/bigvgan_v2_22khz_80band_fmax8k_256x`, CLAP `laion/clap-htsat-unfused`, CLIP `openai/clip-vit-base-patch16`,
Stable Diffusion 1.5, Auffusion (`auffusion/auffusion-full-no-adapter`). To fill the cache, run once with
`HF_HUB_OFFLINE=0` on a node with internet access.

### Hardware and Slurm

All GPU work ran on NVIDIA RTX A6000 (48 GB) on the UMD gamma cluster. The `sbatch_*.sh` scripts request
`--account=gamma --partition=gamma --qos=huge-long --gres=gpu:rtxa6000:4` (1 GPU for `sbatch_latent_fit.sh`).
For interactive work, take an allocation and run the `run_*.sh` / `smoke_*.sh` scripts inside it, e.g.

```bash
srun --account=gamma --partition=gamma --qos=huge-long --gres=gpu:rtxa6000:4 --mem=120G -c 15 --time=1-00:00:00 --pty bash
```

## 3. Data

Sources (read-only): **AudioSet strong labels** (`/fs/gamma-projects/audio/audio_datasets/audioset_strong`: train /
eval TSVs with timed segments, local 10 s clips) and **AudioCaps 2.0** (`.../audiocaps/2.0`: human captions + audio).

Every prepared dataset folder has the same format (written by the `prep_data*.py` scripts):

| File | Content |
|---|---|
| `meta.json` | `hi` / `lo` image scale, class prompts (3 training captions per class), unseen prompts (1 per class), and one record per clip (`id`, `cls`, `split`, captions, labels, `nfr` = valid frames) in `mels.pt` order |
| `mels.pt` | fp16 `[N, 80, 861]` natural-log BigVGAN mel of the first 10 s |
| `text_emb.pt` | `{"texts", "emb" [n, 512]}` L2-normalised CLAP text embeddings of every prompt / caption |
| `wav/` | 22.05 kHz mono wavs (test clips) |

### Label verification with CLAP

Strong labels are not always audible, so clips are checked with CLAP: the clip's CLAP audio embedding is compared
with the text "the sound of <label>" for all 456 AudioSet labels, and the clip is kept only if its class ranks
within the top 10 / 20.

```bash
bash scripts/run_clap_all.sh                                   # -> data/clap_all/audio_{0..3}.pt, labels.pt (4 GPUs)
for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$i python scripts/clap_embed_all.py --shard $i --nshard 4 \
    --src audiocaps --out data/clap_audiocaps & done; wait     # AudioCaps embeddings (also stage A of sbatch_latent1k.sh)
python scripts/class_pool.py 5 20                              # -> data/pool_cov5.0_r20.csv (clean clips per label)
python scripts/verify_labels.py --meta data/meta.json --clap data/clap_all --out data/verify.csv   # 5-class set only
```

`label_stats.py` and `events_stats.py` are read-only helpers that print candidate class sizes.

### The four datasets

| Folder | Script | Classes | Train / test clips | Selection |
|---|---|---|---|---|
| `data/` | `python scripts/prep_data.py --out data` | 5 (church bell, siren, rain, chainsaw, helicopter) | 100 / 25 | AudioSet-strong, label covers >= 8.5 s, <= 3 labels per clip (no CLAP check) |
| `data25/` | `python scripts/prep_data25.py --out data25` | 25 (speech, singing, vehicles, tools, ...) | 2,220 / 250 | class covers >= 5 s, no speech/music > 3 s, no other class >= 3 s, CLAP rank <= 10 (<= 20 to fill) |
| `data1k/` | `python scripts/prep_data1k.py --out data1k --workers 14` | same 25 | 15,173 / 250 (same test clips as data25) | data25 rules plus AudioCaps clips whose captions name exactly one class and pass CLAP rank <= 10; up to 1,000 per class |
| `data15/` | `python scripts/prep_data15.py --out data15` | 14 event classes (`events_classes.CHOSEN`: dog bark, cat meow, bird chirp, ...) | 9,526 / 140 | recurring, separated events: class covers 0.5-8 s, no speech/music > 3 s, CLAP rank <= 20; AudioCaps clips that are not loud throughout |

`data25` needs `data/clap_all` and `data/pool_cov5.0_r20.csv`; `data1k` and `data15` also need
`data/clap_audiocaps`. A YouTube video is used at most once per dataset. (The name "15" is historical: the folder
holds 14 classes.)

## 4. Experiments, step by step

All commands from `ROOT` with the environment from `env.sh`. Each `sbatch_*.sh` is resumable: finished stages are
detected (marker lines like `TRAIN_DONE` or existing `metrics.json`) and skipped when the job is resubmitted.

### (a) SE2 fine-tuning with text conditioning

```bash
# 5 classes, 6,000 steps (run text5c_6k)
bash scripts/run_train.sh text5c_6k 4 --data data --steps 6000
# 25 classes, 20,000 steps (run text25c_20k)
bash scripts/run_train.sh text25c_20k 4 --data data25 --steps 20000
#   = torchrun --standalone --nproc_per_node 4 scripts/train.py --data data25 --out runs/text25c_20k --steps 20000
bash scripts/run_eval.sh text25c_20k                # evaluate.py -> runs/text25c_20k/eval
python scripts/build_page.py text25c_20k eval       # optional results page -> page/text25c_20k
```

`train.py` uses the released losses minus the score / FD terms (L1 + LPIPS + ConvNeXt perceptual, latent consistency,
weight anchor; noise angles U[0, 90] deg), random 768-frame crops with +-3 dB gain, and saves `ckpt_last.pt` with EMA
weights. `evaluate.py` measures reconstruction (mel error dB / PSNR, released vs fine-tuned SE2), generates from a
training and an unseen caption per class over a sampler grid (`--steps` x `--cfg` angle CFG), and scores CLAP
accuracy and memorisation. Quick CPU check of the whole model path: `python scripts/smoke_cpu.py`.

### (b) Latent flow DiT on a frozen SE2 (25 classes)

```bash
bash scripts/smoke_latent.sh                         # 1-GPU end-to-end smoke test (tiny DiT), prints SMOKE_OK
sbatch scripts/sbatch_latent1k.sh                    # A CLAP AudioCaps -> B data1k -> C train (1 epoch) -> D eval
sbatch --export=ALL,RUN=runs/latent1k_e100,EPOCHS=100 scripts/sbatch_latent1k.sh   # 100-epoch run
# by hand:
torchrun --standalone --nproc_per_node 4 scripts/train_latent.py --data data1k --out runs/latent1k --epochs 100
python scripts/eval_latent.py --ckpt runs/latent1k/ckpt_last.pt --out runs/latent1k/eval
```

The frozen SE2 is `text25c_20k` (EMA) by default (`--ae_ckpt`). Captions are the class template prompts or, with
prob. `--hcap_p`, the clip's AudioCaps caption. `train_latent.py` resumes from `<out>/ckpt_last.pt` and stops after
`--epochs`, `--max_steps` or `--max_hours`. `eval_latent.py` reports the frozen-SE2 reconstruction ceiling, CLAP
reference accuracy of real audio, and a grid of Euler steps x CFG scale (CLAP 25-way accuracy, nearest-train
distance, diversity).

### (c) 14 event classes: Strategy 1 vs Strategy 2

```bash
python scripts/prep_data15.py --out data15           # needs data/clap_all, data/clap_audiocaps
sbatch scripts/sbatch_events15.sh                    # EPOCHS (default 100) and AESTEPS (default 12000) via --export
```

* **Strategy 1** (`runs/ev15_frozen`): latent DiT on a frozen SE2 that never saw these classes. Note: this frozen SE2
  is `text25c_20k`, i.e. an SE2 **already fine-tuned on the 25 AudioSet classes** of (a), not the released ImageNet
  model.
* **Strategy 2** (`runs/ev15_ae` -> `runs/ev15_trained`): first fine-tune SE2 on data15 with `train.py` (12,000 steps),
  then train the latent DiT on that SE2's latents.

The job also runs a latent fit for released / Strategy-1 / Strategy-2 SE2 (`runs/ev15_fit`) and SE2's own sampler
for `ev15_ae` (`runs/ev15_ae/eval`).

### (d) Latent fit

How well can a frozen SE2 decoder represent a mel at all? `latent_fit.py` optimises a free latent `u`
(`z = spherify(u)`, init `E(x)`) with Adam on LPIPS + L1 so that `D(z)` matches the input; no weights change.

```bash
sbatch scripts/sbatch_latent_fit.sh                  # data25: released SE2 vs text25c_20k, 1000 steps -> runs/latent_fit
python scripts/latent_fit.py --data data15 --out runs/ev15_fit --per_class 2 \
    --models base=base,frozen=runs/text25c_20k/ckpt_last.pt,trained=runs/ev15_ae/ckpt_last.pt
```

### (e) Images that sound

```bash
sbatch scripts/sbatch_its.sh      # 1 teacher (its_teacher.py, 4 shards) -> its_data/
                                  # 2 zero-shot SE2 (its_se2_zeroshot.py)  -> runs/its_zeroshot
                                  # 3 distil prep (its_distill.py prep)    -> its_distill_data/distill.pt
                                  # 4 distil train (its_distill.py train)  -> runs/its_distill
                                  # 5 first eval (its_distill.py eval)     -> runs/its_distill/eval
python scripts/its_canvas_pt.py   # pack teacher canvases -> its_canvas.pt (needed by sbatch_its2.sh)
sbatch scripts/sbatch_its2.sh     # A eval2 of the original student + teacher -> runs/its_eval2/base
                                  # C event metrics (ev_metrics.py)           -> runs/ev_metrics
                                  # B canvas-SE2: train.py --canvas its_canvas.pt --init runs/text25c_20k/ckpt_last.pt
                                  #   -> runs/its_ae; re-encode -> its_distill_data_ae; retrain DiT -> runs/its_distill_ae;
                                  #   eval2 -> runs/its_eval2/ae
python scripts/build_its_page.py  # comparison page -> page/its
```

* **Teacher** (`its_teacher.py`): re-implementation of Images that Sound: SD 1.5 and Auffusion denoise one shared
  latent of a 256 x 1024 canvas (100 DDIM steps, CFG 10 each, audio weight 0.5, image model from step 10).
  Pairs come from `its_pairs.py`: 14 classes x (3 image x 2 sound) = 84 seen pairs + 14 held-out pairs.
* **Zero-shot** (`its_se2_zeroshot.py`): no training; at each step the released image SE2 and the event-audio SE2
  (`ev15_ae`) both decode the shared canvas and their outputs are averaged (audio weight w).
* **Distillation** (`its_distill.py`): the best half of each seen pair's teacher samples (by CLIP + CLAP rank) is
  encoded by a frozen SE2 as 4 tiles (1,024 tokens); a canvas DiT conditioned on CLAP(sound prompt) + CLIP(image
  prompt) learns them by flow matching.
* **Canvas SE2 fine-tune**: SE2 is first fine-tuned on random 256 x 256 crops of the teacher canvases
  (`train.py --canvas`), then the canvas DiT is retrained on its latents ("canvas-SE2 student").
* **eval2** (`its_eval2.py`): scores teacher and students identically, with guidance modes `old:s`, `joint:s`,
  `dual:sa:si`, a seam fix (re-encode a half-tile-shifted window), and best-of-n selection.

### (f) Metrics

```bash
python scripts/ev_metrics.py --out runs/ev_metrics                                    # event classes, S1 vs S2
python scripts/its_eval2.py --run runs/its_distill --out runs/its_eval2/base --teacher # images that sound
```

| Metric | Script | Meaning |
|---|---|---|
| Mel error (dB) / mel PSNR | evaluate, eval_latent, latent_fit | mean absolute log-mel difference in dB (20/ln 10 x natural-log error) between a reconstruction and the true mel; lower is better |
| CLAP accuracy (N-way) | evaluate, eval_latent, ev_metrics, its_eval2 | share of generated clips for which CLAP ranks the prompted class's text first among the N classes; chance = 1/N. Real clips give the reference |
| CLAP score | ev_metrics, its_eval2 | cosine similarity of CLAP audio and CLAP text ("the sound of <caption>"); higher = better text match |
| FAD-CLAP | ev_metrics | Frechet distance between Gaussians fitted to CLAP audio embeddings of the generated set and of real training clips; lower = closer to real audio; real held-out clips give the floor |
| Nearest-train distance | evaluate, eval_latent | mel error to the closest training crop; much lower than for real test clips would indicate memorisation |
| CLIP score / CLIP accuracy | its_eval2 | the same as CLAP score / accuracy for the canvas image vs the image prompt (CLIP ViT-B/16) |
| Both-correct rate | its_eval2 | share of canvases that are right for both senses (CLIP 14-way and CLAP 14-way correct at once) |
| FD-CLAP / FD-CLIP | its_eval2 | Frechet distance of the set's audio / image embeddings to the teacher's |

## 5. Outputs

```
runs/<name>/
  args.json          command-line arguments of the training run
  log.jsonl          one JSON line per log step (loss, lr, time) and per periodic eval
  train.out          console log (TRAIN_DONE at the end)
  ckpt_last.pt       latest checkpoint: model, EMA, optimiser, step, args (resumable)
  vis/               periodic sample pictures
  eval/              evaluation output
    metrics.json     all numbers of the evaluation (rewritten after every setting)
    wav/             generated / reference audio (22.05 kHz BigVGAN, 16 kHz Auffusion for canvases)
    img/             mel pictures (magma) or canvases
runs/ev_metrics/metrics.json, runs/its_eval2/{base,ae}/metrics.json    final metric tables
logs/<job>_<jobid>.log                                                  Slurm logs
page/<run>/, page/compare/, page/its/                                   static results pages (build_*.py)
```

## 6. Results summary

**14 event classes** (`ev_metrics.py`, 50 Euler steps; held-out test clips as reference).

| Model | CLAP 14-way acc, guidance 5 (train / unseen captions) | FAD-CLAP, guidance 3 (train / unseen) |
|---|---|---|
| Strategy 1 (DiT on frozen `text25c_20k` SE2) | 70.1% / 62.7% | 0.225 / 0.264 |
| Strategy 2 (SE2 fine-tuned on data15 + DiT) | 71.2% / 62.7% | 0.195 / 0.230 |
| Real clips | 75.7% | 0.129 |

Both strategies reach a similar text match; fine-tuning SE2 on the target sounds (Strategy 2) gives audio closer to
real clips (lower FAD-CLAP).

**Images that sound** (`its_eval2.py`, both-correct rate = canvas right for image and sound at once).

| Model | Held-out pairs | Seen pairs | Time per sample |
|---|---|---|---|
| Teacher (SD1.5 + Auffusion, 100 DDIM steps) | 27% | 41% | ~5.7 s |
| Original student (DiT on frozen `text25c_20k` SE2) | 0-2% | 10-18% | 0.67 s |
| Canvas-SE2 student (SE2 fine-tuned on canvases) | 5% | 23% | 0.67 s |

The student is about 8x faster than the teacher; fine-tuning SE2 on the canvases roughly doubles its seen-pair score,
but generalisation to held-out prompt pairs stays far below the teacher.

## 7. Testing

Unit tests live in `tests/` and run on CPU only (no GPU, no network; `tests/conftest.py` puts this folder on
`sys.path` and sets the Hugging Face libraries offline):

```bash
cd 05_audio_visual_generation/audio_text && python -m pytest tests -q        # or just `pytest` (pytest.ini: testpaths = tests, addopts = -q)
```

They target the pure, fast parts of the code that need no checkpoints or datasets, for example the mel <-> image
mapping and BigVGAN mel settings (`audiomel.py`), the latent DiT building blocks, flow-matching loss and sampler on
tiny models (`latent_dit.py`), the dataset / prompt definitions (`events_classes.py`, `its_pairs.py`) and small
helpers. See the docstring at the top of each `tests/test_*.py` for exactly what it checks. End-to-end checks with
the real models are the smoke scripts: `smoke_cpu.py` (CPU, full SE2) and `smoke_latent.sh` (1 GPU).

## 8. File map

**Shared modules**

| File | Purpose |
|---|---|
| `audiomel.py` | BigVGAN-identical log-mel, mel <-> 256 x 256 SE2 image (3 strips), magma pictures |
| `textse2.py` | text-conditioned SE2 wrapper (`TextCond`, `TextSE2`), `build()` / `load_run()`, SE2 sampler with angle CFG |
| `latent_dit.py` | latent DiT (adaLN-Zero, QK-norm), flow-matching loss, Euler/CFG sampler |
| `env.sh` | environment (venv, offline HF cache, cwd = ROOT), sourced by every shell script |
| `requirements.txt`, `pytest.ini` | pinned Python packages; pytest configuration |

**Data preparation and label checking**

| File | Purpose |
|---|---|
| `clap_embed_all.py`, `run_clap_all.sh` | CLAP audio embeddings of all AudioSet-strong (or AudioCaps) clips + label text embeddings |
| `class_pool.py` | per-label pool of clean, CLAP-verified clips (`data/pool_cov*_r*.csv`) |
| `label_stats.py` | prints labels with the most long-coverage clips (read-only) |
| `prep_data.py`, `prep_data_classes.py` | 5-class `data/` set; class -> AudioSet mid table |
| `verify_labels.py` | CLAP rank of each clip's label among all 456 labels (5-class set) |
| `prep_data25.py` | 25-class label-checked `data25/` |
| `prep_data1k.py` | 25 classes x up to 1,000 clips with AudioCaps, `data1k/` |
| `events_classes.py`, `events_stats.py` | candidate event classes (mids, caption regex, prompts); clip counts per class |
| `prep_data15.py` | 14-event-class `data15/` |

**(a) SE2 fine-tuning**

| File | Purpose |
|---|---|
| `train.py`, `run_train.sh` | DDP fine-tuning of SE2 with text conditioning (and `--canvas` mode for images that sound) |
| `evaluate.py`, `run_eval.sh` | reconstruction, CLAP accuracy over the sampler grid, memorisation check; `load_vocoder()` |
| `smoke_cpu.py` | CPU smoke test of the SE2 training / sampling path |
| `build_page.py`, `build_page_5c.py` | HTML results pages for a train.py run |

**(b)-(d) Latent DiT, event classes, latent fit**

| File | Purpose |
|---|---|
| `train_latent.py` | DDP training of the latent DiT on a frozen SE2 (`Frozen` wrapper), resumable |
| `eval_latent.py` | frozen-SE2 ceiling, CLAP accuracy over Euler steps x CFG, nearest-train distance |
| `sbatch_latent1k.sh`, `smoke_latent.sh` | Slurm pipeline for data1k; 1-GPU smoke test |
| `sbatch_events15.sh` | Slurm pipeline for the 14 event classes (Strategy 1 and 2, latent fit, SE2 sampler) |
| `latent_fit.py`, `sbatch_latent_fit.sh` | latent-only fit through a frozen SE2 decoder |
| `ev_metrics.py` | CLAP score, CLAP accuracy and FAD-CLAP for the event-class runs |
| `build_compare.py` | data + media for the cross-run comparison page |

**(e) Images that sound**

| File | Purpose |
|---|---|
| `its_pairs.py` | image-prompt x sound-prompt pairs (84 seen, 14 held-out) |
| `its_teacher.py` | SD1.5 + Auffusion teacher, CLIP / CLAP scores |
| `its_se2_zeroshot.py` | training-free two-SE2 canvas sampler |
| `its_distill.py` | canvas DiT on frozen-SE2 tiles: prep / train / eval |
| `its_canvas_pt.py` | packs teacher canvases into `its_canvas.pt` for SE2 canvas fine-tuning |
| `its_eval2.py` | guidance modes, seam fix, unified metrics for teacher and students |
| `sbatch_its.sh`, `sbatch_its2.sh` | Slurm pipelines for the two rounds |
| `build_its_page.py` | data + media for the images-that-sound page |

**Slides**

| File | Purpose |
|---|---|
| `slides_av/make_spec_fig.py` | plain and annotated mel-spectrogram figure of one cat-meow clip |
| `slides_av/make_av.py` | spectrogram tile + audio -> mp4 with a moving playhead; `slides_av/*.mp4` are its outputs |

## 9. Known limitations

* **Hard-coded paths.** `ROOT`, `SE2_REPO`, dataset and model snapshot paths are constants in the code; moving the
  project means editing `textse2.py`, `env.sh` and the scripts that define their own `ROOT` / `D` / `AC`.
* **`train.py` crop ignores the valid length.** Crops start anywhere in the stored 861 frames and do not use the
  per-clip `nfr` (valid frames) recorded by `prep_data1k.py` / `prep_data15.py`, so clips shorter than 10 s can give
  crops that include `LO` padding. (`train_latent.py` does respect `nfr`.)
* **`nn_dist` ignores `nfr`.** The nearest-train distance in `evaluate.py` / `eval_latent.py` compares against
  crops that may include padding, which biases the memorisation check for short clips.
* **Hard-coded prose in `build_page*.py`.** Much of the page text (findings, step counts, training time) was written
  for one particular run and is not regenerated from the metrics.
* **`verify_labels.py` only works for the 5-class `data/` set** (class -> mid comes from `prep_data_classes.MID`);
  the later datasets do their CLAP check inside their prep scripts instead.
* **Unused arguments and variables.** e.g. `train.py --act_ckpt`, `meta` in `build_page_5c.py`, `TRAIN_MIN` in
  `build_page.py`, `tr` in `prep_data.py`, `mid_of` in `verify_labels.py`, `dt` in `textse2.py`, the `Wrap` class in
  `its_distill.py`, and the first (overwritten) filter graph in `slides_av/make_av.py`.
* **Naming.** `data15` / `ev15_*` hold 14 classes; Strategy 1's "frozen" SE2 is itself audio-fine-tuned
  (`text25c_20k`).
* **horse_neigh caption regex was fixed after data prep.** `events_classes.py` used to match "neighbour"/"neighbor"
  and miss "whinnies"/"whinnied"; it is fixed now, but `data15` was built with the old pattern, so re-running
  `prep_data15.py` may select a slightly different set of horse/knock clips than the reported runs used.
* **Scale of evaluation.** Accuracies use CLAP / CLIP as judges and small test sets (10 clips per class; 14 held-out
  pairs), so differences of a few points are within noise; best-of-n numbers in `its_eval2.py` select with the same
  models that score them (optimistic).
