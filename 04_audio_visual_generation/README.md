# 04 · Audio and audio-visual generation with SE2

Can the Sphere Encoder generate **sound**, and an **image and its sound together**? All code is in
[`audio_text/`](audio_text/); its [README](audio_text/README.md) is the full user guide.

- **Text → audio.** Mel spectrograms (80 bands × 768 frames, 8.9 s) are folded into a 256 × 256 SE2 image. We fine-tune
  a text-conditioned SE2 on AudioSet, then train a latent flow DiT on a frozen SE2 (Strategy 1) or with the SE2
  encoder/decoder also tuned (Strategy 2), on 14 event classes. Scored with CLAP accuracy and FAD-CLAP.
- **Images that sound.** One grayscale canvas that is both a picture and a spectrogram: zero-shot SE2 edits and a
  latent DiT distilled from an SD 1.5 + Auffusion teacher, ~8× faster per sample, scored with CLIP/CLAP accuracy.

## Running

```bash
cd 04_audio_visual_generation/audio_text
python -m pytest                     # unit tests (CPU, ~30 s)
python train.py --help               # every script prints its options; full commands in audio_text/README.md
```
