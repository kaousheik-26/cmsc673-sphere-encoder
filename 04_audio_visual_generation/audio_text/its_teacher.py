"""Teacher: 'Images that Sound' (Chen, Geng, Owens 2024; github.com/IFICL/images-that-sound, src/main_denoise.py),
re-implemented with their settings: Stable Diffusion 1.5 + Auffusion share the SD latent of a 256 x 1024 canvas;
at each of 100 DDIM steps the two classifier-free-guided noise estimates (scale 10 each) are averaged with
audio weight 0.5; the image model joins from step 10. Canvas -> Auffusion VAE -> spectrogram -> Auffusion HiFi-GAN
-> 16 kHz audio; the last 32 px (black band) are cropped. Scores: CLIP (openai/clip-vit-base-patch16) of the SD-VAE
image vs the image prompt, CLAP (laion/clap-htsat-unfused) of the audio vs the sound prompt, as in their evaluator.
Writes <out>/<pair>/<k>.png (spectrogram canvas, grey uint8 256x1024), <k>.wav and <out>/scores_<shard>.jsonl.
<pair> = pair%03d, the index in its_pairs.pair_list() (train pairs then test pairs). Jobs can be split over GPUs with
--shard/--nshard; samples already listed in scores_<shard>.jsonl are skipped, so a rerun resumes.
Usage: python scripts/its_teacher.py --out its_data --shard 0 --nshard 4   (one process per GPU; see sbatch_its.sh)"""
import argparse, json, os, os.path as osp, sys

import numpy as np, soundfile as sf, torch, torch.nn.functional as F
from PIL import Image
from scipy.signal import resample_poly

ROOT = "/fs/gamma-projects/audio/kajayaku/sphere_encoder_2/se2_audio_text"
sys.path.insert(0, f"{ROOT}/its_repo"); sys.path.insert(0, osp.dirname(__file__))
from src.models.components.auffusion_converter import Generator, denormalize_spectrogram  # noqa
from its_pairs import pair_list  # noqa

HUB = f"{ROOT}/hf/hub"
SD = f"{HUB}/models--stable-diffusion-v1-5--stable-diffusion-v1-5/snapshots/451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
AUF = f"{HUB}/models--auffusion--auffusion-full-no-adapter/snapshots/a75ebf2e22d76f8b3cdafcd2a42fd4abba43f7ec"
CLIP = f"{HUB}/models--openai--clip-vit-base-patch16/snapshots/57c216476eefef5ab752ec549e440a49ae4ae5f3"


class Diff:
    """One latent-diffusion model (SD 1.5 or Auffusion, same SD-1.5 architecture) in fp16: UNet, VAE, CLIP text encoder."""

    def __init__(self, path, dev, variant=None):
        from diffusers import UNet2DConditionModel, AutoencoderKL
        from transformers import CLIPTextModel, CLIPTokenizer
        kw = dict(torch_dtype=torch.float16, variant=variant) if variant else dict(torch_dtype=torch.float16)
        self.unet = UNet2DConditionModel.from_pretrained(path, subfolder="unet", **kw).to(dev).eval()
        self.vae = AutoencoderKL.from_pretrained(path, subfolder="vae", **kw).to(dev).eval()
        self.te = CLIPTextModel.from_pretrained(path, subfolder="text_encoder", **kw).to(dev).eval()
        self.tok = CLIPTokenizer.from_pretrained(path, subfolder="tokenizer")
        self.dev = dev

    @torch.no_grad()
    def embed(self, prompts):
        """List of prompts -> CLIP text-encoder hidden states [len(prompts), 77, 768] (padded to max length)."""
        t = self.tok(prompts, padding="max_length", max_length=self.tok.model_max_length, truncation=True, return_tensors="pt")
        return self.te(t.input_ids.to(self.dev))[0]

    @torch.no_grad()
    def noise(self, lat, t, emb, scale):
        """Classifier-free-guided noise estimate. lat [B, 4, h, w]; emb = cat(uncond embeds [B], cond embeds [B]).
        Returns eps_u + scale * (eps_c - eps_u), shape of lat."""
        n = self.unet(torch.cat([lat, lat]), t, encoder_hidden_states=emb).sample  # one UNet pass for both halves
        u, c = n.chunk(2)
        return u + scale * (c - u)

    @torch.no_grad()
    def decode(self, lat):
        """SD latent [B, 4, h, w] -> image [B, 3, 8h, 8w] in [0, 1] through this model's VAE."""
        return (self.vae.decode(lat.half() / self.vae.config.scaling_factor).sample / 2 + 0.5).clamp(0, 1)


def main():
    """Generate n_train / n_test teacher samples for every (sharded) prompt pair, score them, and save png/wav/jsonl."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{ROOT}/its_data")
    ap.add_argument("--n_train", type=int, default=50, help="samples per train pair")
    ap.add_argument("--n_test", type=int, default=20, help="samples per held-out pair")
    ap.add_argument("--bs", type=int, default=10)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--limit_pairs", type=int, default=0)  # >0: only the first N pairs (smoke tests)
    a = ap.parse_args()
    dev = torch.device("cuda")
    from diffusers import DDIMScheduler
    from transformers import ClapModel, ClapProcessor, CLIPModel, CLIPProcessor
    img = Diff(SD, dev, variant="fp16"); aud = Diff(AUF, dev)  # image model and audio (spectrogram) model
    voc = Generator.from_pretrained(AUF, subfolder="vocoder").to(dev).half()
    sched = DDIMScheduler.from_pretrained(SD, subfolder="scheduler")
    clap = ClapModel.from_pretrained("laion/clap-htsat-unfused").to(dev).eval(); cproc = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
    clip = CLIPModel.from_pretrained(CLIP).to(dev).eval(); vproc = CLIPProcessor.from_pretrained(CLIP)
    tr, te = pair_list()
    jobs = [(p, a.n_train) for p in tr] + [(p, a.n_test) for p in te]
    if a.limit_pairs:
        jobs = jobs[:a.limit_pairs]
    jobs = [(k, p, n) for k, (p, n) in enumerate(jobs)][a.shard::a.nshard]  # (pair id, pair, n samples); round-robin shard
    os.makedirs(a.out, exist_ok=True)
    log = open(osp.join(a.out, f"scores_{a.shard}.jsonl"), "a")
    # (pair, k) already generated in a previous run of this shard
    done = {(r["pair"], r["k"]) for r in (json.loads(l) for l in open(osp.join(a.out, f"scores_{a.shard}.jsonl")))} \
        if osp.getsize(osp.join(a.out, f"scores_{a.shard}.jsonl")) else set()
    for pid, p, n in jobs:
        d = osp.join(a.out, f"pair{pid:03d}"); os.makedirs(d, exist_ok=True)
        ie = img.embed(["", p["image_prompt"]]); ae = aud.embed(["", p["audio_prompt"]])  # [2, 77, 768]: (uncond, cond)
        for s in range(0, n, a.bs):
            ks = [k for k in range(s, min(n, s + a.bs)) if (pid, k) not in done]
            if not ks:
                continue
            B = len(ks)
            g = torch.Generator().manual_seed(1234 + 1000 * pid + ks[0])  # deterministic per (pair, first sample)
            lat = torch.randn(B, 4, 32, 128, generator=g).to(dev, torch.float16)  # SD latent of a 256 x 1024 canvas (/8)
            sched.set_timesteps(a.steps)
            # [2B, 77, 768] = B uncond then B cond, matching the torch.cat([lat, lat]) order in Diff.noise
            iemb = ie.repeat_interleave(B, 0); aemb = ae.repeat_interleave(B, 0)
            for i, t in enumerate(sched.timesteps):
                na = aud.noise(lat, t, aemb, 10.0)
                # first 10 of the DDIM steps: audio model only; afterwards the average of both guided estimates
                n_ = 0.5 * img.noise(lat, t, iemb, 10.0) + 0.5 * na if i >= 10 else na
                lat = sched.step(n_, t, lat).prev_sample
            with torch.no_grad():
                im = img.decode(lat)[..., :-32].float()                     # [B, 3, 256, 992] image view
                spec = aud.decode(lat).float()                              # [B, 3, 256, 1024] spectrogram canvas
                # spectrogram canvas -> HiFi-GAN waveform at 16 kHz, [B, samples]
                wav = np.asarray(voc.inference(torch.stack([denormalize_spectrogram(s) for s in spec.half()])), dtype=np.float32).reshape(len(ks), -1)
                wav = wav[:, :int(wav.shape[1] * 992 / 1024)]  # drop the audio of the cropped last 32 columns
                # CLIP score: cosine(image, image prompt) per sample
                ci = vproc(text=[p["image_prompt"]], images=[(x.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8) for x in im],
                           return_tensors="pt", padding=True).to(dev)
                o = clip(**ci); clip_s = F.cosine_similarity(o.image_embeds, o.text_embeds).cpu().tolist()
                # CLAP score: cosine(audio, sound prompt); CLAP expects 48 kHz, so upsample 16 kHz x3
                ca = cproc(text=[p["audio_prompt"]], audio=[resample_poly(w, 3, 1).astype(np.float32) for w in wav],
                           sampling_rate=48000, return_tensors="pt", padding=True).to(dev)
                o = clap(**ca); clap_s = F.cosine_similarity(o.audio_embeds, o.text_embeds).cpu().tolist()
            for j, k in enumerate(ks):
                # canvas saved as grey (mean of RGB) uint8 256 x 1024, full width (not cropped)
                Image.fromarray((spec[j].mean(0).cpu().numpy() * 255).round().astype(np.uint8)).save(osp.join(d, f"{k:03d}.png"))
                sf.write(osp.join(d, f"{k:03d}.wav"), wav[j], 16000, subtype="PCM_16")
                log.write(json.dumps(dict(pair=pid, k=k, **p, clip=clip_s[j], clap=clap_s[j])) + "\n"); log.flush()
            print(f"pair {pid} {p['cls']} {s + B}/{n} clip {np.mean(clip_s):.3f} clap {np.mean(clap_s):.3f}", flush=True)
    print("TEACHER_DONE", flush=True)


if __name__ == "__main__":
    main()
