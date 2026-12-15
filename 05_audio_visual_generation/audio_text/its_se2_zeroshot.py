"""Zero-shot 'images that sound' inside SE2 (no training).
Image model: released SE2 (class-conditional on ImageNet). Audio model: the event-trained text-conditioned SE2
(runs/ev15_ae). Both draw on one shared 256x256 canvas, which is also our 3-strip mel layout (80 bands x 768 frames,
8.9 s). SE2 samples by decode -> encode -> re-noise -> decode; here every step decodes the canvas with both models
(each with its own encoder) and averages the two outputs (audio weight w; the image output is made grey):
    x_img = D_img(spherify(E_img(x), a_s), class)      x_aud = D_aud(spherify(E_aud(x), a_s), text)
    x <- w * x_aud + (1 - w) * grey(x_img)
with noise angles a_s falling from 85 deg towards 0. The first step starts from shared noise; the image model joins
from step --img_start (as the image model joins late in Chen et al.). Scores: CLIP(canvas, 'a photo of a <class>'),
CLAP(audio, sound prompt) and 14-way CLAP accuracy. w = 1 / w = 0 are the audio-only / image-only references.
The image side uses the first ImageNet id listed in its_pairs.PAIRS for each class (classes without one are skipped).
Writes <out>/metrics.json, img/canvas_*.png + img/mel_*.png and wav/*.wav (22.05 kHz, BigVGAN) for the best --save_n seeds.
Usage: python scripts/its_se2_zeroshot.py --out runs/its_zeroshot [--weights 0,0.3,0.5,0.7,1 --n 8]"""
import argparse, json, os, os.path as osp, sys

import numpy as np, soundfile as sf, torch, torch.nn.functional as F
from PIL import Image
from scipy.signal import resample_poly

sys.path.insert(0, osp.dirname(__file__))
from audiomel import SR, from_img, colour  # noqa
from textse2 import build, load_run, ROOT  # noqa
from evaluate import load_vocoder  # noqa
from its_pairs import PAIRS  # noqa
from its_teacher import CLIP  # noqa


def main():
    """Run the two-model SE2 sampler for every audio weight w and class, score and save the results."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{ROOT}/runs/its_zeroshot")
    ap.add_argument("--aud_ckpt", default=f"{ROOT}/runs/ev15_ae/ckpt_last.pt")
    ap.add_argument("--weights", default="0,0.3,0.5,0.7,1")  # audio weights w to sweep
    ap.add_argument("--angles", default="85,75,65,55,45,35,25,15,5")  # noise angle (deg) of each sampling step
    ap.add_argument("--img_start", type=int, default=1)
    ap.add_argument("--n", type=int, default=8)  # samples (seeds) per class and weight
    ap.add_argument("--save_n", type=int, default=2)  # how many of them to save as png/wav
    a = ap.parse_args()
    dev = torch.device("cuda")
    os.makedirs(f"{a.out}/wav", exist_ok=True); os.makedirs(f"{a.out}/img", exist_ok=True)
    meta = json.load(open(f"{ROOT}/data15/meta.json")); hi = meta["hi"]
    te = torch.load(f"{ROOT}/data15/text_emb.pt"); t2i = {t: i for i, t in enumerate(te["texts"])}
    classes = sorted(meta["classes"])
    from torchvision.models import ResNet50_Weights
    inames = ResNet50_Weights.IMAGENET1K_V1.meta["categories"]  # ImageNet id -> class name (for the CLIP prompt)
    imgm, _ = build(for_train=False, load_released=True); imgm = imgm.to(dev).eval()
    audm, _ = load_run(a.aud_ckpt, use_ema=True, device=dev)
    gi, ga = imgm.g1, audm.g1  # image SE2 (released) and audio SE2 (ev15_ae) cores
    voc = load_vocoder(dev)
    from transformers import ClapModel, ClapProcessor, CLIPModel, CLIPProcessor
    clap = ClapModel.from_pretrained("laion/clap-htsat-unfused").to(dev).eval(); cproc = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
    clip = CLIPModel.from_pretrained(CLIP).to(dev).eval(); vproc = CLIPProcessor.from_pretrained(CLIP)
    with torch.no_grad():
        # one CLAP text embedding per class, used as the 14-way classifier for clap_acc
        t = cproc(text=[f"the sound of {meta['classes'][c][0]}" for c in classes], return_tensors="pt", padding=True).to(dev)
        ct = clap.get_text_features(**t); ct = F.normalize(getattr(ct, "pooler_output", ct), dim=-1)
    angles = [float(x) for x in a.angles.split(",")]
    jobs = [(c, iid) for c in classes for iid in PAIRS[c][2][:1]]  # one ImageNet class per sound class
    noise = torch.randn(a.n, *gi.latent_shape[1:], generator=torch.Generator().manual_seed(7)).to(dev)  # shared start noise, same for every run
    ac = lambda B: torch.autocast("cuda", dtype=torch.bfloat16)  # noqa

    @torch.no_grad()
    def run(c, iid, w):
        """Sample a.n shared canvases for sound class c / ImageNet id iid with audio weight w.
        Returns x [n, 3, 256, 256] in [0, 1]."""
        B = a.n
        yi = torch.full((B,), iid, dtype=torch.long, device=dev)  # image model: ImageNet class
        yn = torch.full((B,), ga.num_classes, dtype=torch.long, device=dev)  # audio model: null class (text conditions it)
        # text conditioning of the audio SE2 from the class's first training prompt
        cond = audm.tc(te["emb"][t2i[meta["classes"][c][0]]][None].to(dev).expand(B, -1), None)
        x = None
        for s, ang in enumerate(angles):
            with ac(B):
                if x is None:  # first step: both models decode the same pure-noise latent
                    zi = za = gi.f(noise)
                else:  # later steps: each model re-encodes the current canvas and re-noises it to angle ang
                    zi = gi.spherify(gi.encoder(x * 2 - 1, yi), ang)[0]
                    za = ga.spherify(ga.encoder(x * 2 - 1, yn), ang)[0]
                al = gi._dec_angle(B, ang, dev)
                xa = (ga.decoder(za, yn, alpha=al, cond_embed=cond.to(torch.bfloat16)).float() * 0.5 + 0.5).clamp(0, 1)
                # image model is skipped for w = 1, joins at step img_start otherwise (from step 0 when w = 0)
                use_img = w < 1 and s >= (a.img_start if w > 0 else 0)
                if use_img:
                    # image output converted to grey (mean of RGB) so the canvas stays a valid mel image
                    xi = (gi.decoder(zi, yi, alpha=al).float() * 0.5 + 0.5).clamp(0, 1).mean(1, keepdim=True).expand(-1, 3, -1, -1)
                    x = w * xa + (1 - w) * xi if w > 0 else xi
                else:
                    x = xa
        return x

    res = {"angles": angles, "img_start": a.img_start, "n": a.n, "rows": []}
    for w in [float(x) for x in a.weights.split(",")]:
        for c, iid in jobs:
            x = run(c, iid, w)
            m = from_img(x, hi)  # canvas -> mel [n, 80, 768]
            with torch.inference_mode():
                ws = [voc(mm[None]).squeeze().clamp(-1, 1).float().cpu().numpy() for mm in m]
            with torch.no_grad():
                # CLAP expects 48 kHz audio
                inp = cproc(audio=[resample_poly(v, 48000, SR).astype(np.float32) for v in ws], sampling_rate=48000, return_tensors="pt").to(dev)
                ea = clap.get_audio_features(**inp); ea = F.normalize(getattr(ea, "pooler_output", ea), dim=-1)
                tp = cproc(text=[meta["classes"][c][0]], return_tensors="pt", padding=True).to(dev)
                et = clap.get_text_features(**tp); et = F.normalize(getattr(et, "pooler_output", et), dim=-1)
                clap_s = (ea @ et.T).squeeze(1).cpu().tolist()
                acc = ((ea @ ct.T).argmax(1) == classes.index(c)).float().mean().item()
                iname = inames[iid]
                vi = vproc(text=[f"a photo of a {iname}"], images=[(xx.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8) for xx in x],
                           return_tensors="pt", padding=True).to(dev)
                o = clip(**vi); clip_s = F.cosine_similarity(o.image_embeds, o.text_embeds).cpu().tolist()
            r = dict(w=w, cls=c, imagenet=iid, imagenet_name=iname, sound_prompt=meta["classes"][c][0],
                     clip=float(np.mean(clip_s)), clap=float(np.mean(clap_s)), clap_acc=acc, clip_each=clip_s, clap_each=clap_s)
            res["rows"].append(r)
            order = np.argsort(-(np.array(clip_s) / 0.05 + np.array(clap_s) / 0.1))  # best seeds first (rough z-like mix)
            for j in order[:a.save_n]:
                tag = f"w{w:g}_{c}_{j}"
                Image.fromarray((x[j].mean(0).cpu().numpy() * 255).round().astype(np.uint8)).save(f"{a.out}/img/canvas_{tag}.png")
                Image.fromarray((colour(m[j], hi).permute(1, 2, 0).numpy() * 255).astype(np.uint8)).save(f"{a.out}/img/mel_{tag}.png")
                sf.write(f"{a.out}/wav/{tag}.wav", ws[j], SR, subtype="PCM_16")
            r["saved"] = [int(j) for j in order[:a.save_n]]
            print(f"w={w:g} {c:13s} {iname:22s} clip {r['clip']:.3f} clap {r['clap']:.3f} acc {acc:.2f}", flush=True)
        json.dump(res, open(f"{a.out}/metrics.json", "w"), indent=1)
    print("ZS_DONE", flush=True)


if __name__ == "__main__":
    main()
